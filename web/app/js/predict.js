// SPDX-License-Identifier: Apache-2.0
// Part of rsymbolic2, Copyright 2026 Toshihiro Iguchi.
//
// Browser-side expression evaluator. `predict` is not in the C++ core or the bindings:
// the R and Python packages each re-parse the returned infix string (R with its own
// operators, Python via `eval` in a restricted NumPy namespace — see
// rsymbolic2/__init__.py::_eval_expression). We do the same here with a small, safe
// recursive-descent parser (no `eval`), matching the grammar emitted by
// tree.hpp::to_string / to_string_exact: variables `x<i>`, `%.6g` or `%.17g` constants
// (incl. inf / nan / scientific), unary `name(arg)` for
// neg/exp/log/sin/cos/sqrt/tanh/abs/square/inv/erf/sinh/cosh, and
// fully-parenthesised binary `(a op b)` with op in + - * / ^. `neg`, `square` and `inv` are
// no longer emitted — those nodes print as `(-x)`, `(x ^ 2)` and `(1 / x)` (docs/71) — but
// they stay in the table so a string saved by an earlier version still evaluates.
//
// Safe operators: `log`, `sqrt` and `^` follow the core's guarded semantics (dual.hpp,
// docs/69, docs/77) rather than the raw JS ones: log(x <= 0) is NaN (not -Infinity), sqrt of
// a negative is NaN (JS Math.sqrt already agrees), and `^` applies the SR.jl safe_pow guards
// (`0 ^ -1` and `(-Infinity) ^ 0.5` are NaN, not Infinity). This differs from the Python
// wrapper, which maps `^` to a plain `**`.

// erf: the one operator with no JavaScript counterpart (R borrows pnorm, Python borrows
// math.erf, both exact; `Math` has nothing). Computed here to near double precision by the
// two standard series, chosen so neither is used outside its well-conditioned range:
//
//   |x| < 3   erf(x) = (2x/sqrt(pi)) e^{-x^2} * sum_n (2x^2)^n / (1*3*...*(2n+1))
//             — the confluent form of the Maclaurin series. Every term is positive, so it
//               has none of the catastrophic cancellation the alternating form suffers.
//   |x| >= 3  erf(x) = sign(x) * (1 - erfc|x|), erfc from its continued fraction
//               1/(x + (1/2)/(x + 1/(x + (3/2)/(x + ...)))) * e^{-x^2}/sqrt(pi),
//             evaluated backwards. erfc(3) is 2.2e-5, so even a modest relative error
//             there is far below one ulp of the erf value it is subtracted from.
//
// Verified against the engine's std::erf by web/wasm/test/parity_test.cjs.
const SQRT_PI = Math.sqrt(Math.PI);

function erf(x) {
  if (Number.isNaN(x)) return NaN;
  const ax = Math.abs(x);
  if (ax < 3) {
    const t = 2 * x * x;
    let term = 1;
    let sum = 1;
    for (let n = 1; n < 200; n++) {
      term *= t / (2 * n + 1);
      sum += term;
      if (term < 1e-18 * sum) break;
    }
    return ((2 * x) / SQRT_PI) * Math.exp(-x * x) * sum;
  }
  if (!Number.isFinite(ax)) return Math.sign(x);
  let f = 0;
  for (let n = 60; n >= 1; n--) f = (n / 2) / (ax + f);
  const erfc = Math.exp(-ax * ax) / (SQRT_PI * (ax + f));
  return Math.sign(x) * (1 - erfc);
}

// The core's safe_log (dual.hpp, docs/77): NaN for x <= 0, where JS Math.log answers -Infinity
// at 0 (and NaN below). -Infinity would let exp(log(0)) = 0 survive here although the engine
// rejects it as NaN.
function safeLog(x) {
  if (x <= 0) return NaN;
  return Math.log(x);
}

// The core's safe_pow (dual.hpp, docs/69 section 4.1): a literal transcription of the
// SymbolicRegression.jl guards, so the edges (0 ** -1, (-Infinity) ** 0.5) agree with the engine.
function safePow(x, y) {
  if (Number.isFinite(y) && Math.floor(y) === y) {
    if (y < 0 && x === 0) return NaN;
  } else {
    if (y > 0 && x < 0) return NaN;
    if (y < 0 && x <= 0) return NaN;
  }
  return x ** y;
}

const UNARY_FNS = {
  neg: (v) => -v,
  square: (v) => v * v,
  inv: (v) => 1 / v,
  exp: Math.exp,
  log: safeLog, // natural log, NaN for x <= 0 like the core
  sin: Math.sin,
  cos: Math.cos,
  sqrt: Math.sqrt,
  tanh: Math.tanh,
  abs: Math.abs,
  erf,
  sinh: Math.sinh,
  cosh: Math.cosh,
};

// --- Tokenizer --------------------------------------------------------------------
function tokenize(s) {
  const tokens = [];
  let i = 0;
  const isDigit = (c) => c >= "0" && c <= "9";
  const isIdentStart = (c) => (c >= "a" && c <= "z") || (c >= "A" && c <= "Z") || c === "_";
  const isIdent = (c) => isIdentStart(c) || isDigit(c);
  while (i < s.length) {
    const c = s[i];
    if (c === " " || c === "\t" || c === "\n" || c === "\r") {
      i++;
      continue;
    }
    if ("+-*/^()".includes(c)) {
      tokens.push({ type: "op", value: c });
      i++;
      continue;
    }
    // Number: digits with optional decimal point and exponent. A leading sign is handled
    // by the parser (unary minus), not here, so "1.23e-05" tokenizes as one number but
    // "-1.3" is unary-minus applied to 1.3.
    if (isDigit(c) || (c === "." && isDigit(s[i + 1] || ""))) {
      let j = i;
      while (j < s.length && isDigit(s[j])) j++;
      if (s[j] === ".") {
        j++;
        while (j < s.length && isDigit(s[j])) j++;
      }
      if (s[j] === "e" || s[j] === "E") {
        j++;
        if (s[j] === "+" || s[j] === "-") j++;
        while (j < s.length && isDigit(s[j])) j++;
      }
      tokens.push({ type: "num", value: parseFloat(s.slice(i, j)) });
      i = j;
      continue;
    }
    if (isIdentStart(c)) {
      let j = i;
      while (j < s.length && isIdent(s[j])) j++;
      const word = s.slice(i, j);
      if (word === "inf" || word === "Inf") tokens.push({ type: "num", value: Infinity });
      else if (word === "nan" || word === "NaN") tokens.push({ type: "num", value: NaN });
      else tokens.push({ type: "ident", value: word });
      i = j;
      continue;
    }
    throw new Error(`Unexpected character '${c}' at position ${i} in "${s}"`);
  }
  return tokens;
}

// --- Parser (recursive descent) ---------------------------------------------------
// expr   := term (('+'|'-') term)*
// term   := factor (('*'|'/') factor)*
// factor := unary ('^' factor)?      (right-associative power)
// unary  := '-' unary | primary
// primary:= num | 'x'<i> | funcname '(' expr ')' | '(' expr ')'
function parse(str) {
  const tokens = tokenize(str);
  let pos = 0;
  const peek = () => tokens[pos];
  const next = () => tokens[pos++];
  const expectOp = (v) => {
    const t = next();
    if (!t || t.type !== "op" || t.value !== v)
      throw new Error(`Expected '${v}' in "${str}"`);
  };

  function parseExpr() {
    let node = parseTerm();
    while (peek() && peek().type === "op" && (peek().value === "+" || peek().value === "-")) {
      const op = next().value;
      const rhs = parseTerm();
      node = { type: "bin", op, a: node, b: rhs };
    }
    return node;
  }
  function parseTerm() {
    let node = parseFactor();
    while (peek() && peek().type === "op" && (peek().value === "*" || peek().value === "/")) {
      const op = next().value;
      const rhs = parseFactor();
      node = { type: "bin", op, a: node, b: rhs };
    }
    return node;
  }
  function parseFactor() {
    const node = parseUnary();
    if (peek() && peek().type === "op" && peek().value === "^") {
      next();
      const rhs = parseFactor(); // right-associative
      return { type: "bin", op: "^", a: node, b: rhs };
    }
    return node;
  }
  function parseUnary() {
    if (peek() && peek().type === "op" && peek().value === "-") {
      next();
      return { type: "neg", a: parseUnary() };
    }
    return parsePrimary();
  }
  function parsePrimary() {
    const t = next();
    if (!t) throw new Error(`Unexpected end of expression in "${str}"`);
    if (t.type === "num") return { type: "num", value: t.value };
    if (t.type === "op" && t.value === "(") {
      const node = parseExpr();
      expectOp(")");
      return node;
    }
    if (t.type === "ident") {
      // Variable x<i>
      const m = /^x(\d+)$/.exec(t.value);
      if (m) return { type: "var", index: parseInt(m[1], 10) };
      // Unary function call name(arg)
      if (Object.prototype.hasOwnProperty.call(UNARY_FNS, t.value)) {
        expectOp("(");
        const arg = parseExpr();
        expectOp(")");
        return { type: "call", name: t.value, a: arg };
      }
      throw new Error(`Unknown symbol '${t.value}' in "${str}"`);
    }
    throw new Error(`Unexpected token '${t.value}' in "${str}"`);
  }

  const ast = parseExpr();
  if (pos !== tokens.length) throw new Error(`Trailing tokens in "${str}"`);
  return ast;
}

// --- Evaluator --------------------------------------------------------------------
function evalNode(node, row) {
  switch (node.type) {
    case "num":
      return node.value;
    case "var":
      return row[node.index];
    case "neg":
      return -evalNode(node.a, row);
    case "call":
      return UNARY_FNS[node.name](evalNode(node.a, row));
    case "bin": {
      const a = evalNode(node.a, row);
      const b = evalNode(node.b, row);
      switch (node.op) {
        case "+": return a + b;
        case "-": return a - b;
        case "*": return a * b;
        case "/": return a / b;
        case "^": return safePow(a, b);
        default: throw new Error(`Unknown operator ${node.op}`);
      }
    }
    default:
      throw new Error(`Unknown node type ${node.type}`);
  }
}

// Public API ----------------------------------------------------------------------

// The string to evaluate for member `i` of a Pareto front (docs/94). `front.expression`
// is the displayed form, with constants rounded to 6 digits; `expression_exact` is the same
// tree at full precision. A front from an engine build without it falls back to the
// displayed string.
export function evaluationExpression(front, i) {
  return (front.expression_exact && front.expression_exact[i]) || front.expression[i];
}

// Parse an infix expression string into a reusable AST.
export function parseExpression(str) {
  return parse(str);
}

// Evaluate a parsed AST (or a string) on a 2-D array X (array of row arrays).
// Returns a Float64Array of length X.length.
export function predict(exprOrAst, X) {
  const ast = typeof exprOrAst === "string" ? parse(exprOrAst) : exprOrAst;
  const out = new Float64Array(X.length);
  for (let i = 0; i < X.length; i++) out[i] = evalNode(ast, X[i]);
  return out;
}

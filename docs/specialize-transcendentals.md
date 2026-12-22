# SpecializeTranscendentalsPass

## Overview

This pass recognizes transcendental functions that a front-end (e.g. Triton)
emits in **expanded arithmetic form** — a chain of `exp`, add, sub, mul, div —
and rewrites them into a compact form built around a single `linalg.tanh`.
Downstream passes lower `math.tanh` to a Hexagon vector routine
(`_hexagon_runtime_tanh` / `qhmath_hvx_tanh_*`), so an activation that arrived as
an `exp` + reciprocal chain becomes one transcendental call plus a few
elementwise ops.

Functions recognized:

| Function  | Arithmetic form matched | Rewritten to |
|-----------|-------------------------|--------------|
| `tanh`    | `(1 - exp(-2x))/(1 + exp(-2x))`, `(exp(2x) - 1)/(exp(2x) + 1)`, `(exp(x) - exp(-x))/(exp(x) + exp(-x))` | `tanh(x)` |
| `sigmoid` | `1 / (1 + exp(-x))` | `0.5 * (1 + tanh(x/2))` |
| `silu`    | `x / (1 + exp(-x))` | `x * (0.5 * (1 + tanh(x/2)))` |

## How the pass runs

Per `func.func`, in three phases:

1. **Specialize generics → named ops.** Every `linalg.generic` is run through
   `linalg::specializeGenericOp`, turning arith/math-bodied elementwise generics
   into named `linalg` ops (`linalg.exp`, `linalg.mul`, `linalg.div`, …) so the
   matchers reason about op structure, not generic-region contents. Pre-existing
   named ops are snapshotted so they are never touched.
2. **Match + rewrite.** Each recognized function is applied over every
   `linalg.div`, replacing matches.
3. **Generalize back.** Only the named ops the pass *created* are lowered back to
   `linalg.generic` for the rest of the pipeline.

## Example (silu)

`x / (1 + exp(-x))` reaches the pass as a `linalg.div` whose denominator is
`1 + exp(-x)` and whose numerator is `x`, and leaves as `x * 0.5 * (1 + tanh(x/2))`:

```mlir
// before:  %den = 1 + exp(-x);  %out = x / %den
// after: %out = x * (0.5 * (1 + tanh(x * 0.5)))
```

`exp` and the `divf` are gone; the body is multiplies, an add, and one
`math.tanh`.

## Design rationale

**Why route everything through `tanh`?** There is no `math.sigmoid` op, so
sigmoid and silu use the identity `sigmoid(x) = 0.5·(1 + tanh(x/2))`. All three
functions then share one already-supported lowering — no new op, runtime symbol,
or lowering pattern.

**Why match the arithmetic form, not an intrinsic?** The front-end emits the
expansion, not a `sigmoid`/`silu` op. Matching it here — once it is a
first-class `linalg.div` with named producers — lets one rewrite serve every
front-end that lowers the same way.

**Why rewrite at all?** The expanded form lowers to a full `exp` + a float
reciprocal (`divf`), both expensive on Hexagon; the `tanh` form replaces them
with one vector `tanh` plus a few cheap ops. In fp16 the front-end runs `exp` in
fp32 over fp16 data, adding `extf`/`truncf` churn mid-computation that the `tanh`
form avoids.

**Is accuracy affected?** No. The rewrite is an exact identity; arithmetic runs
in the `div`'s output precision with a single boundary truncation — fewer
mid-computation rounding steps than the `exp` + reciprocal chain.

## Structure (for maintainers)

Recognizing a function is "one matcher + one builder + one pattern":

- **Shared primitives** — look through cast-only generics; recognize
  `fill(constant)`; recognize negation (`negf`, `mul(x,-1)`, `sub(0,x)`).
- **Matchers** (`match…`) — structural checks on a `linalg.div` returning the
  input `x` or null. silu and sigmoid share the `1 + exp(-x)` denominator matcher
  and differ only by numerator.
- **Builders** (`build…`) — emit named `linalg` ops in the `div`'s output type.
  `buildSigmoid` calls `buildTanh`, so the identity chain lives in one place.
- **Patterns** — `matcher + builder + numerator rule`, one per function.
- **Driver** (`applySpecialization`) — collect all divs, apply one pattern to
  each, replace on match.

## Adding a new function

1. **Matcher** `matchXxx(divOp) -> Value` — return the input on a structural
   match. Reuse the shared primitives so it tolerates front-end casts/negation
   forms; factor out any sub-structure shared with an existing matcher.
2. **Builder** `buildXxx(rewriter, loc, x, outputType) -> Value` — emit **named**
   `linalg` ops (not `math.*` or library calls; the pass generalizes named ops
   and downstream owns lowering). Build in `outputType`'s element type. Compose
   existing builders (`buildTanh`) when the identity allows.
3. **Pattern + wiring** — add `specializeXxxPattern` (matcher + numerator/operand
   rule + builder) and one `applySpecialization(...)` call.
4. **Prefer identities over new lowerings** — collapse onto a routine the target
   already has. Before adding a function needing a *new* transcendental (e.g.
   `erf`), confirm a fast routine exists for it.
5. **Test** — cover negation/operand-order variants and the front-end's actual
   emitted shape, plus negative cases that must not match.

> Validate a new matcher against IR from a real compile (the fused
> `linalg.generic` at the pass input), not only synthetic named-op tests —
> front-ends wrap ops in casts, emit `-x` as `sub(0,x)`, and materialize
> constants via `fill`.

## Tests

`qcom_hexagon_backend/test/Transforms/SpecializeTranscendentals/`:

- `specialize-tanh.mlir`, `specialize-tanh-negative.mlir`,
  `specialize-tanh-gelu-f16.mlir`, `specialize-tanh-gelu-f32.mlir`
- `specialize-silu.mlir` — silu via `sub(0,x)` / `negf` / `mul(-1)`, plain
  sigmoid, an f16 case with casts, and negative tests (unrelated numerator,
  `exp(-2x)`, `x - 0`).

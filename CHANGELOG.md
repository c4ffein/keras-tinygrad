# Changelog

Releases of the Python package (`keras-tinygrad` on PyPI, tags `v*`). The
JS package (`js/`, npm, tags `js-v*`) has its own line at the bottom. Dates
are tag dates; "Unreleased" is the working tree. The referee tally of
record for every release is in README's status section, taken on the
pinned keras tag with `make referee`.

## Unreleased — 0.2.0

The version has been 0.2.0 in `pyproject.toml` since 2026-09-21; nothing
between 0.1.0 and it was tagged (a 0.1.1 was prepared on 2026-09-01 and
folded in).

### Breaking

- **`keras.src.backend.tinygrad` no longer exists.** The backend is the
  package `keras_tinygrad.src` (pluggable-backend shape: `ops/{core, image,
  linalg, math, nn, numpy}` + `random`, `rnn`, `trainer`, `layer`,
  `export`), mirroring keras master's `backend.ops.*` layout and the
  out-of-tree plugin repos. Anything that imported the old alias breaks
  loudly.
- **tinygrad pin moved to `>=0.14,<0.15`** (was `>=0.13,<0.14`). On 0.14
  `.contiguous().realize()` no longer turns a CONST into a buffer, so
  Variables assigned from python scalars were baked into the jitted train
  step (the loss tracker's count froze and `fit` reported 0.0 from epoch
  2; Adam's iteration froze). Fixed via `core._concrete` (architecture
  invariant 5); receipt: the JIT-vs-eager every-variable test.
- Losses handed to the WebGPU exporter must be built with `reduction=None`
  (checked before tracing).

### Keras 3.16

- **Keras 3.16 is supported: the pin is `keras>=3.15,<3.17`** and 3.16.0
  is a verified version. On 3.16 the package is a backend Keras resolves
  by name, with no import hook: 3.16 maps `KERAS_BACKEND=tinygrad` to the
  package `keras_tinygrad` once `KERAS_ALLOW_UNOFFICIAL_BACKEND=1` is set,
  and `import keras_tinygrad` sets both variables when they are unset. The
  3.16 backend contract differs from 3.15's and one source tree serves
  both (`src/__init__.py` exports one shape or the other): `backend.ops.*`,
  `backend.random` / `backend.rnn` as modules, `random.seed_dtype`,
  `SUPPORTS_GRADIENT`, the renamed base trainer, tinygrad `DType`s
  registered in keras' `PYTHON_DTYPES_MAP` (3.16 has no dtype hook).
  Keras 3.15.x keeps the import hook and stays supported.
- Tallies on the v3.16.0 tag (tinygrad 0.14.0, 2026-12-21): Keras' layers
  tree 3 failed / 2,316 passed / 227 skipped, plus one test the referee
  runs in a process of its own and counts failed
  (`RandAugmentTest::test_random_augment_randomness`: 3.16's
  `Equalization` is a 256-iteration lazy loop that tinygrad 0.14.0 cannot
  schedule in bounded time or memory when chained; tinygrad master can);
  the six ops suites 5 failed / 9,167 passed / 807 skipped (v3.15.1: 3 failed / 6,707 passed / 751 skipped). The first 3.16 run
  of the ops suites, 2026-12-14, had 121 failures in four of them and
  could not load `nn_test.py`.
- **64-bit dtypes on 3.16 follow `keras.config.x64_mode()`**, whose
  default `"off"` caps every op result at 32 bits: a float64 / int64 /
  uint64 tensor created by name is narrowed by the first op that takes it
  (`ops.sqrt(ops.ones((2,), "float64"))` is float32; it was float64 through
  3.15, where nothing changes). `"explicit_x64"` is not available: Keras
  refuses it on a backend outside its own list.
- `keras.ops.grad` (new in 3.16): gradients w.r.t. detached leaves through
  `compute_gradients`, `custom_gradient` blocks honored. Keras 3.16's
  float8 quantization tests train through it, so the two
  `test_quantize_float8` failures of the 3.15 baseline do not exist on
  3.16.
- 3.16 behaviors of ops that already existed: `top_k(is_stable=)`; `pad`
  takes numpy's one-pair `pad_width`; `gaussian_blur` reads `kernel_size`
  / `sigma` as (height, width) and standardizes `data_format` (on 3.15 it
  keeps 3.15's meaning); `affine_transform` broadcasts one transform over
  a batch and rejects a last dimension other than 8;
  `binary_crossentropy` returns the dtype of `output`;
  `dot_product_attention` shares key/value heads across groups of query
  heads; a zero-length `scan` returns empty `ys` of the traced shape,
  `vectorized_map` takes numpy inputs and checks batch sizes,
  `convert_to_numpy` hands back `ml_dtypes.bfloat16` for a bfloat16 tensor
  (it returned float32).
- The referee keeps one baseline per keras minor
  (`scripts/referee-baseline-3.15.txt`, `-3.16.txt`), installs torch (CPU)
  because 3.16's `ops/nn_test.py` imports Keras' torch backend at module
  top, and runs a baseline entry marked `!` — a test that would take the
  whole run down — in a process of its own under a hard time and memory
  limit, failed when killed. `make <target> KERAS=3.16.0` runs any target,
  `make referee` included, on the other keras line; CI runs its verify
  job on both.

### Fixed

- **A batch of wrong answers found by Keras 3.16's ops suites**, each
  wrong on 3.15 as well (receipt:
  `test_ops_found_wrong_by_the_keras_316_suites`):
  - A NaN input came back as a finite number from `sparse_plus`,
    `sparse_sigmoid` and `gammainc`, was counted by `histogram`, and
    `sign(nan)` was 1. tinygrad spells `a <= b` as `not (a > b)`, true for
    a NaN; the op bodies compare strictly now or read the NaN bit pattern.
    `top_k` ranks NaN highest, as numpy does (it dropped it).
  - Float `floor_divide` and `mod` floored the rounded quotient:
    `4.2 // 1.4` was 3 in float32 and `4.2 % 1.4` was 0 (numpy: 2 and
    1.4). Floats narrower than float64 take the quotient in float64 now,
    on devices that have one; an exported WebGPU step keeps the float32
    form.
  - `power` with a float16 result computed in float16: `3.0 ** 6` was 728.
  - `logaddexp` / `logaddexp2` returned a NaN gradient next to an infinite
    operand, `divide_no_nan` next to a zero divisor — the op `Loss`
    reduces through on every step, so a loss over an empty mask was 0 with
    a NaN gradient.
  - `moments` computed E[x²] − E[x]² and returned a variance of 0 for
    `[10000, 10001, 10002, 10003]` (1.25); `sparsemax` was wrong whenever
    more than one coordinate was in the support (`[0, .5, 1]` gave
    `[0, 0, .25]`), a bug ported from the 3.15 numpy reference.
  - `where(cond, 1, 2)` was typed `weakint` and failed in the next op;
    `ldexp(0.0, 1024)` was NaN; `diagonal` / `trace` raised on an offset
    past the matrix; `histogram` could leave the maximum out of the last
    bin (the last edge rounded one ulp short); a python list operand
    raised in every binary op; `glu` raised `IndexError` for an axis out
    of bounds; `logspace` on numpy endpoints was one ulp off numpy;
    `divide(x, x)` was 1 at 0, infinity and NaN.
- **`isnan` / `isfinite` were wrong on a NaN constant**, and
  **`less_equal` / `greater_equal` were true when either side was NaN.**
  tinygrad rewrites float algebra as if it were exact: 0.14.0 folds a
  constant compared with itself (`x != x`) as an integer comparison, and
  `a <= b` is `not (a > b)` on every version. A numpy array input was a
  buffer and always right for `isnan`, which is why Keras' own tests never
  saw it; Keras 3.16's `test_custom_gradient_*` asks `isnan` of a scalar
  gradient. Every NaN test in `ops/numpy.py` reads the bit pattern now,
  and the two comparisons are spelled `strict | equal` on floats.
- **Reading a Variable through a cancelling pair of movement ops raised**
  (`convert_to_numpy(transpose(transpose(v)))`: "non-contiguous view is
  not supported for CPU buffer"), a tinygrad 0.14.0 bug fixed upstream
  since; Keras 3.16's int4 `ReversibleEmbedding` quantization does exactly
  that. That one error is retried through a copy at the host-read choke
  point.
- **`train_step` ran the backward pass about once per weight.** The loss
  and the gradients stayed lazy until the loss tracker and each variable
  assign in `optimizer.apply` realized on their own, and every one of
  those re-executed the part of the backward graph it shared with the
  others. They are realized in one schedule now. Kernels per steady
  jitted step, CPU, tinygrad 0.14.0: LSTM(32) over 10 steps 322 -> 128
  (0.55 -> 0.29 s; eager 7.1 -> 1.7 s), a small Conv+BatchNorm+Dropout
  net 307 -> 114 (89 -> 25 ms), a two-layer MLP unchanged within two
  kernels. Losses agree to the last digit or 1 ulp. On `bench/` (same
  day, same box, before -> after): MLP 30.3 -> 14.6 ms per step, CNN 331
  -> 67 ms, LSTM 744 -> 794 ms — that model's `Embedding(10000, 64)`
  gradient is a dense one-hot reduce that ran faster fused into the
  momentum update than as a kernel of its own; its first step went from
  56 s to 32 s.
- **Eager pipelines with data-dependent reads went quadratic** (a
  regression of this unreleased cycle, 2026-09-28): `core.host_read`
  restored every tensor's graph after each read, which also discarded
  what the read had computed, so every read re-executed its whole
  upstream. Keras' `Equalization` reads 27 times per call: three chained
  ran 4276 kernels instead of 621, and Keras' own
  `RandAugmentTest::test_random_augment_randomness` went from 171 s to a
  timeout. The restore now applies under the trainer's tape only (the
  forward of a train step, where it is needed); elsewhere the read is
  plain.
- The WebGPU exporter raises a `NotImplementedError` that says why on a
  tinygrad newer than the 0.14.0 release (git master still reports 0.14.0,
  so the pin lets it in; the first symptom was `KeyError:
  'NUM_CPU_THREADS'`).
- **`train_step` zeroed gradients upstream of any forward barrier**: the
  loss tracker was updated (a realize) before the gradient graph was
  built. Any model with a `log1p`, a linalg loop or a recurrent layer in
  its forward trained only the weights downstream of the barrier. The
  gradient graph is built first now.
- **Recurrent layers**: the train-step JIT was silently off for every
  LSTM/GRU/SimpleRNN model, and the scan was one lazy graph over all
  timesteps (35 s per eager step for LSTM(32) over 10 steps). Cells join
  the device-RNG cover, the scan cuts per timestep: 1.0 s per jitted step.
- **`IS_THREAD_SAFE` is now False**: keras ran callback hooks on a thread
  pool and a host read from that thread raced tinygrad's in-place kernel
  arguments on an asynchronous device (wrong `evaluate` about one run in
  three on OpenCL; the CPU device's synchronous launches hid it).
- `train_on_batch` / `test_on_batch` returned a running mean over calls
  instead of the batch's own metrics (they reset metrics first now, like
  the tensorflow, jax and torch trainers).
- **linalg gradients were silently zero** for inv, det, solve, lu_factor,
  cholesky, eigh, svd, lstsq, pinv: per-step `.realize()` and host validity
  checks swapped realized graphs for buffers. Now `_cut` in the loops, host
  checks on a side graph of the detached input, none under the trainer's
  tape (architecture invariant 12). Jacobi above 110 rounds still realizes
  per round (no gradient; raises inside a train step).
- `gammainc` gradients were NaN at the domain edges and through a
  broadcast `a`.
- `elastic_transform` NameError (a dropped import); `make lint-check` now
  runs an undefined-names pass over the backend sources.
- On tinygrad 0.14: python-scalar operands came back typed
  `weakint`/`weakfloat` (`_pair`, `clip` now cast to keras' `result_type`
  first); `int ** int` rendered invalid C (exact `_int_power`,
  square-and-multiply with numpy's wrap-around).
- Vendored exporter ported to tinygrad 0.14's `extra/export_model.py`, and
  kernel-name collisions in one trace (0.14 reuses shape-derived names)
  no longer drop kernel bodies (WebGPU `GPUPipelineError` at setup).
- Export initial values come from each weight's declared initializer
  (BatchNormalization's gamma and moving_variance exported as 0.0 before).
- Device RNG re-seeds at every train-function build, so `set_random_seed;
  build; fit` twice in one process agree (numpy-backend shape).

### Added

- `tinygrad_tensor <op> keras.Variable` works (the Variable on the right of
  a python operator, a keras-core idiom): tinygrad's dunders defer to the
  Variable's reflected op instead of raising "Could not infer dtype";
  `abs(variable)` works (`Tensor.__abs__`).
- `bench/`: CPU benchmark against the tensorflow, jax and torch backends
  (same cores, init and data; per-step loss agreement checked first).
- `make examples`; `make referee-cl`: the referee's quick slice on tinygrad's OpenCL
  renderer with no GPU (PoCL from PyPI); `scripts/run_keras_guide.py`
  runs one keras.io guide under the backend, capped.
- Keras 3.16 ops, written ahead of it: `copysign`, `float_power`, `cov`,
  `lgamma`, `gammainc`; `core.MissingOpError` for 3.16's `hasattr` probes.
- `keras.backends` entry point, read only by the plugin-backends fork this
  package was first piloted on (`docs/history/upstream/keras-plugin-poc-2026-08-10.md`);
  no released Keras uses it.
- `scripts/zigcc`: the clang stand-in for machines without clang now lives
  in the repo (it was a per-user script outside it, pointing at a venv
  outside it too); `scripts/zigcc --install` puts the `ziglang` wheel in a
  gitignored `.zig/`, and the Makefile and the referee do that themselves
  when no clang is on PATH.
- `keras_tinygrad.webgpu`: export a Keras train step as a self-contained
  WebGPU bundle; the wheel ships `webgpu.py` and the vendored exporter.
- Browser end-to-end suite (`make e2e`, `tests/test_webgpu_export.py`):
  headless Chromium drives the demo hub through five proof flows, bundle
  vs tf.js, dropout fresh masks, browser vs local Python, Pyodide in-tab
  trace vs bundle.
- Every test subprocess runs under resource caps (`tests/_limits.py`);
  the referee caps its run too.
- Loader: a version warning and two canaries for keras drift.

## 0.1.0 — 2026-08-28

First release on PyPI. Stock keras 3.15.x + tinygrad 0.13 via the
meta-path import hook (six match-exactly-once patches). Keras' own layers
tree: 1,988 passed / 5 failed / 215 skipped on the v3.15.1 tag; ops/numpy,
math, linalg, image suites green but for the three known (unique,
vectorize, test_cross). TinyJit train step with bit-for-bit eager parity.

## JS package (`js/`, npm `keras-tinygrad`)

- 0.0.1 — unreleased: runner (`loadBundle`, `fetchBundle`, `importRunner`,
  `lcg32` bit-identical to the Python twin) and the in-tab tracer
  (`keras-tinygrad/trace`: real Keras under Pyodide, needs the Python
  wheel's URL). First publish pending (`docs/npm-publishing.md`).

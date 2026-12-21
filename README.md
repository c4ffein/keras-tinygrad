# keras-tinygrad

---

*WARNING — this is a vibe-engineering experiment - not affiliated with the Keras team or the tiny corp.*  
It may still be useful to you, and will be updated as
[the RFC for Keras backends as plugins](https://github.com/keras-team/keras/issues/23523) advances.

---

A [tinygrad](https://github.com/tinygrad/tinygrad) backend for stock Keras 3.
No fork, no vendored Keras — installs next to the stock PyPI wheel:
`pip install keras-tinygrad` / `uv pip install keras-tinygrad`.
Keras 3.16 loads it by name, through the pluggable-backend mechanism that
release shipped; on Keras 3.15 an import hook gets it in. Both lines are
supported and referee-verified — see "Status" below.
Every release is certified by a public workflow that installs the package
**from PyPI** — no repo checkout — and trains with it:
[pypi-verify](https://github.com/c4ffein/keras-tinygrad/actions/workflows/pypi-verify.yml).

```python
import keras_tinygrad  # must come first: it selects the backend

import keras  # KERAS_BACKEND=tinygrad
import numpy as np

x = np.random.normal(size=(256, 8)).astype("float32")
y = x @ np.random.normal(size=(8, 1)).astype("float32")

model = keras.Sequential(
    [
        keras.layers.Input(shape=(8,)),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1),
    ]
)
model.compile(optimizer=keras.optimizers.Adam(0.01), loss="mse")
model.fit(x, y, epochs=5, batch_size=32)
```

That is the whole API. Everything after the first line is literally just Keras.

## Install

```sh
pip install keras-tinygrad
```

Release notes: [CHANGELOG.md](https://github.com/c4ffein/keras-tinygrad/blob/main/CHANGELOG.md).

New here? Start with **[TUTORIAL.md](https://github.com/c4ffein/keras-tinygrad/blob/main/TUTORIAL.md)** — every code block on
that page is executed by CI, so it cannot rot.

Works against the stock PyPI `keras` wheel, 3.15.x and 3.16.x, and
`tinygrad` 0.14; the dependency pin says the same thing
(`keras>=3.15,<3.17`). 3.15.1 and 3.16.0 are the versions of record: the
full test tallies below, this repo's own test suite and the executable
tutorial, training included, run against both (3.15.0's patch anchors are
verified by the loader suite). Any other Keras version warns at import.
The only rule: `import keras_tinygrad` **before** `import keras` (importing it
also defaults `KERAS_BACKEND=tinygrad`; an explicit setting always wins). On
Keras 3.15, if Keras was already imported you get a `RuntimeError` — never
a half-patched install.

## How it can be a backend without a fork

**Keras 3.16** loads a backend it does not ship as the package
`keras_<name>`, and this package has that layout (the same as
`keras-openvino` / `keras-mlx`): `KERAS_BACKEND=tinygrad` resolves to
`keras_tinygrad.src`, nothing is patched, no hook is installed. Keras asks
for `KERAS_ALLOW_UNOFFICIAL_BACKEND=1` because `tinygrad` is not on its own
list; `import keras_tinygrad` sets it (and `KERAS_BACKEND`) when unset, and
with both set by hand `import keras` alone is enough.

**Keras 3.15** has no backend plugin hook. There this package installs a
`sys.meta_path` finder that surgically patches the six Keras modules that
hardcode backend dispatch, pointing them at the same `keras_tinygrad.src`
package. Each patch is an exact-string anchor that must match **exactly
once** — on an unsupported Keras version the import fails loudly with a
version-mismatch error instead of guessing.

One source tree serves both. Details in
[docs/how-it-works.md](https://github.com/c4ffein/keras-tinygrad/blob/main/docs/how-it-works.md).

## Status

<!-- TALLY -->
**Keras' own full layers test tree (preprocessing included): 1,988 passed /
5 failed / 215 skipped (99.7%).** (Tally of 2026-08-30 on the keras
**v3.15.1** tag tree, produced by `make referee` — `scripts/referee.sh`
clones the pinned tag itself, python 3.12 + tensorflow for collection, and
compares the failed set to `scripts/referee-baseline-3.15.txt`. Earlier tallies
— 1,989 passed on a July keras master snapshot, first run 2026-08-03,
re-verified 2026-08-27 and 2026-08-30 — had the same 5 failures; the one
fewer test is the tree, not a regression.) All 5 failures are individually
documented: 2× upstream `test_quantize_float8` (test-side `train_one_step`
only defined for tf/jax/torch — fix drafted in `docs/history/upstream/keras-pr/`),
2× RandomCrop (tinygrad `__getitem__` lacks Tensor slice bounds — upstream
tinygrad item), 1× AutoContrast (FMA-contraction residual 1.9e-06 vs atol
1e-06). Cross-backend parity fuzz vs the numpy reference (`make fuzz`;
finite-difference gradient checks via `make fuzz-grad`): green; the one
former flag was the documented keras 64→32 promotion policy
(`docs/float64-promotion.md`).

**On the keras v3.16.0 tag: 2,316 passed / 4 failed / 227 skipped
(99.8%)** (2026-12-21, `make referee KERAS=3.16.0`, baseline
`scripts/referee-baseline-3.16.txt`). The 4: the same 2× RandomCrop and 1×
AutoContrast, and `RandAugment`'s randomness test, which tinygrad 0.14.0
cannot finish — Keras 3.16's `Equalization` builds its histogram as a
256-step lazy loop, `RandAugment` chains several, and that tinygrad
release cannot schedule the result in bounded time or memory (tinygrad
master can). The referee runs that one test in a process of its own under
a hard limit and counts it failed. The two float8 tests pass on 3.16.

Keras' ops suites (`numpy`, `linalg`, `math`, `image`, `nn`, `core`),
which are not part of the layers tree: 3 failed / 6,707 passed / 751 skipped on v3.15.1 and
5 failed / 9,167 passed / 807 skipped on v3.16.0. Failing on both: `unique` and `vectorize` (the
stubs under "Known gaps"). On 3.15.1 only: `test_cross`, a test Keras
fixed in 3.16. On 3.16.0 only: one complex-number `std` test (complex
arithmetic is out of scope and raises) and `nanvar` / `nanstd` at
`axis=()` in Keras' test-only backend-agnostic mode, where tinygrad 0.14.0
folds 0/0 to 0 (correct on tinygrad master; the backend's own `nanvar` /
`nanstd` pass).
<!-- /TALLY -->

Verified against Keras' own test suite, per-op:

- Core layer families green: conv/pooling 100%, activations 100%,
  losses 166/166, RNN layers (incl. default Orthogonal init) via the
  generic scan, attention (flash accepted as a hint), CTC with beam search,
  image ops (all five resize interpolations, antialias included).
- Training uses tinygrad's explicit `loss.gradient()` — gradients are
  pure outputs, no tape bookkeeping; `custom_gradient` honored via the
  trainer's tape (quantized training works).
- int8 / int4 / float8 quantization working.
- **No silent fallbacks.** An unimplemented op raises `NotImplementedError`.
  You get an error, never a wrong answer or a silently detached gradient.
- Training-step randomness (Dropout masks, Gaussian noise/dropout, alpha
  dropout) draws on-device (tinygrad threefry) so those models keep the
  JIT-compiled train step — a documented, scoped deviation from the
  numpy-reference sampling parity. Deterministic under Keras seeding:
  the device stream is seeded from the seed state, so
  `set_random_seed`/`Dropout(seed=...)` reproduce across processes
  (asserted by `tests/test_backend_regressions.py`), but masks are not
  bit-identical to the numpy reference. Initializers and draws outside
  the train step keep reference behavior
  ([docs/device-rng.md](https://github.com/c4ffein/keras-tinygrad/blob/main/docs/device-rng.md);
  `KERAS_TINYGRAD_DEVICE_RNG=0` restores the reference behavior).

The per-suite matrix is the keras v3.15.1 one.

<!-- SUPPORT_MATRIX -->
| Suite | ✅ passed | ❌ failed | skipped | coverage |
|---|---:|---:|---:|---:|
| activations | 51 | 0 | 0 | 100.0% |
| Dense | 70 | 1 | 1 | 98.6% |
| EinsumDense | 98 | 1 | 0 | 99.0% |
| Embedding | 48 | 0 | 3 | 100.0% |
| BatchNormalization | 33 | 0 | 0 | 100.0% |
| Dropout | 14 | 0 | 0 | 100.0% |
| Conv | 41 | 0 | 0 | 100.0% |
| pooling | 135 | 0 | 0 | 100.0% |
| SimpleRNN | 5 | 0 | 0 | 100.0% |
| MultiHeadAttention | 49 | 0 | 1 | 100.0% |
| losses | 166 | 0 | 1 | 100.0% |
| Adam | 8 | 0 | 1 | 100.0% |
| SGD | 7 | 0 | 0 | 100.0% |
| accuracy metrics | 35 | 0 | 0 | 100.0% |
| ops/core | 165 | 0 | 9 | 100.0% |
| ops/image | 331 | 0 | 5 | 100.0% |
| ops/math | 208 | 0 | 4 | 100.0% |
| ops/numpy | 5502 | 3 | 708 | 99.9% |
| preprocessing layers (tree) | 689 | 4 | 29 | 99.4% |
| **TOTAL** | **7655** | **9** | **762** | **99.9%** |

The Dense/EinsumDense failures are the upstream float8 test-side gap.
`view_as_complex` / `view_as_real` work via complex-lite interop (a
real/imag wrapper value); complex ARITHMETIC remains out of scope — any
complex op beyond that interop set raises `NotImplementedError` loudly,
never silently. The 4 remaining preprocessing failures: RandomCrop ×2
(needs tinygrad Tensor slice bounds — upstream conversation), one
FMA-precision residual (1.9e-06 vs atol 1e-06), one grain-thread ×
tinygrad-sqlite-cache clash. Preprocessing/ops-image runs need tensorflow
installed for test *collection* only.
<!-- /SUPPORT_MATRIX -->

### Performance

Measured, not claimed: `bench/` runs an MLP, a small CNN and an LSTM
across the tinygrad, tensorflow, jax and torch backends on the same
cores with the same init and data, and checks the per-step losses agree
before it prints a number. The latest results file is in
[bench/results/](https://github.com/c4ffein/keras-tinygrad/tree/main/bench/results);
on the one box measured so far (CPU only), tinygrad's steady train step
is 4 to 7 times behind the other backends on the MLP and the CNN, about
two orders of magnitude behind on the LSTM, and its first step is
compile-bound. No GPU run of record exists yet.

### Known gaps

Honest list:

- `keras.ops.unique` / `keras.ops.vectorize` (data-dependent output
  shapes — loud stubs pending a design decision; the rest of the numpy
  tail landed, see [docs/history/ops-numpy-triage-2026-08-03.md](https://github.com/c4ffein/keras-tinygrad/blob/main/docs/history/ops-numpy-triage-2026-08-03.md)).
- Fused RNN kernels (recurrent layers take the generic scan path — correct,
  not fast; the TinyJit train step recovers most of the gap).
- Sparse and ragged tensors.
- TF-string preprocessing layers.
- Complex arithmetic (interop works; see
  [docs/complex-support.md](https://github.com/c4ffein/keras-tinygrad/blob/main/docs/complex-support.md)).

## It trains in the browser (experimental)

Because tinygrad is lazy and compiles to WebGPU, a Keras training step
built through this backend can be traced once on a GPU-less device and
exported as a WebGPU bundle: WGSL kernels plus a JS runner whose weight
buffers update in place, so looping `step(x, y)` from JavaScript is SGD
training. Verified two ways in
[browser](https://github.com/c4ffein/keras-tinygrad/tree/main/js/demo):
the same step object under real execution trains to >80% held-out
accuracy on separable synthetic classes (`m0.py cpu`), and the exported
bundle trains in headless Chromium with an asserted loss curve
(`make e2e` — `tests/test_webgpu_export.py`, software WebGPU, also a CI
job; it drives the hub through the JS package in `js/`, the runner and
in-tab tracer that `npm install keras-tinygrad` will ship once its first
release is published). Current limits (batch size baked into the
trace, fixed learning rate, loss built with `reduction=None`; dense and
dropout layers proven in the browser) and the roadmap:
[docs/browser-training.md](https://github.com/c4ffein/keras-tinygrad/blob/main/docs/browser-training.md).

## No clang? Use zig

tinygrad's CPU device renders C and shells out to `clang`, with
clang-only flags (a system `gcc` cannot stand in). On boxes without it, the
`ziglang` PyPI wheel works as a drop-in — `zig cc` is a clang — with zero
system packages and no root. The adapter is
[scripts/zigcc](https://github.com/c4ffein/keras-tinygrad/blob/main/scripts/zigcc),
twenty lines of shell: it respells the target triple the way zig wants it,
adds `-g0`, and execs `zig cc`. In a checkout, `scripts/zigcc --install`
puts the wheel in `.zig/` and the Makefile points `CC` at the shim by
itself when no `clang` is on `PATH`; anywhere else, copy the script and
`export CC=/path/to/zigcc`.

## Contributing

The method is fixed: the numpy backend is the semantic reference, Keras' own
tests are the referee, stubs stay loud. Dev loop: `uv sync`, then
`make verify` (lint + format + loader tests) before review; `make tutorial`,
`make smoke`, and `make fuzz` for the heavier checks. See
[CONTRIBUTING.md](https://github.com/c4ffein/keras-tinygrad/blob/main/CONTRIBUTING.md).

## License

Backend sources subclass and patch Keras (Apache-2.0) and drive tinygrad
(MIT). This package's own code: see [LICENSE](https://github.com/c4ffein/keras-tinygrad/blob/main/LICENSE).

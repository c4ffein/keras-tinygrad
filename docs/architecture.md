# Architecture — the tinygrad backend itself

This file describes module boundaries, state ownership, and data-flow direction
in the backend sources (`src/keras_tinygrad/src/`, the pluggable-backend
package shape: `ops/{core,image,linalg,math,nn,numpy}.py` + `random`, `rnn`,
`trainer`, `layer`, `export`). It stays at module altitude: no function
signatures, no line numbers, only contracts and invariants that survive
refactors. How these modules get into Keras — loaded by name on keras >=
3.16, grafted on by the import hook on 3.15.x — is covered by
`docs/how-it-works.md`, not here.

**Maintenance rule:** update this file in the same diff whenever a *boundary*
moves (a module changes owner, a monkeypatch is added or removed, a keras-core
touchpoint appears, an invariant below stops being true). Internal refactors
that keep the boundaries intact don't need an edit here. If a statement in
this file is wrong, that's a bug in the diff that made it wrong.

## The big picture

```mermaid
flowchart TD
    A["keras.ops.* / layer call"] --> B["keras.src.backend dispatch<br/>(by name on keras >= 3.16;<br/>patched in by the import hook on 3.15.x)"]
    B --> C["backend fn (numpy / nn / math /<br/>linalg / image / rnn / random)"]
    C --> D["convert_to_tensor (core)<br/>copy-on-convert, dtype table,<br/>shape-() scalars"]
    D --> E["tinygrad Tensor graph — LAZY<br/>pure Tensor ops, no numpy<br/>in any differentiable path"]
    E --> F{realize points}
    F --> G["Variable assign:<br/>detach().realize()"]
    F --> H["convert_to_numpy:<br/>terminal reads, per predict batch"]
    F --> J["core.host_read (eager only):<br/>under the trainer's tape, read +<br/>restore every other tensor's graph<br/>(gradient-safe); a plain read outside"]
    F --> I["linalg host checks (eager only):<br/>read a SIDE graph of the detached input"]
    T["trainer: forward under<br/>custom-gradient tape"] --> E
    E --> L["loss.gradient(*weights)<br/>(+ VJP composition around<br/>recorded custom blocks)"]
    L --> M["optimizer.apply → Variable assign"] --> G
```

Everything between `convert_to_tensor` and a realize point is a lazy tinygrad
graph. The backend's job is to keep that stretch pure (differentiable, no
numpy round-trips) and to make every exit from it explicit.

## Module map

- **core** — the trunk: `Variable`, `convert_to_tensor`/`convert_to_numpy`,
  the bidirectional Keras↔tinygrad dtype tables, `DType.__str__` (Keras
  spellings; `__repr__` stays tinygrad's), scan/loop/cond/scatter/slice
  primitives, `compute_output_spec`, the custom-gradient tape +
  `compute_gradients` (hand-composed VJPs over `Tensor.gradient`), `grad`
  (`keras.ops.grad`, keras >= 3.16: `compute_gradients` w.r.t. detached
  leaves, under its own tape), and the
  complex-lite `ComplexTensor` wrapper (a `.real`/`.imag` float32-Tensor
  pair whose `.dtype` is the plain string `"complex64"`; stateless values,
  no new owned state).
- **numpy** — the `keras.ops.numpy` surface: direct Tensor-method ports,
  Keras dtype promotion via `result_type` (python scalars stay weak-typed),
  the PEP 562 module `__getattr__` that turns every missing op into a loud
  `NotImplementedError`, and the Tensor scalar-interop monkeypatches
  (`__bool__`, `__array__`, `__float__`, `__int__`, `__index__`).
- **nn** — `keras.ops.nn`; semantics copied from the numpy backend
  (epsilon-clipping, normalization details), executed as tinygrad ops.
- **math** — minimal `keras.ops.math`; the fft family is matmul-DFT against
  cached host-built constant matrices (fine for STFT-scale n), erfinv is a
  float32 polynomial. numpy appears only for creation-time constant tables.
- **linalg** — shape-stable classic algorithms (Householder QR, Gauss-Jordan
  inverse/solve with partial pivoting, cyclic Jacobi for eig/svd), computed
  internally in float64 and cast back. Nothing on the path to a returned
  tensor is ever realized (invariant 12): loop bodies cut kernels with
  `contiguous().contiguous_backward()`, and the `.item()` validity checks
  read a side graph of the detached input, in eager use only.
- **image** — gather-based sampling and weight-matrix matmuls so gradients
  flow w.r.t. the image; numpy only for static coordinate/weight tables;
  coordinate-side inputs get no gradients (numpy-reference behavior).
- **rnn** — the generic `rnn()` scan, a straight port of the numpy backend's,
  run on Tensors end-to-end so gradients flow through the time loop; every
  timestep's carried state and output pass through `_cut`
  (`contiguous().contiguous_backward()`, the linalg loop pattern) so the
  lazy graph the scheduler walks is one timestep deep, not T (uncut, an
  LSTM(32) over 10 steps cost 35 s per eager train step, 90% of it in
  tinygrad's rewriter). `cudnn_ok` answers False and the fused lstm/gru
  stubs raise.
- **random** — numpy `Generator` sampling seeded through Keras'
  `SeedGenerator`, samples wrapped as Tensors. This is a feature, not a
  shortcut: seeding semantics and drawn bits are identical to the reference
  numpy backend, so cross-backend tests compare like for like. Samples are
  autograd constants; gradients flow through the arithmetic they enter
  (dropout's multiply), never through sampling. `shuffle` draws a
  permutation *index table* host-side (bit-identical to the reference's
  `rng.permuted`) and applies it via a differentiable gather, so data
  tensors never round-trip through numpy.
- **trainer** — numpy-backend data plumbing (plain `EpochIterator`, numpy
  batches converted per step) + torch-backend gradient shape, expressed as
  tinygrad's explicit `loss.gradient(*tensors)`; no zero_grad bookkeeping,
  gradients are pure outputs, realized together with the loss in one
  schedule and then applied by Keras' backend-agnostic
  `optimizer.apply`. Forward runs under the custom-gradient tape so
  quantized layers' backward functions are honored; with no blocks the step
  is exactly `loss.gradient`. `predict` converts to numpy per batch.
- **layer / export** — shims: an empty mixin, and an `ExportArchive` whose
  methods raise (the class must merely import).

## State ownership map

| State | Owner | Notes |
|---|---|---|
| Variable metadata (name, dtype, trainable, shape) | `KerasVariable` base (keras-core) | backend never duplicates it |
| Variable value | `core.Variable._value` — a **realized, detached** tinygrad Tensor | re-realized on every assign; `requires_grad` mirrors `trainable` |
| Live activations / loss | anonymous lazy Tensor graphs | owned by nobody; must reach a realize point before source buffers are recycled |
| Keras↔tinygrad dtype tables | `core` module constants | the single mapping; `standardize_dtype` shim routes through it |
| Monkeypatched class attributes (`Tensor.__bool__`, `__array__`, `__float__`, `__int__`, `__index__`; `DType.__str__`) | installed at import time by `numpy` (scalar interop) and `core` (dtype str) | process-global; closed set (invariant 6) |
| Custom-gradient tape | `core` thread-local; a tape is opened per train step by the trainer | outside a tape, `custom_gradient` blocks are forward passthrough |
| RNG state | host path: none — a fresh numpy `Generator` per call from the drawn seed. Device path (inside `device_rng_scope`): tinygrad's per-device threefry `(seed, counter)` tensors, re-seeded per train-function build from the first device draw's SeedGenerator, which that seeding advances (`random._ensure_device_stream_seeded` / `reset_device_stream`) | statefulness otherwise lives in Keras' `SeedGenerator`, like every backend |
| DFT constant matrices | `math` module cache keyed by (kind, n, dtype) | host-built constants, not gradient paths |
| train/test/predict function slots | `TinygradTrainer` instance | test/predict are plain closures; train is a `_TrainStepJit`: per-batch-signature `TinyJit` captures (cap 8) + a variable→pinned-buffer binding so weight updates propagate into replays |

## The seams

### keras-core touchpoints — THE contract surface

The backend exists inside keras-core at exactly **six touchpoints**. They
are the same six on both keras lines; what differs is who wires them (see
how-it-works.md for *how*):

| touchpoint | keras 3.15.x — the import hook patches | keras >= 3.16 — keras reads by name |
|---|---|---|
| `keras.src.backend` — the ops/Variable namespace | the backend-loader `elif` chain (star-import + `BackendVariable`) | `keras_tinygrad.src`, every name in its `__all__` |
| `keras.src.models.model` — the `Trainer` base of `Model` | the per-backend `Trainer` dispatch | `keras_tinygrad.src.trainer.Trainer` |
| `keras.src.layers.layer` — the `Layer` mixin | the per-backend mixin dispatch | `keras_tinygrad.src.layer.BackendLayer` |
| `keras.src.export.saved_model` — the export archive (imported unconditionally) | the `ExportArchive` dispatch, whose `raise` is load-bearing | `keras_tinygrad.src.export.SavedModelExportArchive` |
| `standardize_dtype` — tinygrad `DType.name` spellings are not Keras dtype names | a shim in `keras.src.backend.common.variables`, mapping through core's table | no hook exists: core registers every tinygrad `DType` in keras' `PYTHON_DTYPES_MAP`, the first lookup that function makes (invariant 6) |
| `keras.src.utils.backend_utils` — `DynamicBackend` | its per-backend branch | `keras_tinygrad.src`, by name |

The shape keras reads differs too, and `src/__init__.py` exports one or the
other by what the installed keras is: 3.16 gets `ops` (the subpackage,
with the core functions flat on it), `random` and `rnn` as modules, the
flags (`SUPPORTS_GRADIENT` among them) and nothing else — an `__all__`
equal to the in-tree backends', because every name in it lands in
`keras.src.backend`, where a flat `numpy` would shadow keras' own numpy
backend package; 3.15.x gets the flat names (`backend.numpy.x`,
`backend.rnn(...)`, `backend.convert_to_tensor`). The class aliases
(`Trainer`, `BackendLayer`, `SavedModelExportArchive`) sit in the backend
sources next to the `Tinygrad*` names. The older plugin-backends PoC
(docs/history/upstream/keras-plugin-poc-2026-08-10.md) read an entry-point
protocol instead (`keras.backends` group, `layer.Layer` /
`export.ExportArchive` / `standardize_dtype_hook`); those names are still
exported and nothing in a released keras reads them.

The package's `__init__.py` picks the line with a filesystem probe (does
`keras/src/backend/config.py` define `backend_is_pluggable`): on 3.16 no
hook is installed and `KERAS_ALLOW_UNOFFICIAL_BACKEND` defaults to `1`; on
3.15.x the hook patches as described in how-it-works.md.

**The rule:** these six ARE the contract between the backend and keras-core.
Any change that adds a keras-core touchpoint must add the matching anchor to
the package loader's patch table (`_loader.py`'s `_PATCHES`) in the same
change, for as long as 3.15.x is inside the pin — a touchpoint that exists
only in a hand-patched keras tree is invisible to every user of the
packaged hook. `scripts/sync_vendor.py --self-check` guards anchor drift
against installed keras 3.15.x (the unpatched state); the referee
(`scripts/referee.sh`) runs Keras' tests through whichever way in the tag
has, so a missing anchor or a missing 3.16 name fails there too. On 3.16
the contract is keras-internal and unversioned: it moved between 3.15 and
3.16, nothing checks it at import, and only the referee on the new tag
says whether a keras release still fits.

### The tensor boundary (core)

- `convert_to_tensor` is the single entry: dtype standardization + promotion,
  native stacking of Tensor-bearing sequences (a numpy round-trip would
  detach gradients), and **copy-on-convert** — tinygrad wraps numpy buffers
  zero-copy and reads them lazily at realize time, while Keras assumes value
  semantics at conversion (data adapters recycle batch buffers; without the
  copy, the first post-fit predict computes on clobbered memory).
- Scalars are shape `()`, never tinygrad's default `(1,)` wrap — metric
  variables are real scalars on every backend.
- **64-bit dtypes follow the installed keras.** keras >= 3.16 has
  `keras.config.x64_mode()`; under `"off"` (the default everywhere but
  tensorflow, and the only mode keras allows a backend outside its own
  list) an op computes a 64-bit input in its 32-bit counterpart, as JAX
  with x64 disabled. keras' numpy backend gets there through its
  `convert_to_tensor`, so this one does the same: a 64-bit Tensor exists
  where the dtype was asked for by name (`ones(dtype="int64")`, `cast`),
  and `convert_to_tensor(x)` without a dtype — the first thing nearly
  every op does — narrows it. On keras 3.15, which has no such mode, an
  existing 64-bit Tensor stays 64-bit (`docs/float64-promotion.md`).
- **Two image ops follow the numpy reference of the installed keras**,
  which changed meaning between the lines (`core.KERAS_GE_316`):
  `gaussian_blur` reads `kernel_size` / `sigma` as (height, width) and
  standardizes `data_format` on 3.16, as (width, height) with a raw
  `data_format` on 3.15. Nothing else in the sources branches on the keras
  version outside `src/__init__.py`'s export shape.
- `convert_to_numpy` is the terminal exit; bfloat16 and float8 tensors are
  re-quantized through `ml_dtypes` so callers see the same array dtype as
  other backends.
- Variables **realize on assign** (detached concrete buffers), which bounds
  lazy-graph growth across training steps; the other deliberate realize
  points are per-batch predict conversion and linalg's eager-only host
  checks, which realize a side graph rebuilt from the detached input —
  never a tensor the op returns (invariant 12).

### The gradient seam (core ⇄ trainer)

tinygrad has no custom-VJP hook, but `Tensor.gradient` takes explicit seeds.
`custom_gradient` blocks detach their output (cutting autograd through the
block internals) and record `(args, proxy, grad_fn)` on the thread-local
tape; `compute_gradients` walks blocks in reverse creation order, composing
VJPs by hand with torch-backend calling conventions. Two tape openers: the
trainer, around the forward of a train step, and `core.grad`
(`keras.ops.grad`), around the function it differentiates; symbolic build /
predict / evaluate see passthrough behavior.

## Invariants (the short list)

1. **The numpy backend is the semantic reference and Keras' own test suite is
   the referee.** Where behavior is unspecified, do what numpy-backend does;
   a deviation without a comment naming it is a bug.
2. **No silent numpy fallbacks in differentiable paths.** Missing ops raise
   `NotImplementedError` — loudly, via PEP 562 module `__getattr__` or an
   explicit raise. A fallback would silently detach gradients, and the
   op-coverage tally is only honest if missing means loud.
3. Host-side numpy appears only in three sanctioned roles: creation-time
   constant tables, terminal conversions, and RNG sampling. Never between a
   model input and a returned tensor.
4. **Copy-on-convert.** Every numpy buffer entering a Tensor is copied,
   because tinygrad wraps zero-copy and reads lazily.
5. **Variables realize on assign and OWN A BUFFER** (`core._concrete`): a
   const-backed Variable has nothing for the train-step JIT to pin, its
   value is baked into the capture and every later update is lost in
   replay. tinygrad 0.14 no longer turns a CONST into a buffer through
   `.contiguous().realize()`, which froze `Mean.count` and Adam's
   `iteration` silently (receipt: `test_jitted_train_step_keeps_every_
   variable_in_step_with_eager`). Long tensor loops bound their lazy graphs
   explicitly. A lazy graph must never outlive the buffers it reads.
6. **Monkeypatches are a closed, minimal set** — `Tensor.__bool__`,
   `__array__`, `__float__`, `__int__`, `__index__`, `__abs__`,
   `DType.__str__` (`__repr__` stays tinygrad's), and the binary dunders
   (`__add__` … `__ne__`, `__matmul__`) which answer `NotImplemented` for
   a `KerasVariable` operand only, so `tensor + variable` reaches the
   Variable's reflected op instead of tinygrad's "Could not infer dtype".
   One table in keras-core is written to as well: every tinygrad `DType`
   is added to `keras.src.backend.common.dtypes.PYTHON_DTYPES_MAP` under
   its Keras name (`setdefault`, tinygrad objects as keys only) — keras
   3.16 gives a backend no other way into `standardize_dtype`.
   All are interop shims that add missing behavior, with one named
   exception: `Tensor.__bool__`
   deliberately REPLACES tinygrad's always-raising implementation
   (single-element truthiness, numpy semantics). Nothing else may override
   an existing tinygrad attribute, and op implementations never depend on
   any of these patches.
7. Scalars are shape `()`, not `(1,)`.
8. int8 matmul accumulates in int32 (quantized inference corrupts otherwise).
9. Random ops are numpy-Generator sampling under Keras seeding —
   bit-reproducible against the reference backend — EXCEPT inside the
   trainer's `device_rng_scope`, where dropout/normal/uniform seeded by a
   SeedGenerator or by None (Keras' global generator) sample on-device
   (tinygrad threefry): those draws are deterministic under Keras seeding
   (the stream is seeded from the seed state at every train-function
   build; receipts in `tests/test_backend_regressions.py`) but
   NOT numpy-bit-parity — the scoped deviation whose decision record is
   `docs/device-rng.md`. Samples are autograd constants on both paths.
10. `custom_gradient` is honored only under the trainer's tape; elsewhere it
    is a forward passthrough by design.
11. Every keras-core touchpoint has an anchor in the loader's patch table —
    added in the same change that creates the touchpoint.
12. **A differentiable op never realizes anything on the path to what it
    returns.** tinygrad (0.13 and 0.14, re-probed) replaces a realized tensor's graph with its
    buffer and `Tensor.gradient` then returns ZEROS upstream of it, without
    an error; a host read (`.item()`, `convert_to_numpy`) does the same to
    every `.contiguous()` node upstream of the value it reads. (tinygrad
    master, probed at 840de9f on 2026-12-14: the explicit realize still
    does, the host read no longer — the `mechanism` canary in
    `tests/test_host_reads.py` is red there, which is its job; `host_read`
    goes when the pin reaches a release with that behavior.) Loops bound
    their kernels with `contiguous().contiguous_backward()`; a host-side
    validity check reads a side graph rebuilt from the detached input and
    is skipped under the trainer's tape (`core.in_custom_gradient_tape`).
    Host reads of data-dependent values (predicates in `cond`/`while_loop`,
    counts in `nonzero`/`bincount`, tensor-valued shape arguments in
    `split`/`repeat`/`roll`/`pad`/`full`/`arange`/`eye`/`quantile`, the
    `__bool__`/`__float__`/`__int__`/`__array__` dunders, `_index_int`) go
    through `core.host_read`: under the trainer's tape (the forward of a
    train step) the read realizes, then every other live tensor's graph
    is restored, so the value is what it was and no `.contiguous()` node
    shared with the loss stays materialized. Detaching the read does not
    achieve this (same UOp objects). OUTSIDE the tape `host_read` is a
    plain read (since 2026-12-14): the restore drops what the read
    computed, so every read re-executed its whole upstream — quadratic
    wherever an op reads repeatedly while the graph grows (keras'
    `Equalization`, 27 reads per call: three chained cost 4276 kernels
    against 621; keras' own `test_random_augment_randomness` went from
    171 s to the referee's 900 s timeout between 2026-09-28 and that
    day, unnoticed because no full referee ran in between). Nothing the
    backend owns differentiates outside a train step; raw-tinygrad code
    that does gets tinygrad's own read semantics unless it opens
    `core.custom_gradient_tape()` around its forward.
    `convert_to_numpy` remains the one terminal read (predict / evaluate /
    metrics, after the gradient). Where a lazy graph is not affordable the
    op says so: a Jacobi iteration past `linalg._JACOBI_LAZY_ROUNDS`
    realizes per round, carries no gradient, and RAISES inside a train
    step. **The trainer builds the gradient graph BEFORE any realize of
    the step** (`compute_gradients` first, then ONE `Tensor.realize` of
    the loss and every gradient, then the loss tracker's `update_state`,
    then `optimizer.apply`): a realize swaps every
    `.contiguous()` node it materializes for its buffer, so a tracker
    update that ran first zeroed the gradient upstream of any forward
    barrier — every rnn `_cut`, `log1p`'s compensated form, a linalg loop
    (found 2026-09-28: Embedding+LSTM weights did not move while the
    Dense head trained). A built graph is immune. Receipt:
    `test_train_step_gradients_survive_forward_barriers`. The single
    realize is a cost rule, not a correctness one: left lazy, the tracker
    update and every variable assign realize alone and each re-executes
    the backward stretch it shares with the others (LSTM(32) over 10
    steps: 299 kernels per eager step, 105 with it; 761 on tinygrad
    master, which recomputes a shared `.contiguous()` node per consumer).
    Receipt: the kernel bound in `test_lstm_eager_train_step_is_bounded`.
    Receipts: `tests/test_backend_regressions.py`
    (`test_linalg_gradients_are_not_silently_zero`) and
    `tests/test_host_reads.py`, whose `mechanism` entry asserts that a raw
    `.item()` still zeroes gradients on the pinned tinygrad — the day it
    stops, `host_read` can be retired.

## Known leaks and quirks (accepted, not aspirational)

- **The train step is TinyJit-compiled; everything else stays eager.**
  One capture per batch signature (partial final batch = its own capture);
  weight propagation via pinned buffers (in-place `Tensor.assign`, the
  tinygrad-optimizer pattern). The safety story: tinygrad (0.13, re-checked on 0.14) raises
  `JitError` on any host data access during capture, so every freeze
  hazard (host RNG, `.item()`, `ops.cond` schedules) fails loudly at
  capture and the trainer falls back to eager with a warning. Static
  eager gates: custom `train_step`, seed-generator layers not on
  `_device_rng_covers`'s exact-type list (covered layers keep the JIT
  because their draws are on-device — Dropout subclasses and, since
  2026-09-28, the LSTM/GRU/SimpleRNN cells, whose `DropoutRNNCell`
  mix-in owns a SeedGenerator unconditionally and had silently gated
  every recurrent model to eager, warning-free),
  LossScaleOptimizer, gradient accumulation, EMA, non-empty
  custom-gradient tape (quantized training), `run_eagerly`. Escape hatch
  `KERAS_TINYGRAD_TRAINER_JIT=0`. Eager-vs-jit verified bit-for-bit over
  12 scenarios; ~5–15x steady-state steps/sec. test/predict remain
  eager per-step compilation. `train_on_batch` / `test_on_batch` reset
  the metrics first, like the tensorflow/jax/torch trainers (the numpy
  trainer this one was ported from does not, and ours reported a
  running mean until 2026-09-28).
- Fused `lstm` / `gru` / bidirectional kernels are loud stubs; `cudnn_ok`
  answers False so recurrent layers always take the generic scan (correct,
  differentiable, slow).
- float8 interop is a recast dance: fp8 tensors are built as float32 buffers
  and cast on-device; `convert_to_numpy` re-quantizes through `ml_dtypes` to
  match other backends' array dtype.
- **A host read in the middle of a forward pass zeroes gradients upstream
  of it** (the mechanism of invariant 12). The backend's own reads are
  covered since 2026-09-28 inside a train step (`core.host_read` under
  the trainer's tape, 22 sites that gave WRONG gradients before — not
  zero: the factors that did not pass through the materialized node
  survived); what remains is a keras op with a host read called from
  raw-tinygrad code that differentiates without opening the tape, and
  code the backend does not own: a custom layer calling `.item()` /
  `convert_to_numpy` on an intermediate, or an eager linalg host check
  (cholesky's non-PD raise, `eig`'s symmetry gate, the Jacobi convergence
  warning) whose INPUT comes out of a caller graph holding `.contiguous()`
  nodes. Under the trainer's tape linalg does no host reads at all —
  cholesky then yields NaN on a non-PD input like the jax backend under
  tracing, the convergence warning is not evaluated, and `eig` raises (its
  gate is what keeps a non-symmetric input from a silent wrong answer).
  The price of the side graph: eager `cholesky` and SMALL eager
  `eigh`/`svd` compute their iteration twice.
- **Lazy graphs are not free, and Jacobi is where it shows.** Held as one
  differentiable graph, eigh/svd cost superlinearly in rotation rounds
  (svd of (4, n+4, n), CPU: n = 12 → 45 s / 0.8 GB; n = 20 — keras' own
  `test_svd` — passed 6 GB and, uncapped, stalled an 8-core box on
  2026-09-21). Hence `_JACOBI_LAZY_ROUNDS` (110): up to ~10 columns for
  eigh, ~12 for svd, the iteration is lazy and differentiable; above, it
  realizes per round like before — in eager use those results have ZERO
  gradient for a raw-tinygrad caller (silently; nothing can be raised at
  that point), inside a train step the op raises. The real fix is a
  closed-form re-attachment (values from the realized iteration, gradient
  from the eigh/svd perturbation formulas on a small lazy graph) — not
  done. The elimination loops (inv/solve/det/lu/cholesky, n steps) are lazy
  at every size; 32×32 measured fine, large n is unmeasured.
- The test subprocesses and the referee run under resource caps
  (`tests/_limits.py`; `REFEREE_MEM_MB` / `REFEREE_TEST_TIMEOUT` in
  `scripts/referee.sh`) because of that incident: a runaway graph is a red
  test, not a dead machine.
- linalg computes internally in float64 regardless of input dtype; fine on
  CPU, a cost on accelerators, and unavailable on a device without
  float64 (WebGPU). Float `floor_divide` / `mod` take the quotient in
  float64 too, for the floor of the EXACT quotient (tinygrad has no exact
  `fmod`) — but only where the device's renderer has float64
  (`numpy._device_has_float64`). Where it has not, float32 keeps the floor
  of the rounded quotient, so the same model can answer `4.2 // 1.4`
  with 2 on CPU and 3 in an exported WebGPU step: a device-dependent
  result, chosen over an export that fails. An integer-exact version that
  would be the same everywhere is possible and not written. `power` with
  a 16-bit float result computes in float32.
- `top_k` on floats sorts an integer key built from the bit pattern
  (`math._descending_order_key`), not the values: tinygrad's sort is a
  network of maximum / minimum, which lose a NaN, and numpy ranks NaN
  highest. The values are gathered back from the input.
- `scatter_update` applies updates one masked `where` at a time to preserve
  numpy's duplicate-index ordering — O(updates) graph depth.
- `scatter` is built as a one-hot matmul; the one-hot exists only
  symbolically — tinygrad fuses it into the reduce kernel, so memory stays
  flat (measured 2026-08-29: 0.4 GB peak at 1M slots × 50k updates, capped
  subprocess). The cost is compute, O(slots × updates) fused work: ~4 s at
  that extreme scale, negligible below it. Differentiable w.r.t. values.
- Quantized training pays twice: `compute_gradients` composes VJPs in
  O(blocks²) lazy-graph builds, and a non-empty custom-gradient tape gates
  the train-step JIT off — the slowest configuration on both axes at once.
- The zig-cc shim (`scripts/zigcc`, README/CONTRIBUTING) is a workaround
  for clang-less machines, not a product feature of the backend.
- **tinygrad rewrites float algebra as if it were exact**, and the backend
  inherits what it does not catch. On 0.14.0: `x / x` is 1, `x - x` is 0
  and `0 * x` is 0 whatever `x` holds (0/0, inf - inf and 0 * inf are not
  NaN), and a comparison of a constant expression with itself folds as an
  integer one would (so `x != x` is False on a NaN constant). On 0.14.0
  and master alike: `a <= b` is `not (a > b)`, true as soon as either side
  is NaN, where numpy says false; `sign(nan)` is 1; `maximum` / `minimum`
  inside `sort` drop a NaN. Caught:
  - every NaN test in the sources reads the bit pattern
    (`numpy._nan_mask`); nothing calls tinygrad's `isnan` or writes
    `x != x` on a Tensor;
  - `less_equal` / `greater_equal` are spelled `strict | equal` on floats,
    and the op bodies were audited for their own `<=` / `>=` on 2026-12-20:
    `sparse_plus`, `sparse_sigmoid`, `histogram` and `gammainc` returned a
    finite answer for a NaN input and are fixed; the ones left compare
    integers, are masked by an `isfinite`, or sit next to an expression
    that carries the NaN through;
  - `divide(x, x)` on one and the same tensor answers NaN where x is 0,
    infinite or NaN.
  NOT caught: the three 0.14.0 rewrites anywhere the rewriter finds them
  on its own, across op boundaries — `ops.subtract(x, x)`, `0 * inf`, a
  numerator it can prove to be zero over a zero denominator. They are
  right on master. Two keras 3.16 tests see it (`test_nanvar` /
  `test_nanstd` with keras' backend-agnostic implementation, `axis=()`:
  0/0 comes back 0); guarding every division for it was weighed and left
  out — it would put a three-way select behind each `divide` in every
  model for a release that is already fixed upstream.
- **The backend is declared NOT thread-safe** (`IS_THREAD_SAFE = False`,
  next to the `SUPPORTS_*` flags). Keras then runs callback hooks inline
  instead of on a thread pool, so every host read happens on the thread
  that launches kernels. tinygrad sets kernel arguments in place on one
  kernel object per program and its allocator has no lock; a read from a
  second thread on an asynchronous device (CL, 2026-10-02) returned a
  stale buffer about one evaluate in three. The numpy backend says True
  and was the port source; tensorflow says False.
- Sparse and ragged tensors and string preprocessing layers are deliberately
  out of scope (`SUPPORTS_*` flags say so up front). Complex dtypes are
  **complex-lite interop only**: `view_as_complex`/`view_as_real` work via
  core's `ComplexTensor` wrapper with a closed op set (enter/leave through
  `convert_to_tensor`/`convert_to_numpy`/`cast`-to-complex64, `real`/`imag`,
  pairwise `+`, python-scalar `*`). Complex ARITHMETIC (tensor multiply,
  matmul, reductions, conjugate, ...) remains out of scope and raises a
  uniform loud `NotImplementedError`; `SUPPORTS_COMPLEX_DTYPES` stays False.
  The tier boundary (interop vs arithmetic) and the rule for extending the
  wrapper's op set: `docs/complex-support.md`.
- The backend sources live ONCE: `src/keras_tinygrad/src/` (since
  2026-09-21 in the pluggable-backend package shape; until 2026-08-30 they
  were a snapshot of a sibling keras clone; that clone is now a leftover
  and no tool reads it.) The referee clones the pinned
  keras tag on its own into `.referee/`.

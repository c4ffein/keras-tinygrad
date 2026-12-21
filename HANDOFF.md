# HANDOFF — current state of keras-tinygrad (2026-12-21)

The short version for whoever picks this up next, human or agent. Numbers
are the tallies of record; re-verify with the commands given rather than
trusting them. The full dated log of how every piece came to be — every
review pass, every bug and its receipt — is `docs/history/handoff-log.md`.

## What this is

A tinygrad backend for stock Keras 3, shipped as a pip package. The backend
sources are `src/keras_tinygrad/src/` (pluggable-backend layout:
`ops/{core,image,linalg,math,nn,numpy}` + `random`, `rnn`, `trainer`,
`layer`, `export`). Two keras lines are supported from that one tree.
Keras >= 3.16 loads the package by name (`KERAS_BACKEND=tinygrad` +
`KERAS_ALLOW_UNOFFICIAL_BACKEND=1`, both defaulted by
`import keras_tinygrad`); on keras 3.15.x a meta-path import hook grafts
it onto the PyPI wheel with six match-exactly-once source patches. Both
ways in: `docs/how-it-works.md`. Keras' own test suite is the referee, on
both tags.

Two more halves: `keras_tinygrad.webgpu` exports a Keras train step as a
self-contained WebGPU bundle, and `js/` is the npm package that runs such
bundles in a browser (`keras-tinygrad`) and traces models in-tab under
Pyodide (`keras-tinygrad/trace`). `js/demo/` is the proof rig for both.

## Pins and versions

| what | value |
|---|---|
| keras | `>=3.15,<3.17` since 2026-12-21 (owner, 2026-12-14: "all in" on 3.16 before tagging). 3.15.1 and 3.16.0 are the versions of record; `VERIFIED_KERAS_VERSIONS` holds 3.15.0, 3.15.1, 3.16.0. `.venv` still holds 3.15.1 (uv keeps a locked version that satisfies the new pin), so a bare `make` target runs on 3.15.1 and `KERAS=3.16.0` on the other |
| tinygrad | `>=0.14,<0.15` (moved from 0.13 on 2026-09-21). 0.14.0 is still the newest release (PyPI, 2026-12-14); master is 1,652 commits ahead and calls itself 0.14.0 too: open item 12 |
| python | `>=3.11` |
| package version | 0.2.0 in pyproject, **untagged** — PyPI holds 0.1.0 only |
| npm package | 0.0.1, **never published** |

## Tallies of record (tinygrad 0.14.0; keras v3.15.1 and v3.16.0 tags)

The layers trees, the ops suites and `make verify` were all rerun
2026-12-21 after the last source edit, one job at a time on 4 cores. The
last row is the reading from before that edit (it gave float
`floor_divide` / `mod` a float32 path for devices without float64; the CPU
path those targets exercise did not change).

| | keras v3.15.1 | keras v3.16.0 |
|---|---|---|
| layers tree, preprocessing included (`make referee [KERAS=3.16.0]`) | **5 failed / 1,988 passed / 215 skipped / 1 xpassed** in 27:07 — the failed set equals `scripts/referee-baseline-3.15.txt` | **3 failed / 2,316 passed / 227 skipped / 1 xpassed** in 45:17, plus 1 run in a process of its own and failed — equals `scripts/referee-baseline-3.16.txt` (4 entries) |
| ops suites numpy + linalg + math + image + nn + core | **3 failed / 6,707 passed / 751 skipped** in 13:22 | **5 failed / 9,167 passed / 807 skipped** in 15:57 |
| `make verify` | 73 passed / 1 skipped (the CL test, opt-in) | 73 passed / 1 skipped |
| `smoke tutorial examples fuzz fuzz-grad vendor-check readme-check` | green; fuzz 100/100, fuzz-grad 60/60, examples 4/4 | green; fuzz 100/100, fuzz-grad 60/60, examples 4/4 |

- The layers failures: 3.15.1 has 2× upstream float8, 2× RandomCrop, 1×
  AutoContrast (reasons in README "Status"); 3.16.0 has the same RandomCrop
  ×2 and AutoContrast, no float8 (3.16 rewrote those tests on `ops.grad`),
  and `RandAugmentTest::test_random_augment_randomness`, the `!` entry
  (open item 11).
- The ops failures: `unique` and `vectorize` on both (data-dependent
  shapes, decision pending: `docs/unique-vectorize.md`); `test_cross` on
  3.15.1 only (fixed upstream in 3.16); on 3.16.0 only,
  `test_std_complex_functional_output_dtype` (complex arithmetic is tier 2,
  `docs/complex-support.md`) and `test_nanvar` / `test_nanstd`
  `_backend_agnostic` (open item 11). The ops suites have no baseline
  file: the referee prints these as NEW FAILURES and exits 1, which is the
  expected reading of an ops run.
- The numpy + linalg + math + image tally of the earlier record (3 failed
  / 6,139 passed / 725 skipped on 3.15.1) is inside the six-suite line
  now; `nn_test.py` could not be counted before 2026-12-20 (12 of its
  tests need torch on 3.15, the whole file on 3.16; the referee venv has
  torch since).
- **Rerun the whole tree after any change to the backend sources; a slice
  does not see everything.** Twice now: the tree was NOT at baseline
  between 2026-09-28 and 2026-12-14 (the `core.host_read` commit pushed a
  RandAugment test into the timeout), and on 2026-12-21 a rewrite of
  `divide_no_nan` that passed every ops suite and `make verify` broke
  `DenseTest::test_quantize_float8_fitting` in the layers tree (tinygrad
  0.14.0 cannot fold `FDIV(1.0, const)`; fixed the same day).
- **Ask what a numeric change does to the WebGPU export before calling it
  done.** The float64 `floor_divide` / `mod` of 2026-12-20 passed every
  suite on both lines and broke the export of any model with a float
  `mod` (`KeyError: dtypes.double`; WGSL has no f64). No suite exports
  arbitrary ops; the owner's question found it. Receipt since:
  `test_float_mod_and_floor_divide_still_export_to_webgpu`.
- `make e2e` 4 passed / 1 skipped (Pyodide flow is network-gated) is the
  2026-09-28 reading, not rerun. `make referee-cl` and `make bench` were
  not rerun after the 3.16 work either (bench: `moments` and
  `divide_no_nan` changed shape, both on the train step).

## How to run anything

```sh
make verify KERAS=3.16.0   # ANY target on the other keras line (overlay, nothing reinstalled);
                           # without KERAS a target runs on the keras .venv holds (3.15.1)
make referee KERAS=3.16.0  # the layers tree on the v3.16.0 tag (~45 min + the isolated test)
make verify          # lint + format + undefined-names pass + fast tests (~3 min)
make smoke tutorial examples fuzz fuzz-grad vendor-check readme-check
make referee         # Keras' layers tree (~30 min); clones the pinned tag into .referee/
make referee-quick   # ~1 min slice: backend/optimizer/core ops + Dense
bash scripts/referee.sh keras/src/ops/numpy_test.py   # any keras path
make browser-assets  # every generated browser artifact -> js/demo/build/ (gitignored)
make e2e             # headless Chromium drives the hub through five asserted flows
make referee-cl      # the quick slice on tinygrad's OpenCL device, no GPU needed (PoCL from PyPI)
make bench           # CPU benchmark vs the tensorflow/jax/torch backends (~8 min; bench/results/)
uv run python scripts/run_keras_guide.py <path/to/keras-io/guides/x.py>   # one keras.io guide, capped
cd js && bun test/run.mjs                              # the npm package's own tests
```

This box has no clang and no root, and tinygrad's CPU device needs a clang
(it shells out to `$CC` with clang-only flags; the box's gcc cannot stand
in). `scripts/zigcc` is the stand-in — `zig cc` from the `ziglang` wheel,
installed by `scripts/zigcc --install` into `.zig/` (gitignored) — and the
Makefile and `referee.sh` install and select it by themselves when no
`clang` is on PATH. Real CI uses clang. Until 2026-12-14 the shim was a
per-user script outside the repo (`~/.local/bin/zigcc`) whose interpreter
was a venv outside it too (`/home/dev/workspace/zig-venv`); that venv was
gone on 2026-12-13 — the second time, the first was `ktg-venv` — and
every `make` target that compiles failed with `FileNotFoundError: ...
zigcc`. The dead file is still at `~/.local/bin/zigcc`; nothing in the
repo reads it any more. Every test subprocess and the referee run under resource caps
(`tests/_limits.py`): an uncapped runaway graph pinned this box once.
**One referee at a time on this box.** It is a 31 GB container host shared
with other containers; the caps are per process, and two layers trees in
parallel plus one runaway test took it down again on 2026-12-14 (this
container peaked at 20 GB, the owner had to fire the OOM killer by hand).

## The rules (do not regress them)

`docs/architecture.md` holds the twelve invariants; update it in the same
diff that moves a boundary. The load-bearing ones: the numpy backend is the
semantic reference; Keras' own tests are the referee, a red test stays red
(never skipped, never worked around); no silent numpy fallbacks in a
differentiable path, loud `NotImplementedError` over a wrong answer;
copy-on-convert; monkeypatches additive and guarded only; every keras-core
touchpoint has a loader anchor; a differentiable op never realizes on the
path to what it returns (host reads go through `core.host_read`).

The owner reviews and commits every diff himself. Never commit or push.

## Open items

Technical, smallest first:

1. `ops.unique` / `ops.vectorize` — loud stubs; data-dependent output
   shapes need a design decision (`docs/unique-vectorize.md`).
2. Fused RNN kernels — the generic scan is correct and slow.
3. Jacobi eigh/svd above `linalg._JACOBI_LAZY_ROUNDS` carry no gradient
   (raise inside a train step); the real fix is closed-form re-attachment.
4. test/predict paths are eager per step; only the train step is jitted.
5. **CPU benchmark of record exists** (`make bench`, `bench/README.md`,
   `bench/results/2026-12-14-cpu-3cd22935c208.md`; the 2026-09-28 file
   next to it is the run before item 7c): MLP / small CNN /
   LSTM across tinygrad, tensorflow, jax, torch, same 4 pinned cores, same
   init, same data, one capped process each; per-step losses agree across
   all four backends for the first 10 steps (the like-with-like
   proof). Steady train step, this box: MLP 0.015 s vs 0.002-0.003 s;
   CNN 0.066 s vs 0.009-0.015 s; LSTM 0.79 s vs 0.006-0.011 s; tinygrad's
   first step is compile-bound (34 s for the LSTM). The two files are not
   comparable column to column — the other backends are about twice as
   fast in the December one, the box was busier in September; the
   same-day before/after is in item 7c. Read as facts about this
   run on this box. No real-GPU run of record for anything; the
   browser bench is SwiftShader-only. This box has no GPU and no root.
   Two no-hardware paths exist since 2026-09-28: `make referee-cl`
   (`scripts/with_cl.sh`: PoCL from PyPI behind the system ICD loader →
   tinygrad's OpenCL renderer on the CPU; referee-quick slice **244
   passed / 1 failed (the known float8) / 18 skipped** in 3:06, same
   failed set as CPU) and `DEV=PYTHON::sm_80|METAL|gfx1100` (tinygrad's
   UOp interpreter with that GPU's renderer rules; a 4-step MLP fit takes
   10-20 s, so spot checks only). Neither is a GPU: memory model, driver
   and timing stay unverified until the owner's Metal box or a cloud
   runner runs the referee.
   The CL path already paid for itself: `model.evaluate` was
   intermittently WRONG there (224.0 or 0.0 instead of the predict-MSE,
   ~1 run in 3). Root-caused 2026-10-02, OURS: the backend declared
   `IS_THREAD_SAFE = True` (copied from the numpy backend; tensorflow says
   False), so keras' `CallbackList` dispatched batch-end hooks to a
   ThreadPoolExecutor and the per-batch metric read ran on a worker thread
   while the main thread launched the next batch's kernels — tinygrad sets
   kernel arguments in place on one `cl_kernel` per program and its LRU
   allocator has no lock, so the worker's launch ran with the other
   thread's arguments and the copyout returned a stale buffer (7×32 =
   224). The CPU device's launch path is synchronous, which is the only
   reason it never misfired there. Fix: `IS_THREAD_SAFE = False` — every
   host read stays on the thread that drives the device. Receipts:
   `tests/test_device_cl.py` (thread-affinity spy, runs everywhere; a
   40-evaluate agreement loop under `KERAS_TINYGRAD_TEST_CL=1` +
   `scripts/with_cl.sh`, the one skip the suite allows, reason stated),
   probe 10/10 after vs ~1 in 3 wrong before, `make referee-quick` same
   tally as before. This is exactly the class of bug a real GPU would have
   surfaced in production; the emulated device found it first.
6. ~~`tensor + Variable` raises~~ FIXED 2026-09-28: tinygrad's binary
   dunders answer `NotImplemented` for a KerasVariable operand so python
   reaches the Variable's reflected op (ops/core.py, next to the DType
   patch; receipts `tests/test_variable_interop.py`: 17 operators, a
   layer written `inputs * self.w + self.b` trains bit-for-bit like its
   keras.ops twin, junk operands keep tinygrad's own error; `abs(Variable)`
   too — tinygrad had `abs()` but no `__abs__`, keras' own
   `variables_test.test__abs__` was red). Referee: `VariableOpsCorrectnessTest`
   37/37; the slice's other 114 failures are complex64/128 dtypes (declared
   unsupported), the torch-dtype test and the known float8. The keras.io
   guide that found it now gets past the backend and fails on a
   keras-io-vs-3.15.1 issue that the TENSORFLOW backend reproduces
   identically (its `load_own_variables` store key resolves to the
   kernel) — upstream script, not ours.
7. ~~LSTM is unusably slow on CPU~~ FIXED 2026-09-28, three stacked causes
   (`tests/test_rnn_perf.py`, referee `keras/src/layers/rnn` 76 passed / 3
   skipped): (a) the JIT was silently OFF for every recurrent model — the
   cells' `DropoutRNNCell` mix-in owns a SeedGenerator, the gate saw it and
   fell back without a warning; the cells now join `_device_rng_covers`;
   (b) the scan was one lazy graph over all timesteps and tinygrad's
   rewriter is superlinear in it (one steady step: 451 kernels, 90 s of 86
   in `unified_rewrite`, 0.35 s executing) — `rnn._cut` per timestep;
   (c) found by the cuts, PRE-EXISTING and silent-wrong: `train_step`
   updated the loss tracker (a realize) BEFORE `compute_gradients`, which
   zeroed gradients upstream of any forward barrier — rnn cuts, `log1p`,
   linalg loops. Gradient graph is built first now (receipt
   `test_train_step_gradients_survive_forward_barriers`). LSTM(32), batch
   32, `train_on_batch`, first / eager steady / JIT replay: T=10 85 s /
   6-7 s / **1.0 s** (was 35 s), T=25 106 / 9-10 / **1.5 s**, T=50 144 /
   35 / **6.9 s** (was >500 s). The first step is still ~300 kernels
   through zig cc. Gradients match the tensorflow backend to ~1e-7.
7b. **`train_on_batch` reported a running mean** (found chasing an "Adam
   diverges from tensorflow after step 1" that was nothing of the kind:
   Adam's arithmetic on fixed gradients is identical to numpy and
   tensorflow to the last digit; our reported loss at step k was the mean
   of the per-batch losses 1..k). The numpy trainer this one was ported
   from never resets metrics in `*_on_batch`; tensorflow/jax/torch do.
   Fixed, receipt `tests/test_on_batch_semantics.py`; keras' own
   `trainer_test.py -k on_batch` 6/6 with the drafted test-side patch
   applied to a scratch referee tree (the module refuses unknown backends
   at import — the upstream item in `docs/history/upstream/keras-pr/`).
7c. **Two cost bugs in the step and in eager reads, both ours** (found
   2026-12-14 while probing tinygrad master). (a) `train_step` left the
   loss and the gradients lazy, so the loss tracker and every variable
   assign in `optimizer.apply` realized alone and each re-executed the
   backward stretch it shared with the others — the backward pass ran
   about once per weight. One `Tensor.realize(loss, *gradients)` after
   `compute_gradients` (the exported browser step always did this).
   Kernels per steady jitted step, 0.14.0: LSTM(32) T=10 322 → 128 (0.55
   → 0.29 s; eager 299 → 105, 7.1 → 1.7 s), Conv+BN+Dropout 307 → 114
   (89 → 25 ms), MLP within two kernels; losses equal to the last digit
   or 1 ulp. Receipt: the kernel bound in `tests/test_rnn_perf.py`, now
   below the old figure. On `bench/`'s own models, HEAD vs the change,
   same day, same cores: MLP 30.3 → 14.6 ms a step, CNN 331 → 67 ms,
   **LSTM 744 → 794 ms** (first step 56 → 32 s). That LSTM is not
   measuring the recurrence: two kernels are ~640 of its ~710 ms, one of
   them the dense one-hot gradient of `Embedding(10000, 64)`, which runs
   324 ms fused into the momentum update and 416 ms alone, while the
   recurrence itself went 76 → 40 ms. An `Embedding` whose gradient is
   O(vocab) is the next thing worth fixing there; deferring every assign
   of the step into one realize (tinygrad's own optimizer pattern) would
   keep both the sharing and the fusion, and is a bigger change to
   invariant 5. (b) `core.host_read` restored every graph after each
   read, which also threw away what the read computed: every read
   re-executed its whole upstream, quadratic where an op reads repeatedly
   while the graph grows (keras' `Equalization`: 27 reads a call; three
   chained 4276 kernels instead of 621). The restore now applies under
   the trainer's tape only; outside it the read is plain. **This narrows
   what `host_read` guarantees** (architecture invariant 12 says how):
   raw-tinygrad code that calls a keras op with a host read and then
   differentiates must open `core.custom_gradient_tape()` around its
   forward. Owner's call whether that trade is right; the alternative
   measured was materializing every live tensor a read depends on (490
   kernels, same on master) — rejected here because it realizes large
   lazy tensors a read only touches a corner of. Receipts:
   `tests/test_host_reads.py`.
8. keras.io guides as a second referee: `scripts/run_keras_guide.py`
   (capped runner, `--no-plot-model` stands in for graphviz) ran 8
   canonical backend-agnostic guides — 6 pass (5 in ~1 min total;
   `functional_api` in 12 min on 2026-10-02 with the real 170 MB CIFAR
   download and its Embedding+LSTM(128) section, after the LSTM fix —
   it timed out at 15 min before), 2 fail on keras-io-vs-3.15.1 script
   issues the tensorflow/numpy backends reproduce. A `scripts/guides.sh` +
   `guides-baseline.txt` in the referee's shape is the proposal; 23 of
   the 35 guides import tensorflow/jax/torch at the top and would need
   the referee venv.
9. **Browser runner conveniences the July spikes had and `js/` does not**
   (audit 2026-10-02, `docs/history/experiments-2026-07/README.md`): weight
   readback/write-in on a live runner (`COPY_SRC|COPY_DST` + a weightBufs
   map), the optimized-I/O runner (`queue.writeBuffer` uploads, optional
   loss readback — 3-30x on Firefox's 100 ms fence tick), a forward-only
   export, a fake-WebGPU plumbing test of the emitted runner, a JS
   safetensors writer, conv nets through the Keras browser path. None is
   a backend feature; the first two are the ones worth having back.
10. Upstream tinygrad candidates: Tensor slice bounds in `__getitem__`
   (blocks RandomCrop), argfix's exact-class check, the dunders patch
   (`docs/history/upstream/tinygrad-draft.md`).

11. **keras 3.16 — supported since 2026-12-21; what is still open on
   it.** 3.16 (released 2026-12-03) loads a backend it does not ship by
   name (`keras_<name>.src`, gated by `KERAS_ALLOW_UNOFFICIAL_BACKEND=1`
   for names outside `mlx` / `openvino` / `paddle`), which is this
   package's layout, and it moved the backend contract. How the port went
   (2026-12-14 to 12-21; the dated detail is in `CHANGELOG.md`):
   - The way in: `__init__.py` probes the installed keras on disk; on 3.16
     no hook and `KERAS_ALLOW_UNOFFICIAL_BACKEND` defaulted to `1`, on
     3.15.x the hook as before. `src/__init__.py` exports the 3.16 shape
     (`ops`, `random`, `rnn` as modules, an `__all__` equal to the in-tree
     backends') or the flat 3.15 names, never both. 3.16 has no dtype
     hook: core registers every tinygrad `DType` in keras'
     `PYTHON_DTYPES_MAP` (architecture invariant 6 names the write).
   - The ops: the first run of four ops suites on 3.16 had 121 failures,
     `nn_test.py` could not be collected, and I had widened the pin before
     running them — taken back the same day. A week later: 5 failures
     over six suites, stated in "Tallies of record". Most of the 121 were
     3.16 changes to follow (`pad` forms, `top_k(is_stable=)`, x64 mode,
     `gaussian_blur` / `affine_transform`, `binary_crossentropy` dtype);
     about twenty were wrong answers on BOTH lines that only 3.16's tests
     ask about (CHANGELOG "Fixed", first entry). Two places branch on the
     keras line inside the ops (`core.KERAS_GE_316`: `gaussian_blur`'s
     kernel orientation and `data_format`), because the numpy reference of
     the installed keras is the semantic reference and it changed meaning.
   - **x64 mode**: on 3.16 `convert_to_tensor(x)` without a dtype narrows
     a 64-bit Tensor (`docs/float64-promotion.md`, addendum). On 3.15
     nothing changes.

   **Still red on 3.16, each for a stated reason:**
   - `RandAugmentTest::test_random_augment_randomness` (layers tree, the
     `!` entry). Keras 3.16 rewrote `Equalization`'s histogram as a
     256-iteration Python loop of lazy ops (3.15 called `bincount`, whose
     host read happened to cut the graph); `RandAugment` chains every
     augmentation through `where` with nothing realized in between, and
     tinygrad 0.14.0's scheduler is superlinear in that graph: three
     chained `Equalization` layers on a (2, 8, 8, 3) batch take 132 s and
     5.1 GB, 50 s and 0.4 GB with a realize between them, and **64 s and
     0.35 GB unchanged on tinygrad master** — waiting for tinygrad 0.15.
     The test ITSELF on master 840de9f (2026-12-21, the 3.16.0 referee venv
     with `PYTHONPATH` on a master checkout, 8 GB cap): **passed in 68 s**.
     "0.15" is shorthand for "the first release that carries those
     commits": there is no such release yet.
     Tried and removed: a bound in `convert_to_tensor` realizing any eager
     graph past N uops (at N = 2048 it cut inside keras' loop, specialized
     586 kernels and took 656 s). In the referee it runs alone under
     `REFEREE_TEST_TIMEOUT` and `REFEREE_ISOLATED_MEM_MB` (6144): on
     2026-12-21 it died of `MemoryError` after 66 s. **For a user this is a
     performance cliff, not a wrong answer**: `RandAugment` (or several
     `Equalization` layers) called eagerly on keras 3.16 + tinygrad 0.14.0
     can take minutes and gigabytes. Inside a `tf.data` pipeline those
     layers run on tensorflow and are not affected.
   - `test_nanvar_backend_agnostic` / `test_nanstd_backend_agnostic`
     (ops/numpy): keras' own composition of nanvar, switched on by a
     test-only flag, at `axis=()`: the numerator folds to a constant 0 and
     tinygrad 0.14.0 rewrites `0 * (1 / count)` to 0 where count is 0
     (numpy: NaN). Correct on tinygrad master. The backend's own `nanvar`
     / `nanstd`, what users get, pass. Guarding every `divide` for it was
     weighed and left out (architecture "Known leaks"); the guard,
     `((a == 0) & (b == 0)).where(nan, a / b)`, does make the test pass
     (tried 2026-12-21, not kept).
   - `test_std_complex_functional_output_dtype` (ops/numpy): `std` of a
     complex input. Two lines of code (var(re) + var(im)) would pass it; I
     wrote them and took them out, because `docs/complex-support.md` makes
     any op beyond the interop set a tier crossing that needs the memo
     updated first. Owner's call (below).

   **The referee on a 3.16 tag** needs nothing by hand any more:
   `make referee KERAS=3.16.0`. Default address-space cap 10240 MB (the
   tree peaks at 8.2 GB of address space / 6.0 GB RSS; 3.15.1: 5.3 / 2.5).

   What the port must NOT become: keras 3.16's `conftest.py` skips every
   test id listed in a pluggable backend's `keras_<name>/excluded_tests.txt`.
   This package ships no such file, on purpose (a red test stays red); do
   not add one. And nothing checks the 3.16 contract at import the way the
   anchors do on 3.15 — the keras-watch canary's "green, bump the pin" is
   weaker there (repo tests + smoke passed on 3.16.0 while 121 ops tests
   failed), so a new 3.16.x or 3.17 wants the full referee, ops included,
   before it joins `VERIFIED_KERAS_VERSIONS` or the pin moves. The canary
   as written opens that PR for the first version it has not recorded; do
   not merge it on its word (owner, 2026-12-14: acknowledged, no change
   asked for).

   Dropping 3.15 one day (`keras>=3.16`) would delete the import hook,
   `scripts/sync_vendor.py`, the anchor tests, the flat-name branch of
   `src/__init__.py`, `KERAS_GE_316` and the 3.15 baseline — all deletion.
12. **tinygrad master (840de9f, 2026-12-14; no release since 0.14.0)**,
   probed with keras 3.15.1 in a scratch venv. Works unchanged: training
   (MLP / CNN / LSTM, JIT and eager, eager-vs-JIT bit-for-bit), the full
   layers tree and the four ops suites (the tallies above, line for
   line), the referee-quick slice (244 / 1 / 18, as on 0.14.0). It
   compiles and schedules several times faster (eager LSTM(32) T=10
   first step: 2-3 s there, 40-170 s on 0.14.0, same box, same day).
   Red on master — 6 of the 70 tests in `make tests-fast`, each for a stated
   reason, all work for the pin bump and none before a release exists:
   - the WebGPU exporter (4 tests): the JIT capture has no `.linear`
     (`_linear` / `_linked`), `NUM_CPU_THREADS` is gone, and the NULL
     device submits a whole capture as ONE `hcq_submit` program, so a
     NULL:WGSL trace holds no per-kernel CALLs. Upstream's own
     `extra/export_model.py` there covers WEBGPU/CPU/CUDA/CL, not NULL,
     and `Tensor.export` + a UIR wire format are appearing upstream — the
     port may be a different design, not a diff. Until then the exporter
     raises a `NotImplementedError` that says so.
   - `test_host_reads`' `mechanism` canary: a raw `.item()` no longer
     zeroes gradients there, so `host_read` can be retired with that pin.
   - `test_eager_reads_outside_a_train_step...`: master re-executes a
     shared `.contiguous()` node for every separate realize (3 + 3
     kernels where 0.14.0 runs 3 + 2), so chained `Equalization` is 1751
     kernels there against 621; the candidate is in item 7c.
   Also changed, handled: a typed python scalar is `CAST(CONST weak)`
   there, not a bare `CONST` (the receipt asserts "no storage" now).

Owner's decisions pending:

- Whether `host_read`'s narrowed guarantee (item 7c b) is the right
  trade, before anything is tagged.
- Whether `std` / `var` of a complex input cross the tier boundary of
  `docs/complex-support.md` (item 11): one keras 3.16 ops test wants it,
  the implementation is var(re) + var(im).
- Whether the README's per-suite support matrix should be regenerated on
  the v3.16.0 tag (it is the v3.15.1 one, and says so).
- Whether the plugin-backends-fork leftovers go (the `keras.backends`
  entry point in pyproject, `layer.Layer` / `export.ExportArchive` /
  `standardize_dtype_hook`, the `plugins.py` probe, `KERAS_TINYGRAD_NO_HOOK`):
  no released keras reads any of them.

- Tag `v0.2.0` (rerun the full referee first; `CHANGELOG.md` has the
  notes; it removes the `keras.src.backend.tinygrad` path 0.1.0 exposed).
- First npm publish, `js-v0.0.1` — account-side steps in
  `docs/npm-publishing.md` "Status".
- Engage on keras' pluggable-backends RFC (keras#23523) as the external
  pilot; the history of that thread and the drafts: `docs/history/upstream/`.
- Whether the gammainc gradient receipt (~1 min compile) belongs in
  `make verify`; whether the fuzz case counts should rise now that linalg
  cases share them.
- The repo setting "Allow GitHub Actions to create and approve pull
  requests" for keras-watch's PR step.

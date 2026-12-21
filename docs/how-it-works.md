# How it works

Two halves: a **way into Keras**, which depends on the Keras line, and the
**backend** itself, a tinygrad implementation of the Keras backend
surface. Neither touches your Keras install on disk.

## Getting into Keras

Both Keras lines are supported and inside the pip pin: 3.16 loads the
package by name and needs no hook, 3.15.x gets it through an import hook
(see "Version support").

### Keras >= 3.16: a backend Keras loads by name

Keras 3.16 resolves a backend it does not ship as the package
`keras_<name>`: `KERAS_BACKEND=tinygrad` imports `keras_tinygrad.src` for
the ops, `keras_tinygrad.src.trainer.Trainer`,
`keras_tinygrad.src.layer.BackendLayer` and
`keras_tinygrad.src.export.SavedModelExportArchive`. That is this package's
layout, so nothing is patched and no hook is installed. The one condition
is Keras' own: `tinygrad` is not on its list of official pluggable backends
(`mlx`, `openvino`, `paddle`), and any other name loads only when
`KERAS_ALLOW_UNOFFICIAL_BACKEND` is `1`.

```mermaid
flowchart TD
    A["import keras_tinygrad<br/>(optional)"] --> B["sets KERAS_BACKEND=tinygrad and<br/>KERAS_ALLOW_UNOFFICIAL_BACKEND=1<br/>unless already set"]
    B --> C["import keras"]
    E["or: both variables set by hand"] --> C
    C --> D["keras.src.backend:<br/>get_pluggable_backend_module('src')<br/>-> keras_tinygrad.src"]
    D --> F["__all__ copied into keras.src.backend:<br/>ops, random, rnn, Variable, ..."]
```

`import keras_tinygrad` before `import keras` sets both variables when they
are unset (an explicit value always wins, an explicit refusal included), so
the two-line usage is the same on both Keras lines. With the variables set
by hand, `import keras` alone is enough.

What Keras 3.16 does NOT give a backend is a say in `standardize_dtype`,
which reads `dtype.name` off any object it does not know. tinygrad's
`DType.name` is the C spelling (`float`, `half`, `char`). The first thing
that function does with a non-string is a lookup in Keras'
`PYTHON_DTYPES_MAP`, so the backend registers each tinygrad `DType` there
under its Keras name when it loads. Additive: the keys are tinygrad
objects, none of which the table could have held.

The backend contract itself moved between 3.15 and 3.16 — `backend.numpy.x`
became `backend.ops.numpy.x`, `backend.rnn` is a module where it was a
function, the base trainer class was renamed, `ops.grad` appeared — and
one source tree serves both: `keras_tinygrad/src/__init__.py` exports the
3.16 shape (an `__all__` identical to the in-tree backends') or the flat
3.15 names, by what the installed Keras is.

### Keras 3.15.x: the import hook

Keras 3.15 selects its backend with hardcoded `elif` chains that `raise` at
import time for unknown names. There is no plugin API. So `import
keras_tinygrad` inserts a `MetaPathFinder` at the front of `sys.meta_path`
— before Keras is imported — that does exactly one thing:

**Patches** six stock Keras modules by exec'ing a copy of their source
   with exact-string replacements: the backend loader's `elif` chain, the
   `standardize_dtype` shim (tinygrad `DType.name` spellings differ from
   Keras'), the per-backend `Layer` mixin, the per-backend `Trainer`,
   `DynamicBackend`'s per-backend branch (its `__getattr__` silently
   returns `None` for unknown backends, which would crash preprocessing
   layers downstream), and `ExportArchive` (imported unconditionally, so
   its `raise` must be patched too).

The patched branches import the backend as the plain package
`keras_tinygrad.src` — the module Keras >= 3.16 resolves by name — so the
same package serves both without an alias. Nothing is served under a
`keras.src.backend.tinygrad` name: Keras 3.15 never builds a backend
module name dynamically, so the six patched import sites are the only
places the backend is named.

```mermaid
flowchart TD
    A["import keras_tinygrad"] --> B["install(): finder inserted at<br/>front of sys.meta_path"]
    B --> C["import keras"]
    C --> D{module name?}
    D -- "one of the 6 patch targets" --> F["_PatchedLoader:<br/>real source + exact-string patches<br/>(import keras_tinygrad.src)"]
    F --> G{each anchor<br/>matches exactly once?}
    G -- yes --> H["exec patched source"]
    G -- no --> I["ImportError:<br/>keras version not supported"]
    D -- "anything else" --> J["stock import, untouched"]
```

The anchor rule is the whole safety story: every replacement anchor must
occur **exactly once** in the real source. Zero or two matches means the
upstream source changed, and the import refuses to continue with a
version-mismatch error. We never guess, and we never let Keras fall through
to its own opaque `Unable to import backend` error. `install()` also
refuses to run if any patch target is already in `sys.modules` — a
half-patched Keras cannot exist.

Because the patched loader keeps the real package `__path__` and origin,
tracebacks point at the real files and every sibling module imports from
the stock install.

## The backend

`keras_tinygrad/src/` has the layout of Keras' in-tree backends (and of
`keras-team/keras-openvino` / `keras-mlx`, the split-out reference
backends): `ops/core.py` (tensors, variables, dtypes), `ops/numpy.py` (the
`keras.ops.numpy` surface), `ops/nn.py`, `ops/math.py`, `ops/image.py`,
`ops/linalg.py`, then `rnn.py`, `random.py`, `layer.py`, `trainer.py`,
`export.py`. The package `__init__` exports the `ops` subpackage, `random`
and `rnn` as modules (what Keras ≥ 3.16 reads: `backend.ops.numpy.x`,
`backend.rnn.rnn(...)`) or the flat names (what 3.15.x reads:
`backend.numpy.x`, `backend.rnn(...)`), never both: on 3.16 a flat `numpy`
would shadow Keras' own `keras.src.backend.numpy` package.

**Semantic reference: the numpy backend.** Where Keras' numpy backend
defines the expected behavior, ours ports it to tinygrad tensors
end-to-end. The generic `rnn()` scan is a straight port of numpy's, so
gradients flow through the unrolled time loop; the fused lstm/gru kernels
are only a cudnn fast path, `cudnn_ok` answers `False`, and the fused
stubs stay loud.

**Training.** The trainer plumbs data like the numpy backend (plain
`EpochIterator`, numpy batches converted per step) and takes gradients like
the torch backend — expressed through tinygrad's explicit
`loss.gradient(*tensors)` API. No `zero_grad` bookkeeping: gradients are
pure outputs, applied by Keras' backend-agnostic
`optimizer.apply(grads, variables)`. Quantized layers (int8 / int4) record
`custom_gradient` blocks on a tape during the forward pass so
`compute_gradients` can honor their backward functions; with no such blocks
the step is exactly `loss.gradient`.

**Dtypes.** A single bidirectional table maps Keras dtype names to tinygrad
`DType`s (including bfloat16 and both float8s, which are built as float32
buffers and cast on-device). `DType.__str__` is given the Keras spelling so
`str(tensor.dtype)` matches every other backend; `__repr__` stays
tinygrad's own.

**No silent fallbacks.** Anything not yet ported raises
`NotImplementedError` via module-level `__getattr__` (PEP 562) or an
explicit raise. A numpy fallback would silently detach gradients — and the
op-coverage tally against Keras' own test suite is only honest if missing
means loud.

**Monkeypatches are additive and few.** Exactly the ones stock-Keras
interop forces — the closed set from `docs/architecture.md`:
`Tensor.__bool__` (numpy-style scalar truthiness on one-element tensors;
multi-element still raises), `Tensor.__array__` (numpy interop for
tuple-returning ops and the test harness), `Tensor.__float__` /
`__int__` / `__index__` (installed only if tinygrad lacks them, for python
scalar contexts), and the `DType.__str__` above. Op implementations
themselves never round-trip through numpy.

## Version support

The dependency pin is `keras>=3.15,<3.17`; the versions the full referee
has been run against are listed in `_loader.py`
(`VERIFIED_KERAS_VERSIONS`: 3.15.0, 3.15.1, 3.16.0), and any other version
warns at import.

On Keras 3.15.x the patch anchors are the proof: a release either matches
— and everything works — or the import fails at the anchor check with a
clear message. Fixing that means updating the anchor table, never shipping
a guess. Keras 3.16 does not match them, by construction: a forced
`install()` there refuses the same way.

On Keras >= 3.16 nothing checks the contract at import, and the contract
is Keras-internal: it changed shape between 3.15 and 3.16 and can again.
The pin and the referee (`make referee`, per Keras tag) are what stand
behind a version there, so a new 3.16.x or 3.17 goes on the verified
list only after the whole referee — layers tree and ops suites — has run
on its tag: this repo's own tests and the smoke model passed on 3.16.0
while 121 of Keras' ops tests still failed. README "Status" has what the
referee says for 3.16.0 today.

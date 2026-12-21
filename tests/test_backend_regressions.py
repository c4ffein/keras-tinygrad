"""Receipts for backend bugs found 2026-08-30 — each test is the check that
would have caught its bug before it shipped (m0 README "three bugs" + the
code-review findings). Subprocess-based where process state matters."""

import json
import os
import pathlib
import subprocess
import sys
import textwrap

from _limits import child_limits

REPO = pathlib.Path(__file__).resolve().parent.parent


def _run(code, *args):
    env = dict(os.environ, KERAS_BACKEND="tinygrad", KERAS_TINYGRAD_NO_VERSION_WARNING="1")
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO,
        timeout=600,
        preexec_fn=child_limits,
    )
    assert out.returncode == 0, f"subprocess failed:\n{out.stdout}\n{out.stderr}"
    return out.stdout.strip().splitlines()[-1]


_FIT = """
import os, sys
import keras_tinygrad
import numpy as np
import keras

keras.utils.set_random_seed(0)
seed = int(sys.argv[1])
model = keras.Sequential([keras.layers.Input((16,)), keras.layers.Dense(8, activation="relu"),
                          keras.layers.Dropout(0.5, seed=seed), keras.layers.Dense(1)])
model.compile(optimizer="sgd", loss="mse")
rng = np.random.default_rng(123)
x, y = rng.normal(size=(64, 16)).astype("float32"), rng.normal(size=(64, 1)).astype("float32")
h = model.fit(x, y, epochs=3, batch_size=16, verbose=0)
import json; print(json.dumps([round(v, 8) for v in h.history["loss"]]))
"""


def test_dropout_training_is_reproducible_across_processes():
    """The device-RNG stream must derive from Keras' seed state, not the
    wall clock: same seeds, two fresh processes, identical loss history.
    (tinygrad's default Tensor._seed is time-based — this exact test fails
    on the unseeded version of the device path.)"""
    a = json.loads(_run(_FIT, "42"))
    b = json.loads(_run(_FIT, "42"))
    assert a == b, f"same seeds, different runs: {a} vs {b}"


def test_dropout_seed_changes_the_run():
    """Dropout(seed=N) must influence the masks — the device path once
    silently discarded explicit layer seeds (they arrive wrapped in a
    SeedGenerator, not as ints)."""
    a = json.loads(_run(_FIT, "42"))
    b = json.loads(_run(_FIT, "43"))
    assert a != b, f"different Dropout seeds produced identical runs: {a}"


def test_assign_of_realized_tensor_schedules_no_copy():
    """Variable assign order must be contiguous().detach().realize():
    detach-first defeats tinygrad's buffer-identity short-circuit and turns
    every assign into a weight-sized copy kernel + allocation."""
    out = _run("""
import keras_tinygrad, keras
import numpy as np
from keras_tinygrad.src.ops import core
from tinygrad.helpers import GlobalCounters
v = core.Variable(initializer=np.zeros((64, 64), dtype="float32"), trainable=True)
x = core.convert_to_tensor(np.ones((64, 64), dtype="float32")).realize()
k0 = GlobalCounters.kernel_count
v.assign(x)
print(GlobalCounters.kernel_count - k0)
""")
    assert out == "0", f"assign of a realized tensor scheduled {out} kernel(s)"


def test_python_scalars_convert_to_const_uops():
    """Scalars must fold as CONST uops (immediates in traced kernels): the
    buffer-backed alternative exported SGD's momentum as zeroed memory and
    the bundles silently trained plain SGD (m0 README bug #3).

    Asserted on the whole graph, not on the root op: tinygrad 0.14.0 builds
    a typed constant as one CONST, tinygrad master (probed at 840de9fea,
    2026-12-14) as CAST(CONST weakfloat) — `UOp.const` there keeps a bare
    CONST only at bool/weakint/weakfloat. Both are immediates; what must
    never appear is storage."""
    out = _run("""
import json
import keras_tinygrad, keras
from keras_tinygrad.src.ops import core
print(json.dumps({str(v): sorted({u.op.name for u in core.convert_to_tensor(v).uop.toposort()})
                  for v in (0.9, 3, True)}))
""")
    for value, ops in json.loads(out).items():
        assert "CONST" in ops and set(ops) <= {"CONST", "CAST"}, (
            f"python scalar {value} became {ops}, not a constant-only graph"
        )


def test_export_train_step_bakes_the_real_lr():
    """The whole export path, end to end, on the NULL device — asserting the
    values that NULL fakery once silently zeroed: the baked learning rate
    (read through NULL it comes back 0.0 — fourth occurrence of the bug
    class) and a validator-clean runner."""
    out = _run(
        """
import os, sys, json, struct
os.environ["DEV"] = "NULL:WGSL"; os.environ["NULL_ALLOW_COPYOUT"] = "1"
os.environ["KERAS_TINYGRAD_TRAINER_JIT"] = "0"
import keras_tinygrad, keras
from keras_tinygrad.webgpu import export_train_step
model = keras.Sequential([keras.layers.Input((8,)), keras.layers.Dense(4, activation="relu"),
                          keras.layers.Dropout(0.5), keras.layers.Dense(2)])
o = export_train_step(model, keras.optimizers.SGD(learning_rate=0.037, momentum=0.9),
                      keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction=None),
                      batch_size=4, input_shape=(8,), learning_rate=0.037)
w = o["weights"]; n = struct.unpack("<Q", w[:8])[0]; h = json.loads(w[8:8+n])
off = next(v for k, v in h.items() if "learning_rate" in k)["data_offsets"][0]
baked = struct.unpack("<f", w[8+n+off:8+n+off+4])[0]
print(json.dumps({"lr": round(baked, 6), "kernels": o["meta"]["kernels"],
                  "rng": any("rng/" in k for k in o["meta"]["stateEntries"])}))
"""
    )
    got = json.loads(out)
    assert got["lr"] == 0.037, f"baked lr {got['lr']} != 0.037 (NULL fake-read?)"
    assert got["kernels"] > 0 and got["rng"], got


def test_dropout_training_is_reproducible_in_one_process():
    """set_random_seed + build + fit, twice in ONE process, must agree: the
    device stream re-seeds from the Keras seed state whenever a train
    function is built (`random.reset_device_stream`). tinygrad's stream is
    process-global, and the once-per-process seeding this replaced carried
    the first run's stream into the second (found in the 2026-09-01 review).
    A CONTINUED fit on the first model must NOT replay the first run's
    masks: its generator advanced, so its stream moved on."""
    out = _run("""
import keras_tinygrad, keras, numpy as np, json
rng = np.random.default_rng(1)
x, y = rng.normal(size=(64, 16)).astype("float32"), rng.normal(size=(64, 1)).astype("float32")
def run():
    keras.utils.set_random_seed(0)
    layers = [keras.layers.Input((16,)), keras.layers.Dense(8), keras.layers.Dropout(0.5), keras.layers.Dense(1)]
    m = keras.Sequential(layers)
    m.compile(optimizer="sgd", loss="mse")
    return m.fit(x, y, epochs=2, batch_size=16, verbose=0).history["loss"], m
a, m = run()
b, _ = run()
c = m.fit(x, y, epochs=2, batch_size=16, verbose=0).history["loss"]
print(json.dumps({"same": a == b, "continued_differs": c != a}))
""")
    got = json.loads(out)
    assert got == {"same": True, "continued_differs": True}, got


def test_seedless_random_op_in_step_jits_and_stays_fresh():
    """A custom layer calling `keras.random.dropout` with NO seed draws
    through Keras' global generator. Inside the train step that draw now
    takes the device path, so the step JITs (one capture) and every replay
    draws a fresh mask: six identical batches at lr=0 give six distinct
    losses. (On the host path the capture-time draw would be baked;
    tinygrad's JitError made that loud and the step fell back to eager.)"""
    out = _run("""
import keras_tinygrad, keras, numpy as np, json
from keras_tinygrad.src import trainer as T
inst = []
orig = T._TrainStepJit.__init__
T._TrainStepJit.__init__ = lambda self, tr: (orig(self, tr), inst.append(self))[0]
class SeedlessDrop(keras.layers.Layer):
    def call(self, x, training=None):
        return keras.random.dropout(x, 0.5) if training else x
keras.utils.set_random_seed(0)
m = keras.Sequential([keras.layers.Input((16,)), keras.layers.Dense(8), SeedlessDrop(), keras.layers.Dense(1)])
m.compile(optimizer=keras.optimizers.SGD(learning_rate=0.0), loss="mse")
x = np.ones((4, 16), "float32"); y = np.ones((4, 1), "float32")
losses = [float(m.train_on_batch(x, y)) for _ in range(6)]
print(json.dumps({"jit": not inst[-1]._disabled, "captures": len(inst[-1]._jits), "distinct": len(set(losses))}))
""")
    got = json.loads(out)
    assert got == {"jit": True, "captures": 1, "distinct": 6}, got


def test_device_rng_accepts_numpy_integer_dims():
    """The host path's numpy accepted numpy-integer dims; tinygrad's `rand`
    rejects them (exact-class argfix check), so the device path coerces."""
    out = _run("""
import keras_tinygrad, keras, numpy as np
from keras_tinygrad.src import random as R
from keras_tinygrad.src.ops.core import device_rng_scope
from tinygrad import Tensor
with device_rng_scope():
    a = R.normal((np.int64(3),), seed=keras.random.SeedGenerator(1))
    b = R.uniform([np.int32(2), 2], seed=keras.random.SeedGenerator(2))
    c = R.dropout(Tensor.ones(2, 3), 0.5, noise_shape=(np.int64(2), 1), seed=keras.random.SeedGenerator(3))
print(tuple(a.shape), tuple(b.shape), tuple(c.shape))
""")
    assert out == "(3,) (2, 2) (2, 3)", out


_EXPORT_PRELUDE = """
import os, sys, json, struct
os.environ["DEV"] = "NULL:WGSL"; os.environ["NULL_ALLOW_COPYOUT"] = "1"
os.environ["KERAS_TINYGRAD_TRAINER_JIT"] = "0"
import keras_tinygrad, keras
from keras_tinygrad.webgpu import export_train_step
def floats(out, needle):
    w = out["weights"]; n = struct.unpack("<Q", w[:8])[0]; h = json.loads(w[8:8+n])
    return {k[len("state."):]: list(struct.unpack(f"<{(b-a)//4}f", w[8+n+a:8+n+b]))
            for k, e in h.items() for a, b in [e["data_offsets"]] if needle in k and e["dtype"] == "F32"}
sgd = lambda: keras.optimizers.SGD(learning_rate=0.01, momentum=0.9)
"""


def test_export_initial_values_follow_the_keras_initializers():
    """BatchNormalization's gamma and moving_variance are ONES. The "Glorot
    for kernels, zeros elsewhere" exporter shipped them as zeros — a dead
    network, silently. Values now come from each weight's declared
    initializer (`webgpu._initializer_map` + `_host_initial_values`)."""
    out = _run(
        _EXPORT_PRELUDE
        + """
L = keras.layers
m = keras.Sequential([L.Input((8,)), L.Dense(4), L.BatchNormalization(), L.Dense(2)])
o = export_train_step(m, sgd(), keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction=None),
                      batch_size=4, input_shape=(8,), learning_rate=0.01)
v = floats(o, "batch_normalization/")
print(json.dumps({k.rsplit("/", 1)[-1]: sorted(set(x)) for k, x in v.items()}))
"""
    )
    got = json.loads(out)
    assert got == {"gamma": [1.0], "beta": [0.0], "moving_mean": [0.0], "moving_variance": [1.0]}, got


def test_export_refuses_what_it_cannot_initialize_or_reduce():
    """Loud over wrong: an initializer without a host port raises
    NotImplementedError (never zeros); Keras' default loss reduction raises
    ValueError before tracing (its divisor is a host tuple that exported as
    an unwritten buffer); and a regression loss gets float labels shaped
    like the output, not the classifier's int32 ids."""
    out = _run(
        _EXPORT_PRELUDE
        + """
errors = []
L = keras.layers
kw = dict(batch_size=4, input_shape=(8,), learning_rate=0.01)
m = keras.Sequential([L.Input((8,)), L.Dense(3, kernel_initializer="he_normal"), L.Dense(1)])
try:
    export_train_step(m, sgd(), keras.losses.MeanSquaredError(reduction=None), **kw)
except NotImplementedError as e:
    errors.append("HeNormal" in str(e))
m = keras.Sequential([L.Input((8,)), L.Dense(1)])
try:
    export_train_step(m, sgd(), keras.losses.MeanSquaredError(), **kw)
except ValueError as e:
    errors.append("reduction=None" in str(e))
o = export_train_step(m, sgd(), keras.losses.MeanSquaredError(reduction=None), **kw)
meta = o["meta"]
labels = [meta["labelShape"], meta["labelDtype"]]
print(json.dumps({"errors": errors, "labels": labels, "kernels": meta["kernels"] > 0}))
"""
    )
    got = json.loads(out)
    assert got == {"errors": [True, True], "labels": [[1], "float32"], "kernels": True}, got


def test_float_mod_and_floor_divide_still_export_to_webgpu():
    """The exact-quotient `floor_divide` / `mod` of 2026-12-20 computed in
    float64 on every device, and WGSL has none: a model with a float `mod`
    in its forward stopped exporting (`KeyError: dtypes.double`). They take
    float64 only where the device's renderer has it now."""
    out = _run(
        _EXPORT_PRELUDE
        + """
L = keras.layers
res = {}
for name, f in (("mod", lambda t: keras.ops.mod(t, 0.7)), ("floor_divide", lambda t: keras.ops.floor_divide(t, 0.7))):
    m = keras.Sequential([L.Input((8,)), L.Dense(4), L.Lambda(f), L.Dense(2)])
    o = export_train_step(m, sgd(), keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction=None),
                          batch_size=4, input_shape=(8,), learning_rate=0.01)
    res[name] = ["f64" in o["js"], len(o["js"]) > 0]
print(json.dumps(res))
"""
    )
    assert json.loads(out) == {"mod": [False, True], "floor_divide": [False, True]}, out


def test_linalg_gradients_are_not_silently_zero():
    """tinygrad 0.13 returns ZERO gradients through a realized tensor, and a
    host read (`.item()`) realizes every `.contiguous()` node upstream of it.
    linalg's loops called `.realize()` per step and its validity checks read
    the returned factors: inv / det / solve / cholesky / eigh / svd / lstsq
    all differentiated to exact zeros (found 2026-09-21). Each op's gradient
    is checked against finite differences of the numpy reference."""
    out = _run("""
import json, warnings
import keras_tinygrad, keras
import numpy as np
from tinygrad import Tensor
from tinygrad.helpers import GlobalCounters
from keras_tinygrad.src.ops import core, linalg
warnings.simplefilter("ignore")
rng = np.random.default_rng(0)
B = rng.normal(size=(3, 3)); A0 = (B @ B.T + 3 * np.eye(3)).astype("float32")
R0 = rng.normal(size=(4, 3)).astype("float32"); b0 = rng.normal(size=(3, 2)).astype("float32")
W = rng.normal(size=(8, 8))
def w(a): return W[: a.shape[0], : a.shape[1]] if a.ndim == 2 else W[0, : a.shape[0]]
def sym(X): return (X + X.T) / 2
def fd(f, X, h=1e-3):
    X = X.astype("float64"); g = np.zeros_like(X)
    for i in np.ndindex(*X.shape):
        P = X.copy(); P[i] += h; M = X.copy(); M[i] -= h
        g[i] = (f(P) - f(M)) / (2 * h)
    return g
b64 = b0.astype("float64")
cases = {
    "inv": (A0, linalg.inv, np.linalg.inv),
    "det": (A0, lambda A: linalg.det(A).reshape(1), lambda X: np.array([np.linalg.det(X)])),
    "solve": (A0, lambda A: linalg.solve(A, Tensor(b0)), lambda X: np.linalg.solve(X, b64)),
    "cholesky": (A0, lambda A: linalg.cholesky((A + A.transpose()) / 2), lambda X: np.linalg.cholesky(sym(X))),
    "eigh": (A0, lambda A: linalg.eigh(A)[0], lambda X: np.linalg.eigh(sym(X))[0]),
    "svd": (R0, lambda A: linalg.svd(A)[1], lambda X: np.linalg.svd(X)[1]),
    "qr": (R0, lambda A: linalg.qr(A)[1].abs(), lambda X: np.abs(np.linalg.qr(X)[1])),
    "lstsq": (R0, lambda A: linalg.lstsq(A, Tensor(np.ones((4, 2), "float32"))),
              lambda X: np.linalg.lstsq(X, np.ones((4, 2)), rcond=None)[0]),
    "solve_triangular": (A0, lambda A: linalg.solve_triangular(A, Tensor(b0), lower=True),
                         lambda X: np.linalg.solve(np.tril(X), b64)),
}
results = {}
for name, (X0, f, ref) in cases.items():
    A = Tensor(X0); o = f(A)
    (g,) = (o * Tensor(w(o).astype("float32"))).sum().gradient(A)
    e = fd(lambda X: float((ref(X) * w(ref(X))).sum()), X0)
    results[name] = bool(np.abs(e).max() > 1e-2 and np.allclose(g.numpy(), e, rtol=2e-2, atol=2e-3))
# lu_factor has no one-line numpy reference: nonzero is the receipt.
A = Tensor(A0); (g,) = linalg.lu_factor(A)[0].sum().gradient(A)
results["lu_factor"] = bool(g.numpy().any())
# Inside the trainer's tape: no host read at all (nothing is scheduled while
# the ops build their graphs), and `eig`, whose symmetry gate needs one, is loud.
with core.custom_gradient_tape():
    k0 = GlobalCounters.kernel_count
    linalg.cholesky(Tensor(A0)); linalg.eigh(Tensor(A0)); linalg.svd(Tensor(R0))
    results["no_host_read_under_tape"] = GlobalCounters.kernel_count == k0
    try:
        linalg.eig(Tensor(A0)); results["eig_loud_under_tape"] = False
    except NotImplementedError:
        results["eig_loud_under_tape"] = True
    # A Jacobi iteration too long to hold lazily (keras' own test_svd size:
    # uncapped, that graph stalled an 8-core box) has no gradient: loud here,
    # and refused BEFORE anything is built or scheduled.
    k0 = GlobalCounters.kernel_count
    try:
        linalg.svd(Tensor(np.ones((4, 30, 20), "float32"))); results["big_svd_loud_under_tape"] = False
    except NotImplementedError:
        results["big_svd_loud_under_tape"] = GlobalCounters.kernel_count == k0
# ... and the eager checks still fire.
try:
    linalg.cholesky(Tensor(-A0)); results["cholesky_still_raises"] = False
except ValueError:
    results["cholesky_still_raises"] = True
print(json.dumps(results))
""")
    got = json.loads(out)
    assert got and all(got.values()), got


def test_elastic_transform_runs():
    """The 2026-09-21 series dropped image.py's `draw_seed` import while
    reordering the block: NameError on the first call, invisible to lint
    (backend sources are excluded; `make lint-check` now runs F821 on them)
    and to every other local test."""
    out = _run("""
import keras_tinygrad, keras
import numpy as np
y = keras.ops.image.elastic_transform(np.ones((1, 8, 8, 3), "float32"), seed=0)
print(tuple(y.shape))
""")
    assert out == "(1, 8, 8, 3)", out


_JIT_STATE = """
import json
import keras_tinygrad, keras
import numpy as np
keras.utils.set_random_seed(0)
rng = np.random.default_rng(0)
x = rng.normal(size=(96, 8)).astype("float32"); y = (x @ rng.normal(size=(8, 1))).astype("float32")
m = keras.Sequential([keras.layers.Input((8,)), keras.layers.Dense(4, activation="relu"), keras.layers.Dense(1)])
m.compile(optimizer=keras.optimizers.Adam(0.01), loss="mse", metrics=["mae"])
# 2 epochs x 6 batches: probe, first jit call, capture, replays - and a metric reset between the epochs
h = m.fit(x, y, epochs=2, batch_size=16, verbose=0, shuffle=False)
out, seen = {"history": [round(float(v), 5) for v in h.history["loss"]]}, set()
for v in list(m.variables) + list(m.optimizer.variables) + [v for met in m.metrics for v in met.variables]:
    if id(v) not in seen:
        seen.add(id(v)); out[v.path] = np.asarray(v.numpy(), "float64").ravel()[:4].round(5).tolist()
print(json.dumps(out))
"""


def test_jitted_train_step_keeps_every_variable_in_step_with_eager():
    """Every piece of state the step updates must survive JIT replay — also
    state whose update does not depend on the batch. On tinygrad 0.14 a
    Variable assigned from a python scalar stayed a CONST (no buffer to
    pin): after `Mean.reset_state()` the loss tracker's `count` froze and
    `fit` reported a loss of 0.0, and Adam's `iteration` froze at the
    capture, silently changing the trajectory. `make smoke` stayed green
    through it (its only assert is last loss < first). Found 2026-09-21."""
    env_off = dict(os.environ, KERAS_TINYGRAD_TRAINER_JIT="0")
    jit = json.loads(_run(_JIT_STATE))
    old = dict(os.environ)
    try:
        os.environ.update(env_off)
        eager = json.loads(_run(_JIT_STATE))
    finally:
        os.environ.clear()
        os.environ.update(old)
    assert jit.keys() == eager.keys()
    bad = {
        k: (jit[k], eager[k])
        for k in jit
        if not all(abs(a - b) <= 1e-4 * max(1.0, abs(b)) for a, b in zip(jit[k], eager[k]))
    }
    assert not bad, f"jit vs eager state diverged: {bad}"
    assert jit["adam/iteration"] == [12.0] and jit["loss/count"] == [96.0], (jit["adam/iteration"], jit["loss/count"])


def test_nan_predicates_and_comparisons_follow_numpy():
    """tinygrad's float algebra is rewritten as if exact, and three ops
    answered wrong on a NaN (found 2026-12-14 through keras 3.16's own
    `test_custom_gradient_*`, which asks `isnan` of a scalar gradient):

    - `isnan` / `isfinite` of a NaN CONSTANT: tinygrad 0.14.0 folds a
      constant compared with itself as an integer comparison, so `x != x`
      was False. A numpy array input is a buffer and was always right,
      which is why keras' own isnan tests never saw it.
    - `less_equal` / `greater_equal`: tinygrad spells `a <= b` as
      `not (a > b)`, True whenever either side is NaN.
    """
    out = _run("""
import json
import keras_tinygrad, keras, numpy as np
from keras import ops
nan = float("nan")
c = ops.convert_to_tensor(nan)
a = np.array([nan, 1.0, nan, 1.0, 2.0, 1.0], "float32")
b = np.array([1.0, nan, nan, 1.0, 1.0, 2.0], "float32")
n = lambda t: ops.convert_to_numpy(t).tolist()
res = {
    "const_uop": c.uop.op.name,
    "isnan_const": n(ops.isnan(c)), "isfinite_const": n(ops.isfinite(c)),
    "isnan_const_expr": n(ops.isnan(ops.multiply(c, 2.0))),
    "nan_to_num_const": n(ops.nan_to_num(c)),
}
for d in ("float16", "float32", "float64", "bfloat16"):
    v = ops.array([nan, 1.0, float("inf")], dtype=d)
    res["isnan_" + d] = n(ops.isnan(v))
    res["isfinite_" + d] = n(ops.isfinite(v))
for name in ("less_equal", "greater_equal", "less", "greater"):
    f, ref = getattr(ops, name), getattr(np, name)
    res[name] = [n(f(a, b)) == ref(a, b).tolist(), n(f(a, 1.0)) == ref(a, 1.0).tolist(),
                 n(f(1.0, b)) == ref(1.0, b).tolist()]
res["int_le"] = n(ops.less_equal(np.array([1, 2, 3]), 2))
print(json.dumps(res))
""")
    res = json.loads(out)
    assert res.pop("const_uop") == "CONST"  # the case under test: no buffer behind the NaN
    assert res.pop("isnan_const") is True and res.pop("isfinite_const") is False
    assert res.pop("isnan_const_expr") is True
    assert res.pop("nan_to_num_const") == 0.0
    for d in ("float16", "float32", "float64", "bfloat16"):
        assert res.pop("isnan_" + d) == [True, False, False], d
        assert res.pop("isfinite_" + d) == [False, True, False], d
    assert res.pop("int_le") == [True, True, False]
    assert all(all(v) for v in res.values()), res


def test_ops_found_wrong_by_the_keras_316_suites():
    """Wrong answers that keras 3.16's ops suites found (2026-12-20) and
    that 3.15's never asked about. All of them were wrong on both lines, so
    all of them are checked on whichever keras this runs on, against numpy:

    - NaN swallowed by a comparison tinygrad spells as a negation (`<=` is
      `not >`): `sparse_plus` / `sparse_sigmoid` / `gammainc` returned a
      finite number for a NaN input, `histogram` counted it; `sign(nan)`
      was 1; `top_k` ranked NaN nowhere (numpy: highest).
    - float `floor_divide` / `mod` floored the ROUNDED quotient: 4.2 // 1.4
      was 3 in float32 (the exact quotient of the two float32 values is
      just below 3).
    - `power` in float16 went through a float16 exp2/log2: 3.0 ** 6 == 728.
    - `logaddexp` / `divide_no_nan` had a NaN gradient where the value had
      been patched up with a `where`.
    - `where(cond, 1, 2)` came back typed `weakint`, `ldexp(0.0, 1024)` was
      NaN, `diagonal` raised on an offset past the matrix, `pad` refused
      numpy's one-pair `pad_width`, `x / x` was 1 at x == 0.
    """
    out = _run("""
import json
import keras_tinygrad, keras, numpy as np
from keras import ops
from tinygrad import Tensor
from keras_tinygrad.src.ops import math as kmath, numpy as knp
nan, inf = float("nan"), float("inf")
n = lambda t: ops.convert_to_numpy(t)
same = lambda got, want: bool(np.array_equal(n(got), np.asarray(want), equal_nan=True))
x = np.array([nan, -2.0, -1.0, 0.0, 1.0, 3.0], "float32")
res = {
    "sparse_plus_nan": bool(np.isnan(n(ops.sparse_plus(x))[0])),
    "sparse_plus_rest": n(ops.sparse_plus(x))[1:].tolist(),
    "sparse_sigmoid_nan": bool(np.isnan(n(ops.sparse_sigmoid(x))[0])),
    "sparse_sigmoid_rest": n(ops.sparse_sigmoid(x))[1:].tolist(),
    "sign": same(ops.sign(x), np.sign(x)),
    "histogram": n(ops.histogram(np.array([1.0, 10.0, 11.0, 100.0, nan]), bins=5, range=(0, 10))[0]).tolist(),
    "gammainc_nan": [bool(np.isnan(v)) for v in n(kmath.gammainc(
        np.array([nan, 2.0, 2.0], "float32"), np.array([1.0, nan, 1.0], "float32")))],
}
t = np.array([1.0, nan, 3.0, inf, 2.0, 3.0], "float32")
vals, idx = ops.top_k(t, k=5)
res["top_k"] = [same(vals, [nan, inf, 3.0, 3.0, 2.0]), n(idx).tolist()]
a = np.array([4.2, 0.7, -1.0, 5.0, -5.0], "float32"); b = np.array([1.4, 0.1, 0.1, -3.0, 3.0], "float32")
res["floor_divide"] = same(ops.floor_divide(a, b), np.floor_divide(a, b))
res["mod"] = bool(np.allclose(n(ops.mod(a, b)), np.mod(a, b), atol=1e-6))
res["floor_divide_int"] = same(ops.floor_divide(np.array([7, -7]), np.array([2, 2])), [3, -4])
p = np.array([[1, 2, 3], [3, 2, 1]]); q = np.array([[4, 5, 6], [3, 2, 1]])
p16 = p.astype("float16"); want = np.power(p16, q.astype("float16"))
res["power_f16"] = [same(ops.power(p16, q.astype(d)), want) for d in ("float16", "int32", "uint16", "uint32")]
w = ops.where(np.array([True, False]), 1, 2)
res["where"] = [str(keras.backend.standardize_dtype(w.dtype)), n(w).tolist()]
z = np.array([0.0, -0.0, 0.0, 1.0], "float32"); e = np.array([128, 128, -3, 4], "int32")
res["ldexp"] = [same(ops.ldexp(z, e), np.ldexp(z, e)), np.signbit(n(ops.ldexp(z, e))).tolist()]
m = np.arange(12, dtype="float32").reshape(3, 4)
res["diagonal"] = [list(n(ops.diagonal(m, k)).shape) for k in (5, -5, 4, 1)]
res["trace"] = [float(n(ops.trace(m, k))) for k in (5, -5)]
res["pad"] = [list(n(ops.pad(m, pw)).shape) for pw in (1, (1, 2), ((1, 2),), ((1, 2), (3, 4)))]
v = knp.convert_to_tensor(np.array([0.0, 2.0, inf, nan], "float32"))
res["x_over_x"] = same(knp.divide(v, v), [nan, 1.0, nan, nan])

def grads(f, *arrays):
    ts = [Tensor(np.asarray(a, "float32")) for a in arrays]
    gs = f(*ts).sum().gradient(*ts)
    return [g.numpy().tolist() for g in gs]

la = np.array([inf, 5.0, -inf, inf, nan], "float32"); lb = np.array([5.0, -inf, -inf, inf, 1.0], "float32")
res["logaddexp_value"] = same(ops.logaddexp(la, lb), [inf, 5.0, -inf, inf, nan])
res["logaddexp_grad"] = grads(knp.logaddexp, [-4.0, 0.0, inf, 5.0], [-4.0, 0.0, 5.0, -inf])
res["logaddexp2_grad"] = grads(knp.logaddexp2, [-4.0, 0.0, inf, 5.0], [-4.0, 0.0, 5.0, -inf])
res["divide_no_nan"] = n(ops.divide_no_nan(np.array([1.0, 2.0], "float32"), np.array([0.0, 2.0], "float32"))).tolist()
res["divide_no_nan_grad"] = grads(knp.divide_no_nan, [1.0, 2.0], [0.0, 2.0])
print(json.dumps(res))
""")
    res = json.loads(out)
    assert res.pop("sparse_plus_nan") and res.pop("sparse_sigmoid_nan")
    assert res.pop("sparse_plus_rest") == [0.0, 0.0, 0.25, 1.0, 3.0]
    assert res.pop("sparse_sigmoid_rest") == [0.0, 0.0, 0.5, 1.0, 1.0]
    assert res.pop("sign") is True
    assert res.pop("histogram") == [1, 0, 0, 0, 1]  # 10.0 closes the last bin; 11, 100 and NaN are outside
    assert res.pop("gammainc_nan") == [True, True, False]
    assert res.pop("top_k") == [True, [1, 3, 2, 5, 4]]  # NaN first, then inf; the two 3.0 in index order
    assert res.pop("floor_divide") is True and res.pop("mod") is True and res.pop("floor_divide_int") is True
    assert res.pop("power_f16") == [True] * 4
    assert res.pop("where") == ["int32", [1, 2]]
    assert res.pop("ldexp") == [True, [False, True, False, False]]
    assert res.pop("diagonal") == [[0], [0], [0], [3]]
    assert res.pop("trace") == [0.0, 0.0]
    assert res.pop("pad") == [[5, 6], [6, 7], [6, 7], [6, 11]]
    assert res.pop("x_over_x") is True
    assert res.pop("logaddexp_value") is True
    for name in ("logaddexp_grad", "logaddexp2_grad"):
        ga, gb = res.pop(name)
        assert ga == [0.5, 0.5, 1.0, 1.0] and gb == [0.5, 0.5, 0.0, 0.0], (name, ga, gb)
    assert res.pop("divide_no_nan") == [0.0, 1.0]
    assert res.pop("divide_no_nan_grad") == [[0.0, 0.5], [0.0, -0.5]]
    assert not res, f"unchecked: {sorted(res)}"

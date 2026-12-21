"""Tests for how the backend gets into keras.

Two ways in, picked by the installed keras (`keras_tinygrad/__init__.py`):
keras >= 3.16 loads `keras_tinygrad.src` by name and no hook exists;
keras 3.15.x gets the import hook (`keras_tinygrad._loader`). Every test
here asserts the guarantee of whichever way is live, so the file is green
on both lines and nothing is skipped on either.

The hook's guarantees are all-or-nothing: either keras imports fully
patched, or the import fails loudly. A Keras process is locked to one
backend at import time and the hook itself is process-global state, so
every scenario that imports keras runs in a fresh subprocess; only the
pure-function tests (`_apply_patches`, anchor drift against the installed
keras sources) run in-process.

Requires: this package and stock keras installed in the running
interpreter's environment (the same requirement as using the package).
"""

import importlib.util
import os
import subprocess
import sys
import textwrap

from keras_tinygrad import _keras_loads_backends_by_name
from keras_tinygrad._loader import _PATCHES, _apply_patches

import pytest
from _limits import child_limits

TIMEOUT = 300  # keras imports compile a lot on first touch

# True on keras >= 3.16 (filesystem probe, no keras import).
NATIVE = _keras_loads_backends_by_name()


def run_py(code: str, backend: str | None, allow_unofficial: str | None = None) -> subprocess.CompletedProcess:
    """Run a snippet in a fresh interpreter with KERAS_BACKEND (and keras
    3.16's KERAS_ALLOW_UNOFFICIAL_BACKEND) controlled."""
    env = dict(os.environ)
    env.pop("KERAS_BACKEND", None)
    env.pop("KERAS_ALLOW_UNOFFICIAL_BACKEND", None)
    if backend is not None:
        env["KERAS_BACKEND"] = backend
    if allow_unofficial is not None:
        env["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = allow_unofficial
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=env,
        timeout=TIMEOUT,
        preexec_fn=child_limits,
    )


def check(proc: subprocess.CompletedProcess) -> str:
    assert proc.returncode == 0, f"child failed:\n{proc.stderr}"
    return proc.stdout


# ---------------------------------------------------------------------------
# Subprocess scenarios
# ---------------------------------------------------------------------------


def test_hook_defaults_backend_to_tinygrad():
    out = check(
        run_py(
            """
        import keras_tinygrad
        import keras
        print(keras.backend.backend())
        """,
            backend=None,
        )
    )
    assert out.strip() == "tinygrad"


def test_explicit_other_backend_is_respected():
    # The hook must not hijack an explicit KERAS_BACKEND — and the patched
    # modules must still import and compute under the other backend.
    out = check(
        run_py(
            """
        import keras_tinygrad
        import keras
        print(keras.backend.backend())
        print(int(keras.ops.convert_to_numpy(keras.ops.add(2, 3))))
        """,
            backend="numpy",
        )
    )
    assert out.splitlines() == ["numpy", "5"]


def test_keras_imported_first():
    if NATIVE:
        # No hook, so no order to get wrong: keras finds the package by
        # name, provided the user allowed unofficial backends. Without that
        # variable keras refuses the name itself, loudly.
        out = check(run_py("import keras; print(keras.backend.backend())", backend="tinygrad", allow_unofficial="1"))
        assert out.strip() == "tinygrad"
        proc = run_py("import keras", backend="tinygrad")
        assert proc.returncode != 0
        assert "tinygrad" in proc.stderr
        return
    proc = run_py(
        """
        import keras
        try:
            import keras_tinygrad
        except RuntimeError as exc:
            print("RuntimeError:", exc)
        else:
            raise SystemExit("no RuntimeError — half-patched install possible")
        """,
        backend="numpy",
    )
    out = check(proc)
    assert "RuntimeError:" in out
    assert "BEFORE keras" in out


def test_an_explicit_refusal_of_unofficial_backends_is_respected():
    # `import keras_tinygrad` defaults KERAS_ALLOW_UNOFFICIAL_BACKEND on a
    # keras that asks for it, and never overrides a value the user set.
    out = check(
        run_py(
            """
        import os
        import keras_tinygrad
        print(os.environ.get("KERAS_ALLOW_UNOFFICIAL_BACKEND"))
        """,
            backend=None,
            allow_unofficial="0",
        )
    )
    assert out.strip() == "0"
    out = check(
        run_py(
            """
        import os
        import keras_tinygrad
        print(os.environ.get("KERAS_ALLOW_UNOFFICIAL_BACKEND"))
        """,
            backend=None,
        )
    )
    assert out.strip() == ("1" if NATIVE else "None")
    # ... and leaves it alone when another backend was chosen.
    out = check(
        run_py(
            """
        import os
        import keras_tinygrad
        print(os.environ.get("KERAS_ALLOW_UNOFFICIAL_BACKEND"))
        """,
            backend="numpy",
        )
    )
    assert out.strip() == "None"


def test_double_import_is_idempotent():
    out = check(
        run_py(
            """
        import sys
        import keras_tinygrad
        import keras_tinygrad  # no-op
        from keras_tinygrad._loader import TinygradBackendFinder, install
        install()  # explicit second call is also a no-op
        finders = [f for f in sys.meta_path
                   if isinstance(f, TinygradBackendFinder)]
        print(len(finders))
        """,
            backend=None,
        )
    )
    assert out.strip() == "1"


def test_backend_is_the_plain_keras_tinygrad_src_package():
    # No alias: keras reads `keras_tinygrad.src` itself, and
    # `keras.src.backend.tinygrad` never exists.
    if NATIVE:
        # keras >= 3.16: `backend.ops.<module>`, `backend.random` and
        # `backend.rnn` are the package's own modules (`rnn` the MODULE,
        # not the function 3.15.x reads), and the flat 3.15 names are not
        # exported -- a flat `numpy` would shadow keras' own
        # `keras.src.backend.numpy` backend package.
        out = check(
            run_py(
                """
            import sys
            import keras
            from keras.src import backend
            import keras_tinygrad.src as b
            mods = ["core", "image", "linalg", "math", "nn", "numpy"]
            ours = [sys.modules[f"keras_tinygrad.src.ops.{m}"] for m in mods]
            print(backend.ops is b.ops, [getattr(backend.ops, m) for m in mods] == ours)
            print(backend.random is sys.modules["keras_tinygrad.src.random"])
            print(backend.rnn is sys.modules["keras_tinygrad.src.rnn"])
            print(backend.Variable is b.Variable, keras.Model.__mro__[1] is b.trainer.Trainer)
            print("keras.src.backend.tinygrad" in sys.modules)
            print(any(type(f).__name__ == "TinygradBackendFinder" for f in sys.meta_path))
            flat = [vars(backend).get(m) for m in mods]
            print(any(f is o for f in flat for o in ours), "convert_to_tensor" in vars(backend))
            """,
                backend="tinygrad",
                allow_unofficial="1",
            )
        )
        assert out.splitlines() == ["True True", "True", "True", "True True", "False", "False", "False False"]
        return
    # keras 3.15.x, through the hook: the flat spelling (`backend.numpy`)
    # and the >= 3.16 one (`backend.ops.numpy`) are the same modules.
    out = check(
        run_py(
            """
        import sys
        import keras_tinygrad
        import keras
        from keras.src import backend
        import keras_tinygrad.src as b
        mods = ["core", "image", "linalg", "math", "nn", "numpy"]
        print(all(getattr(backend, m) is getattr(b.ops, m) is sys.modules[f"keras_tinygrad.src.ops.{m}"] for m in mods))
        print(backend.Variable.__mro__[1] is b.Variable, keras.Model.__mro__[1] is b.trainer.Trainer)
        print("keras.src.backend.tinygrad" in sys.modules)
        """,
            backend=None,
        )
    )
    assert out.splitlines() == ["True", "True True", "False"]


# ---------------------------------------------------------------------------
# In-process: the anchor rule itself
# ---------------------------------------------------------------------------

MODULE = "keras.src.backend"
ANCHOR = _PATCHES[MODULE][0][0]


def test_apply_patches_zero_matches_fails_loudly():
    with pytest.raises(ImportError, match="matched 0 times"):
        _apply_patches(MODULE, "def backend():\n    return 'x'\n")


def test_apply_patches_two_matches_fails_loudly():
    with pytest.raises(ImportError, match="matched 2 times"):
        _apply_patches(MODULE, ANCHOR + "\n\n" + ANCHOR)


def test_apply_patches_exact_match_rewrites():
    patched = _apply_patches(MODULE, "prefix\n" + ANCHOR + "\nsuffix")
    assert 'backend() == "tinygrad"' in patched
    # The unknown-backend raise survives the patch, once, after our branch.
    assert patched.count(ANCHOR) == 1
    assert patched.index('backend() == "tinygrad"') < patched.index(ANCHOR)


def test_anchors_match_installed_keras_exactly_once():
    # File-level check against the installed keras (no keras import: reading
    # source only). This is the same guarantee sync_vendor.py --self-check
    # gives, kept here so plain `pytest` catches an unsupported keras.
    #
    # On keras >= 3.16 the hook is not installed, and must stay unusable:
    # the backend-loader anchor (the `else: raise` of the old elif chain)
    # is gone, so a forced install refuses loudly instead of half-patching.
    spec = importlib.util.find_spec("keras")
    assert spec and spec.submodule_search_locations
    root = spec.submodule_search_locations[0]
    for module, patches in _PATCHES.items():
        rel = module.split(".", 1)[1].replace(".", os.sep)
        for candidate in (rel + ".py", os.path.join(rel, "__init__.py")):
            path = os.path.join(root, candidate)
            if os.path.exists(path):
                break
        else:
            pytest.fail(f"no source file found for {module}")
        with open(path, encoding="utf-8") as fh:
            source = fh.read()
        if NATIVE:
            if module == MODULE:
                with pytest.raises(ImportError, match="matched 0 times"):
                    _apply_patches(module, source)
            continue
        for anchor, _ in patches:
            count = source.count(anchor)
            assert count == 1, f"{module}: anchor matched {count} times (expected 1) in {path}"

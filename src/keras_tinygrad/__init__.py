"""tinygrad backend for Keras 3.

Usage:

    import keras_tinygrad  # before keras
    import keras           # KERAS_BACKEND=tinygrad now works

Importing this package defaults KERAS_BACKEND to "tinygrad" if the variable
is unset (an explicit KERAS_BACKEND always wins).

Two ways in, picked by what the installed keras is; both lines are inside
the pip pin and referee-verified (a version outside the verified list
warns at import).

- keras >= 3.16 loads backends by name: `KERAS_BACKEND=tinygrad` resolves
  to the package `keras_tinygrad` (`keras_<name>.src`), which is this one,
  provided `KERAS_ALLOW_UNOFFICIAL_BACKEND=1` is set -- tinygrad is not on
  keras' own list. Importing this package first sets that variable too, so
  the two lines above are all it takes; with both variables set by hand,
  `import keras` alone works and nothing here is imported up front. No
  import hook is installed.
- keras 3.15.x has no such mechanism: an import hook patches six keras
  modules as they load (`_loader.py`), so this package must be imported
  before keras.

The probe below is filesystem-only -- importing keras here would defeat
the hook's install-before-keras requirement on keras 3.15.x.
"""

import importlib.util
import os

from keras_tinygrad._loader import _warn_if_unverified_keras, install

__version__ = "0.2.0"


def reset_device_rng():
    """Re-seed the on-device RNG stream at the next train-step draw.

    The trainer does this itself whenever it builds a train function, so
    `keras.utils.set_random_seed(s)` + build + `fit` is reproducible. Call
    this after `set_random_seed` only when no train function is rebuilt
    (e.g. a `train_on_batch` loop on an already-compiled model). Details:
    docs/device-rng.md.
    """
    from keras_tinygrad.src import random as backend_random

    backend_random.reset_device_stream()


def _keras_loads_backends_by_name():
    """Whether the installed keras resolves `keras_<name>` packages itself.

    keras 3.16 does (`backend_is_pluggable` in `keras/src/backend/config.py`).
    The second marker is the plugin-backends fork this package was first
    piloted on (`docs/history/upstream/`), which resolves the
    `keras.backends` entry point from a `backend/plugins.py`.
    """
    spec = importlib.util.find_spec("keras")
    if spec is None or not spec.submodule_search_locations:
        return False
    for root in spec.submodule_search_locations:
        backend_dir = os.path.join(root, "src", "backend")
        if os.path.isfile(os.path.join(backend_dir, "plugins.py")):
            return True
        try:
            with open(os.path.join(backend_dir, "config.py"), encoding="utf-8") as f:
                if "def backend_is_pluggable(" in f.read():
                    return True
        except OSError:
            pass
    return False


os.environ.setdefault("KERAS_BACKEND", "tinygrad")
# KERAS_TINYGRAD_NO_HOOK=1 skips the hook whatever the probe says (kept for
# keras builds the probe does not recognize).
if _keras_loads_backends_by_name():
    # Only when tinygrad is the backend in effect: with another one chosen
    # this package changes nothing about how keras loads. An explicit value
    # wins, an explicit refusal ("0") included.
    if os.environ["KERAS_BACKEND"] == "tinygrad":
        os.environ.setdefault("KERAS_ALLOW_UNOFFICIAL_BACKEND", "1")
    _warn_if_unverified_keras(hook=False)
elif os.environ.get("KERAS_TINYGRAD_NO_HOOK") != "1":
    install()

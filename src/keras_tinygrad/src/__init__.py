"""The tinygrad backend for Keras, in the pluggable-backend package shape.

`keras_tinygrad.src` is what keras >= 3.16 imports by name for
`KERAS_BACKEND=tinygrad` (`keras_<name>.src`), and what the import hook's
six patches import on keras 3.15.x. Same layout as keras' in-tree
backends and keras-team/keras-openvino: `ops/` (core, image, linalg,
math, nn, numpy), `random`, `rnn`, plus the optional `layer`, `trainer`,
`export` modules.

The two keras lines read this module differently, and one name cannot
serve both:

- keras >= 3.16 reads `backend.ops.numpy.x`, `backend.ops.convert_to_tensor`,
  `backend.random.x` and `backend.rnn.rnn(...)` -- `rnn` is the MODULE. It
  copies every name in `__all__` into `keras.src.backend`, where a flat
  `numpy` would shadow keras' own `keras.src.backend.numpy` package, so
  `__all__` is exactly the in-tree backends' list.
- keras 3.15.x reads `backend.numpy.x`, `backend.convert_to_tensor` and
  `backend.rnn(...)` -- `rnn` is the FUNCTION -- through a star import, so
  that line gets the flat names and no `__all__`.
"""

from keras.src.backend import config as _config
from keras.src.backend.common.name_scope import name_scope
from keras_tinygrad.src import ops
from keras_tinygrad.src import random
from keras_tinygrad.src import rnn
from keras_tinygrad.src.ops.core import IS_THREAD_SAFE
from keras_tinygrad.src.ops.core import SUPPORTS_COMPLEX_DTYPES
from keras_tinygrad.src.ops.core import SUPPORTS_RAGGED_TENSORS
from keras_tinygrad.src.ops.core import SUPPORTS_SPARSE_TENSORS
from keras_tinygrad.src.ops.core import Variable
from keras_tinygrad.src.ops.core import compute_output_spec
from keras_tinygrad.src.ops.core import device_scope

# keras >= 3.16 gates its training and gradient checks on this flag (the
# numpy and openvino backends say False).
SUPPORTS_GRADIENT = True

distribution_lib = None

if hasattr(_config, "backend_is_pluggable"):
    __all__ = [
        "IS_THREAD_SAFE",
        "SUPPORTS_COMPLEX_DTYPES",
        "SUPPORTS_GRADIENT",
        "SUPPORTS_RAGGED_TENSORS",
        "SUPPORTS_SPARSE_TENSORS",
        "Variable",
        "compute_output_spec",
        "device_scope",
        "distribution_lib",
        "name_scope",
        "ops",
        "random",
        "rnn",
    ]
else:
    from keras_tinygrad.src.ops import core
    from keras_tinygrad.src.ops import image
    from keras_tinygrad.src.ops import linalg
    from keras_tinygrad.src.ops import math
    from keras_tinygrad.src.ops import nn
    from keras_tinygrad.src.ops import numpy
    from keras_tinygrad.src.ops.core import cast
    from keras_tinygrad.src.ops.core import cond
    from keras_tinygrad.src.ops.core import convert_to_numpy
    from keras_tinygrad.src.ops.core import convert_to_tensor
    from keras_tinygrad.src.ops.core import is_tensor
    from keras_tinygrad.src.ops.core import random_seed_dtype
    from keras_tinygrad.src.ops.core import shape
    from keras_tinygrad.src.ops.core import standardize_dtype_hook
    from keras_tinygrad.src.ops.core import vectorized_map
    from keras_tinygrad.src.rnn import bidirectional_gru
    from keras_tinygrad.src.rnn import bidirectional_lstm
    from keras_tinygrad.src.rnn import cudnn_ok
    from keras_tinygrad.src.rnn import gru
    from keras_tinygrad.src.rnn import lstm
    from keras_tinygrad.src.rnn import rnn  # noqa: F811 -- the function

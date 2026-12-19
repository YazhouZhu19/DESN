"""Use the session API of the original DESN implementation."""

import tensorflow as tensorflow

tf = tensorflow.compat.v1 if tensorflow.__version__.split(".")[0] != "1" else tensorflow

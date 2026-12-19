"""Single-image DESN graph from Zhu et al. (2021), Figs. 1–4."""

from .backend import tf


def _conv(x, channels, size, name, stride=1, transpose=False):
    """SAME convolution. Figure 3 uses stride one even for transposed filters."""
    batch, height, width, inputs = x.shape.as_list()
    layout = [channels, inputs] if transpose else [inputs, channels]
    with tf.variable_scope(name):
        kernel = tf.get_variable(
            "kernel", [size, size] + layout, initializer=tf.glorot_uniform_initializer()
        )
        bias = tf.get_variable("bias", [channels], initializer=tf.zeros_initializer())
        if transpose:
            y = tf.nn.conv2d_transpose(
                x, kernel, [batch, height, width, channels], [1, 1, 1, 1], "SAME"
            )
        else:
            y = tf.nn.conv2d(x, kernel, [1, stride, stride, 1], "SAME")
        return tf.nn.bias_add(y, bias)


def _bn(x, name):
    """Use the current image's statistics throughout the single-image fit."""
    with tf.variable_scope(name):
        channels = x.shape.as_list()[-1]
        scale = tf.get_variable("gamma", [channels], initializer=tf.ones_initializer())
        offset = tf.get_variable("beta", [channels], initializer=tf.zeros_initializer())
        mean, variance = tf.nn.moments(x, axes=[0, 1, 2])
        return tf.nn.batch_normalization(x, mean, variance, offset, scale, 1e-3)


def _activate(x, name):
    return tf.nn.leaky_relu(_bn(x, name), alpha=0.2)


def _down(x, channels):
    # Fig. 2. Only the first convolution halves the spatial resolution.
    x = _activate(_conv(x, channels, 3, "conv1", stride=2), "bn1")
    return _activate(_conv(x, channels, 3, "conv2"), "bn2")


def _up(x, channels):
    # Read Fig. 3 bottom to top. Its diagram shows two transposed filters
    # and three normalizations, although Sec. 2.1 also mentions three filters.
    x = _bn(x, "bn0")
    x = _activate(_conv(x, channels, 3, "deconv1", transpose=True), "bn1")
    x = _activate(_conv(x, channels, 1, "deconv2", transpose=True), "bn2")
    height, width = x.shape.as_list()[1:3]
    return tf.image.resize_bilinear(x, [2 * height, 2 * width], align_corners=False)


def build_desn(x, return_features=False):
    """Map one fixed random NHWC tensor to a linear, single-channel estimate.

    With return_features=True, also return the maps at each scale. Level 1
    corresponds to 128 × 128 and level 5 to 8 × 8. The decoder maps are the
    inputs to the upsampling blocks, including the four skip channels.
    """
    x = tf.convert_to_tensor(x, dtype=tf.float32)
    x.set_shape([1, 256, 256, 1])
    widths = (8, 16, 32, 64, 128)
    features = {}
    with tf.variable_scope(None, default_name="desn"):
        for level, channels in enumerate(widths, start=1):
            with tf.variable_scope("down_%d" % level):
                x = _down(x, channels)
                features["down_%d" % level] = x
            with tf.variable_scope("skip_%d" % level):
                # Fig. 4 projects every encoder level to four channels.
                features["skip_%d" % level] = _activate(_conv(x, 4, 3, "conv"), "bn")

        for level in range(5, 0, -1):
            with tf.variable_scope("up_%d" % level):
                # Fig. 1 starts the decoder at 8 × 8 × 4. Only the four
                # finer scales concatenate a previous decoder output.
                skip = features["skip_%d" % level]
                x = skip if level == 5 else tf.concat([x, skip], axis=3)
                features["decoder_%d" % level] = x
                x = _up(x, widths[level - 1])
                features["up_%d" % level] = x

        output = _conv(x, 1, 1, "output")
    return (output, features) if return_features else output

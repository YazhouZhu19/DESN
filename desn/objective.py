"""DESN loss and evaluation operators. Inputs are single-channel NHWC tensors."""

import numpy as np

from .backend import tf

VARIANTS = ("mse", "mse-ssim", "desn")
WEIGHT = 0.1
WINDOW = 11
GAUSSIAN_STD = 1.5


def structural_similarity(x, y):
    """Eqs. (10)–(16), averaging over centers with full Gaussian support."""
    t = np.arange(WINDOW) - WINDOW // 2
    g = np.exp(-0.5 * (t / GAUSSIAN_STD) ** 2)
    g /= g.sum()
    # All five moments use the same separable, normalized Gaussian.
    moments = tf.concat([x, y, x * x, y * y, x * y], axis=-1)
    for shape in ((WINDOW, 1, 1, 1), (1, WINDOW, 1, 1)):
        kernel = tf.constant(np.tile(g.reshape(shape), (1, 1, 5, 1)), dtype=x.dtype)
        moments = tf.nn.depthwise_conv2d(moments, kernel, [1, 1, 1, 1], "VALID")
    mx, my, xx, yy, xy = tf.split(moments, 5, axis=-1)
    var_x, var_y = xx - mx * mx, yy - my * my
    cov = xy - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    luminance = (2 * mx * my + c1) / (mx * mx + my * my + c1)
    cs = (2 * cov + c2) / (var_x + var_y + c2)
    return tf.reduce_mean(luminance * cs)


def _entropy(counts):
    p = counts / tf.reduce_sum(counts)
    # The maximum only safeguards log(0). A zero count contributes exactly zero.
    return -tf.reduce_sum(p * tf.log(tf.maximum(p, 1e-12)))


def information_entropy(output, surrogate=False):
    """Eq. (26) in nats. Optionally use a linear histogram for the gradient only."""
    values = tf.reshape(tf.clip_by_value(output, 0.0, 1.0) * 255.0, [-1])
    index = tf.cast(tf.round(values), tf.int32)
    counts = tf.math.unsorted_segment_sum(tf.ones_like(values), index, 256)
    hard = _entropy(counts)
    if not surrogate:
        return hard

    # The paper does not specify the derivative of the intensity histogram.
    # Distribute mass to adjacent bins for the backward pass. Subtracting the
    # stopped value leaves exactly zero in the forward pass.
    lower = tf.cast(tf.floor(values), tf.int32)
    fraction = values - tf.floor(values)
    soft = _entropy(
        tf.math.unsorted_segment_sum(1 - fraction, lower, 256)
        + tf.math.unsorted_segment_sum(fraction, tf.minimum(lower + 1, 255), 256)
    )
    return hard + (soft - tf.stop_gradient(soft))


def objective(prediction, noisy, variant="desn", ie_gradient="linear"):
    """Fit only the noisy observation, never a reference image."""
    if variant not in VARIANTS or ie_gradient not in ("linear", "none"):
        raise ValueError("Unknown objective or entropy gradient")
    # Eq. (17) on the same valid patches as the SSIM term.
    error = tf.square(prediction - noisy)
    mse = tf.reduce_mean(tf.nn.avg_pool(
        error, [1, WINDOW, WINDOW, 1], [1, 1, 1, 1], "VALID"
    ))
    losses = {"mse": mse}
    total = mse
    if variant != "mse":
        losses["structural"] = 1.0 - structural_similarity(prediction, noisy)
        total = total + losses["structural"]
    if variant == "desn":
        losses["ie"] = information_entropy(prediction, surrogate=ie_gradient == "linear")
        total = total + WEIGHT * losses["ie"]  # positive sign in Eq. (27)
    losses["loss"] = total
    return losses


def metrics(output, reference):
    """Section 3.3 on the unpadded field. Intensities in [0, 1]."""
    mse = tf.reduce_mean(tf.square(output - reference))
    psnr = -10.0 * tf.log(mse) / tf.log(10.0)
    # Eq. (28), one-sided forward differences with zero differences at the edge.
    dx = tf.pad(output[:, :, 1:, :] - output[:, :, :-1, :], [[0, 0], [0, 0], [0, 1], [0, 0]])
    dy = tf.pad(output[:, 1:, :, :] - output[:, :-1, :, :], [[0, 0], [0, 1], [0, 0], [0, 0]])
    return {
        "psnr": psnr,
        "ssim": structural_similarity(output, reference),
        "ie": information_entropy(output),
        "ag": tf.reduce_mean(tf.sqrt(tf.square(dx) + tf.square(dy))),
    }

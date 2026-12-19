"""Check the published diagrams independently of denoising quality."""

import unittest

import numpy as np

from desn.backend import tf
from desn.model import build_desn


class ArchitectureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = tf.Graph()
        with cls.graph.as_default():
            tf.set_random_seed(7)
            cls.x = tf.placeholder(tf.float32, [1, 256, 256, 1])
            cls.output, cls.maps = build_desn(cls.x, return_features=True)
            cls.forward = cls.graph.get_operations()
            cls.weights = tf.trainable_variables()

    def test_feature_maps_and_skip_routing(self):
        # Fig. 1, from the top of the encoder to the bottleneck.
        for level, (size, width, merged) in enumerate(
            [(128, 8, 20), (64, 16, 36), (32, 32, 68), (16, 64, 132), (8, 128, 4)],
            start=1,
        ):
            with self.subTest(level=level):
                down = self.maps["down_%d" % level]
                skip = self.maps["skip_%d" % level]
                decoder = self.maps["decoder_%d" % level]
                up = self.maps["up_%d" % level]
                self.assertEqual(down.shape.as_list(), [1, size, size, width])
                self.assertEqual(skip.shape.as_list(), [1, size, size, 4])
                self.assertEqual(decoder.shape.as_list(), [1, size, size, merged])
                self.assertEqual(up.shape.as_list(), [1, 2 * size, 2 * size, width])
                if level == 5:
                    self.assertIs(decoder, skip)
                else:
                    previous = self.maps["up_%d" % (level + 1)]
                    self.assertIs(decoder.op.inputs[0], previous)
                    self.assertIs(decoder.op.inputs[1], skip)
        self.assertEqual(self.output.shape.as_list(), [1, 256, 256, 1])
        self.assertEqual(self.output.op.type, "BiasAdd")

    def test_filters_and_resampling(self):
        # TF represents each transposed convolution as Conv2DBackpropInput.
        filters = []
        for op in self.forward:
            if op.type in ("Conv2D", "Conv2DBackpropInput"):
                kernel = op.inputs[1].shape.as_list()
                stride = op.get_attr("strides")
                self.assertEqual(kernel[0], kernel[1])
                self.assertEqual(stride[1], stride[2])
                filters.append((op.type, kernel[0], stride[1]))
            elif op.type == "ResizeBilinear":
                filters.append(op.type)
        # Two down convolutions (Fig. 2) and one skip convolution (Fig. 4).
        down_skip = [("Conv2D", 3, 2), ("Conv2D", 3, 1), ("Conv2D", 3, 1)]
        up = [
            ("Conv2DBackpropInput", 3, 1),
            ("Conv2DBackpropInput", 1, 1),
            "ResizeBilinear",
        ]
        self.assertEqual(filters, down_skip * 5 + up * 5 + [("Conv2D", 1, 1)])

        # In Fig. 3 the first BN acts on the merged map before either filter.
        scales = [
            w.shape.as_list()[0] for w in self.weights if w.name.endswith("/gamma:0")
        ]
        expected = [8, 8, 4, 16, 16, 4, 32, 32, 4, 64, 64, 4, 128, 128, 4]
        expected += [4, 128, 128, 132, 64, 64, 68, 32, 32, 36, 16, 16, 20, 8, 8]
        self.assertEqual(scales, expected)

    def test_gradient_reaches_all_filters(self):
        # Random numbers here only exercise the graph. No MRI data is needed.
        x = np.random.RandomState(9).randn(1, 256, 256, 1).astype(np.float32)
        with self.graph.as_default():
            kernels = [w for w in self.weights if w.name.endswith("/kernel:0")]
            self.assertEqual(len(kernels), 26)
            grads = tf.gradients(tf.reduce_mean(tf.square(self.output)), kernels)
            self.assertTrue(all(g is not None for g in grads))
            norms = [tf.reduce_sum(tf.square(g)) for g in grads]
            with tf.Session() as session:
                session.run(tf.global_variables_initializer())
                values = session.run(norms, feed_dict={self.x: x})
        self.assertTrue(np.isfinite(values).all())
        self.assertGreater(min(values), 0.0)


if __name__ == "__main__":
    unittest.main()

"""Analytic checks for the published equations and the declared conventions."""

import unittest

import numpy as np

from desn.backend import tf
from desn.objective import information_entropy, metrics, objective, structural_similarity


class ObjectiveTests(unittest.TestCase):
    def test_gaussian_patch_and_loss_ablation(self):
        # One valid center. Compute Eq. (16) independently in double precision.
        rng = np.random.RandomState(1)
        a, b = rng.rand(2, 11, 11)
        yy, xx = np.mgrid[-5:6, -5:6]
        weights = np.exp(-(xx ** 2 + yy ** 2) / (2 * 1.5 ** 2))
        weights /= weights.sum()
        u, v = np.sum(weights * a), np.sum(weights * b)
        cov = np.sum(weights * (a - u) * (b - v))
        variance = np.sum(weights * ((a - u) ** 2 + (b - v) ** 2))
        ssim = ((2*u*v + .0001) / (u*u + v*v + .0001)
                * (2*cov + .0009) / (variance + .0009))
        with tf.Graph().as_default(), tf.Session() as session:
            x, y = [tf.constant(i[None, :, :, None], tf.float32) for i in (a, b)]
            score = session.run(structural_similarity(x, y))
            loss = [session.run(objective(x, y, kind)) for kind in ("mse", "mse-ssim", "desn")]
        self.assertAlmostEqual(score, ssim, places=5)
        self.assertAlmostEqual(loss[0]["loss"], np.mean((a - b) ** 2), places=6)
        self.assertAlmostEqual(loss[1]["loss"], loss[0]["loss"] + 1 - ssim, places=5)
        self.assertAlmostEqual(loss[2]["loss"], loss[1]["loss"] + .1 * loss[2]["ie"], places=6)

    def test_entropy_forward_and_backward(self):
        values = np.array([0.0, 0.0, 0.25, 0.51, 0.51, 1.0], dtype=np.float32)
        p = np.array([2, 1, 2, 1]) / 6
        with tf.Graph().as_default(), tf.Session() as session:
            x = tf.constant(values)
            hard = information_entropy(x)
            ste = information_entropy(x, surrogate=True)
            a, b, grad = session.run([hard, ste, tf.gradients(ste, x)[0]])
            self.assertAlmostEqual(a, -(p * np.log(p)).sum(), places=6)
            self.assertEqual(a, b)
            self.assertTrue(np.isfinite(grad).all())
            self.assertGreater(np.abs(grad).max(), 0)
            self.assertEqual(session.run(information_entropy(tf.zeros_like(x))), 0.0)

    def test_constant_and_ramp_metrics(self):
        field = np.tile(np.linspace(0, 1, 16, dtype=np.float32), (16, 1))
        with tf.Graph().as_default(), tf.Session() as session:
            x = tf.constant(field[None, :, :, None])
            y = tf.zeros_like(x)
            m = session.run(metrics(x, y))
            same = session.run(metrics(y, y))
        self.assertAlmostEqual(m["psnr"], -10 * np.log10(np.mean(field**2)), places=5)
        self.assertAlmostEqual(m["ag"], 1 / 16, places=6)
        self.assertAlmostEqual(m["ie"], np.log(16), places=6)
        self.assertAlmostEqual(same["ssim"], 1.0, places=6)
        self.assertEqual(same["psnr"], float("inf"))
        self.assertEqual(same["ag"], 0.0)

    def test_nonzero_ie_gradient_contribution(self):
        with tf.Graph().as_default(), tf.Session() as session:
            x = tf.constant(np.random.RandomState(7).rand(1, 16, 16, 1), dtype=tf.float32)
            y = tf.zeros_like(x)
            gradients = []
            for mode in ("none", "linear"):
                loss = objective(x, y, "desn", mode)["loss"]
                gradients.append(tf.gradients(loss, x)[0])
            a, b = session.run(gradients)
        self.assertTrue(np.isfinite(b).all())
        self.assertFalse(np.allclose(a, b))

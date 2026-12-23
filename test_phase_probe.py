import unittest

import numpy as np

from phase_probe import errors, expected_spectrum, scan


class PhaseProbeTests(unittest.TestCase):
    def test_signed_linear_shells_and_handedness(self):
        lags = np.array([3, 10, 22])
        g = np.array([0.4, -0.7, 0.2])
        measured = scan(lambda x: 2.7 + x @ g, lags, epsilon=.01, points=64)
        exact = expected_spectrum(lags, g, 64)
        np.testing.assert_allclose(measured["spectrum"], exact, atol=1e-13)
        self.assertAlmostEqual(measured["spectrum"][10].real, -.7)
        self.assertAlmostEqual(abs(measured["spectrum"][64 - 10]), 0)

    def test_repeated_lags_form_weighted_not_counted_shell(self):
        lags = np.array([3, 3, 10])
        g = np.array([.4, -.4, .2])
        spectrum = scan(lambda x: x @ g, lags, points=32)["spectrum"]
        np.testing.assert_allclose(spectrum, expected_spectrum(lags, g, 32), atol=1e-14)
        self.assertAlmostEqual(spectrum[3].real, 0)

    def test_softmax_phase_response_converges(self):
        rng = np.random.default_rng(20261221)
        lags = np.array([4, 9, 17, 27])
        a, b, v = rng.normal(size=(3, 4))

        def detector(theta):
            logits = a * np.cos(theta) + b * np.sin(theta)
            weights = np.exp(logits - logits.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
            return weights @ v

        weights = np.exp(a - a.max())
        weights /= weights.sum()
        g = weights * (v - weights @ v) * b
        exact = expected_spectrum(lags, g, 64)
        e = [errors(scan(detector, lags, epsilon=eps, points=64)["spectrum"],
                    exact, lags)["relative_l2"] for eps in [.04, .02, .01]]
        self.assertGreater(e[0] / e[1], 3.8)
        self.assertGreater(e[1] / e[2], 3.8)
        self.assertLess(e[-1], .001)

    def test_no_response_is_no_response(self):
        out = scan(lambda x: np.zeros(len(x)), [1, 2], points=16)
        self.assertFalse(np.any(out["chi"]))
        self.assertFalse(np.any(out["spectrum"]))

    def test_rejects_an_aliasing_grid(self):
        with self.assertRaises(ValueError):
            scan(lambda x: np.zeros(len(x)), [2, 20], points=16)


if __name__ == "__main__":
    unittest.main()

import unittest
import numpy as np
from theta_scan import ANGLES, BASE, R, RATE, TAU, counted, scans


class Detector(unittest.TestCase):
    def test_dead_time_is_softmax_with_a_one(self):
        for tube in (.1, 1, 30, 1000):
            for angle in (-140, 0, 65):
                a = BASE.copy(); a[0] = np.deg2rad(angle)
                x = np.exp(np.log(tube * RATE * TAU) + R * np.cos(a))
                np.testing.assert_allclose(counted(angle, tube)[0] * TAU, x / (1 + x.sum()), rtol=1e-12)

    def test_swamped_is_plain_softmax_and_counts_always_were(self):
        e = np.exp(R * np.cos(BASE)); plain = e / e.sum()
        np.testing.assert_allclose(counted(0, 1e9)[0] * TAU, plain, rtol=1e-6)
        for tube in (.1, 1, 1000):
            y = counted(0, tube)[0]; np.testing.assert_allclose(y / y.sum(), plain, rtol=1e-12)

    def test_b_sinks_when_a_comes_in(self):
        b = counted(np.array([180, 0]), 100)[:, 1]
        self.assertLess(b[1], .5 * b[0])

    def test_middle_beats_top(self):
        for tube in (1, 100):
            top, middle, _ = np.nanmean(np.abs(scans(600, tube)), 0)
            self.assertGreater(top, 8 * middle)


if __name__ == "__main__":
    unittest.main()

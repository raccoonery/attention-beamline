"""Two directions through the same toy attention head. No downloads."""
import numpy as np
from phase_probe import scan


def measure(angle=0., epsilon=.01):
    # q=(1,0); scale absorbed into key lengths. Angles in radians.
    angles = np.array([angle, 1., -1., 2.])
    lengths = np.array([2., 1.5, 1., 2.])
    values = np.array([1., -1., .5, -1.])
    lags = np.arange(1, 5)

    def weights(phase, gain):
        logits = lengths * np.cos(angles + phase) * (1 + gain)
        w = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return w / w.sum(axis=-1, keepdims=True)

    def response(fn):
        return scan(fn, lags, epsilon, 32)['spectrum'][lags].real

    w = weights(0, 0)
    phase = response(lambda x: weights(x, 0) @ values)
    gain = response(lambda x: weights(0, x) @ values)
    base = w * (values - w @ values) * lengths
    np.testing.assert_allclose(phase, -base * np.sin(angles), atol=epsilon**2)
    np.testing.assert_allclose(gain, base * np.cos(angles), atol=epsilon**2)
    return np.column_stack((w, phase, gain))


if __name__ == '__main__':
    print('attention    phase     gain')
    print(measure().round(6))

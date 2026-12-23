"""The numbers behind the detector on the page. NumPy only.

1. Finding the middle of a theta scan: the top of the hill against halfway down each side.
2. A detector with dead time is a softmax with a 1 under the line, and a swamped one is a plain softmax.
"""
import numpy as np

R = np.array([2, 1.5, 1, 2])            # key lengths, as in phase_probe
BASE = np.array([0, 1, -1, 2.0])        # key angles in radians; A is the one we turn
RATE, TAU, DWELL = 1300.0, 0.01288 / 1300.0, 0.1   # counts/s per unit of e^score, seconds deaf per photon, seconds per point
ANGLES = np.arange(-180, 181, 4)


def counted(a_deg, tube=1.0):
    """Counts per second in each peak, after the detector's been deaf for TAU after every photon it took."""
    angle = np.tile(BASE, (np.size(a_deg), 1)); angle[:, 0] = np.deg2rad(a_deg)
    n = tube * RATE * np.exp(R * np.cos(angle))
    return n / (1 + TAU * n.sum(1, keepdims=True))


def middle(x, y):
    """Halfway down each side by a straight line through the steep part, then split the difference."""
    ends = max(3, len(x) // 12)
    base, top = np.r_[y[:ends], y[-ends:]].mean(), np.sort(y)[-5:].mean()
    half, peak = (base + top) / 2, int(np.convolve(y, np.ones(5) / 5, "same").argmax())
    sides = []
    for step in (-1, 1):
        pts, i = [], peak
        while 0 <= i < len(x) and y[i] > base + .2 * (top - base):
            if y[i] < base + .8 * (top - base): pts.append(i)
            i += step
        if len(pts) < 2: return np.nan, np.nan
        slope, cut = np.polyfit(x[pts], y[pts], 1); sides.append((half - cut) / slope)
    return sum(sides) / 2, sides[1] - sides[0]


def scans(n=4000, tube=1.0, seed=56):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        crooked = rng.uniform(-30, 30)
        y = rng.poisson(counted(ANGLES - crooked, tube)[:, 0] * DWELL) / DWELL
        m, width = middle(ANGLES, y); out.append((ANGLES[y.argmax()] - crooked, m - crooked, width))
    return np.array(out)


if __name__ == "__main__":
    for tube in (1, 10, 100):
        s = scans(tube=tube); bad = np.isnan(s[:, 1]).mean(); s = s[~np.isnan(s[:, 1])]
        print(f"tube x{tube:<4d} the top is out by {np.abs(s[:,0]).mean():5.2f} deg on average, the middle by {np.abs(s[:,1]).mean():.2f}"
              f"   ({np.abs(s[:,0]).mean()/np.abs(s[:,1]).mean():.0f} times; middle's bias {s[:,1].mean():+.3f}, worst {np.abs(s[:,1]).max():.1f}, width {s[:,2].mean():.0f}, no answer {bad:.1%})")
    for tube in (1, 10, 100, 1e6):
        busy = counted(0, tube)[0] * TAU; e = np.exp(R * np.cos(BASE)); x = np.log(tube * RATE * TAU) + R * np.cos(BASE)
        off_by_one = np.exp(x) / (1 + np.exp(x).sum()); plain = e / e.sum()
        print(f"tube x{tube:<9g} busy with A B C D {busy.round(4)} idle {1-busy.sum():.4f}   minus softmax-with-a-1: {np.abs(busy-off_by_one).max():.1e}   minus softmax: {np.abs(busy-plain).max():.1e}")

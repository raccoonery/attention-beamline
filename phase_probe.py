"""Phase-coded local susceptibility; NumPy only, no model dependencies."""
from __future__ import annotations

import numpy as np


def scan(readout, lags, epsilon=0.02, points=128):
    """readout accepts (probes, sites), returns one real scalar per probe.

    Uniform k in [0,2pi), integer supplied lags. Complete complex quadrature
    permits a signed lag spectrum; this is not a radial pair-count estimator.
    """
    lags = np.asarray(lags, dtype=float)
    if epsilon <= 0 or points < 2 or lags.ndim != 1:
        raise ValueError("Invalid probe grid")
    if not np.all(lags == np.round(lags)) or lags.min() < 0 or lags.max() >= points:
        raise ValueError("This pilot requires unaliased nonnegative integer lags")
    k = 2 * np.pi * np.arange(points) / points
    c, s = np.cos(k[:, None] * lags), np.sin(k[:, None] * lags)
    phases = epsilon * np.concatenate((c, -c, s, -s))
    values = np.asarray(readout(phases), dtype=float)
    if values.shape != (4 * points,) or not np.isfinite(values).all():
        raise ValueError("Readout must return one finite scalar per probe")
    cp, cm, sp, sm = np.split(values, 4)
    chi = ((cp - cm) + 1j * (sp - sm)) / (2 * epsilon)
    # chi(k) uses +i*k*d. Negative-exponent FFT over k therefore returns +d.
    spectrum = np.fft.fft(chi) / points
    return dict(k=k, chi=chi, spectrum=spectrum)


def expected_spectrum(lags, derivatives, points):
    out = np.zeros(points, dtype=float)
    np.add.at(out, np.asarray(lags, dtype=int), derivatives)
    return out


def errors(spectrum, expected, support):
    spectrum, expected = np.asarray(spectrum), np.asarray(expected)
    denom = max(float(np.linalg.norm(expected)), 1e-20)
    outside = np.ones(len(expected), dtype=bool)
    outside[np.asarray(support, dtype=int)] = False
    return dict(
        relative_l2=float(np.linalg.norm(spectrum - expected) / denom),
        max_absolute=float(np.max(np.abs(spectrum - expected))),
        off_support_l2=float(np.linalg.norm(spectrum[outside]) / denom),
        imaginary_l2=float(np.linalg.norm(spectrum.imag) / denom),
    )

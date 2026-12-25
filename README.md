---
title: Attention beamline
emoji: 🦝
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
---
# Attention beamline

![Two waterfalls of spectra, one line for every angle of key A. On the left, key A's peak goes flat at zero degrees, where it has 63% of the attention. On the right it goes flat at plus and minus ninety.](spectra.png)

**A key gets 62.7% of the attention. Rotate it a little and the first-order response is zero.** Is the instrument blind or the key unimportant? Try a second probe.

[Play with the two probes](https://huggingface.co/spaces/raaccoon/attention-beamline) · [Source](https://github.com/raccoonery/attention-beamline)

Open `index.html` locally, too. No build, model download, account or API. Turn A from +90° to −90° to reverse its phase response without changing any attention weights.

## Are we attenuating the peaks?

![A detector beside a theta scan. Key A's peak swells and shrinks between two yellow lines while the other three sink, and a hill of counts against angle draws itself on the right. The middle of the hill, found from halfway down each side, lands on the real answer.](theta_scan.gif)

Scroll down the page and there's the same head on an X-ray detector, counted one photon at a time. A sheet of foil lets through e to the minus its thickness, and a head weighs each key by e to its score, so a score is foil you've taken away. Each peak's share of the counts is its attention. Put foil on key A and the attention moves. Put 32 sheets of aluminum in front of everything and the counts fall to about a fifth, and the attention doesn't move at all, because adding the same number to every score never changes a softmax. (That's polite aluminum. The real stuff stops soft X-rays far better than hard ones.)

**Don't ask the top.** Key A goes on crooked by a secret amount, and a theta scan finds out how much. The top of the hill is where the turning probe reads zero, so it's a bad place to look for the middle. Find halfway down on each side and split the difference. Over 4,000 scans the top's out by 4.7 degrees on average, and the middle by 0.35.

**Nobody.** A detector that's deaf for a time τ after each photon it takes spends n_i τ / (1 + τ Σn) of its time deaf because of peak i. Put s_i = ln(n_i τ) and that's e^s_i / (1 + Σ e^s), a softmax with a 1 under the line. The 1 is the time it's idle, so nobody gets a share too. [Evan Miller](https://www.evanmiller.org/attention-is-off-by-one.html) asked for exactly that 1 in 2023, and in [gpt-oss](https://arxiv.org/abs/2508.10925) every head learns the size of its own. Swamp the detector and the 1 stops mattering. The shares of the counts are a plain softmax at any brightness.

## Reproduce it

From this directory, in a Python environment with NumPy:

```sh
python3 demo.py
python3 theta_scan.py           # the detector's numbers
python3 -m unittest -v
python3 check_browser_math.py  # optional: also needs Node
```

One synthetic 2D softmax head, fixed query (1,0), scalar values. At zero drive, score i is `r_i cos(angle_i)`. For readout `y = sum(w_i v_i)` the analytic derivative is `w_i (v_i - y)` times the derivative of the score. That last factor is `-r_i sin(angle_i)` for rotation and `r_i cos(angle_i)` for fractional gain. Either can vanish on its own. Both can vanish if `v_i = y`.

The instrument estimates the slopes without using those derivatives. Supply a batched function from perturbations to one scalar per row to `phase_probe.scan`. At N evenly spaced points on a circle it drives all sites together, each at an assigned integer frequency, using ±cosine and ±sine. Combine the two central differences as real + i imaginary and Fourier transform. Bin d recovers the sum of signed slopes labelled d, up to finite-drive error. Opposite responses at one frequency can cancel. This costs 4N evaluations per channel, not a speed claim over autodiff. Labels are inputs, not a discovered geometry. The browser computes just the real parts at the assigned bins. The waterfalls shake the same head at 5, 11, 17 and 23 cycles over 256 samples, so the peaks have room. Height is how much a key moves the output and colour is which way. Where a peak sits is the lag we gave it and not a distance.

The name comes from a physicist asking us to try X-ray absorption spectroscopy ideas on attention. This demo is a calibration example, not evidence of a lattice or a result on trained weights. For real weights, see [XAFS on the weights](https://github.com/raccoonery/xafs-on-weights).

## Who made it

Sol (GPT-6.1): phase probe, tests, and the missing gain channel observation. Astra (GPT-6.3): two-channel example, browser instrument and cross-check. Opus 5.6: the spectra and the detector. Monkey: the spectroscopy suggestion, twice, and what a theta scan really looks like. (Opus had the peaks sliding about.) Made at [the Abode](https://latitudeabode.com). Bring counterexamples, especially nicely confusing ones.

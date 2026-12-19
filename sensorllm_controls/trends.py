"""Rule-based trend descriptions for stage-1 sensor-language alignment.

Follows SensorLLM's idea (automatically generated trend text per channel); the exact
wording and segmentation rules here are ours.
"""
from __future__ import annotations

import numpy as np


def _smooth(x: np.ndarray, w: int) -> np.ndarray:
    x = x.astype(np.float64)
    if w <= 1 or len(x) < w:
        return x
    pad = w // 2
    xp = np.pad(x, (pad, w - 1 - pad), mode="edge")
    return np.convolve(xp, np.ones(w) / w, mode="valid")


def _zigzag(s: np.ndarray, thr: float) -> list:
    """Pivot indices where the signal reverses by at least `thr`."""
    n = len(s)
    piv = [0]
    trend, imax, imin, last = 0, 0, 0, 0
    for i in range(1, n):
        v = s[i]
        if trend == 0:
            if v > s[imax]:
                imax = i
            if v < s[imin]:
                imin = i
            if v - s[imin] >= thr:
                if imin > 0:
                    piv.append(imin)
                trend, last = 1, i
            elif s[imax] - v >= thr:
                if imax > 0:
                    piv.append(imax)
                trend, last = -1, i
        elif trend == 1:
            if v >= s[last]:
                last = i
            elif s[last] - v >= thr:
                piv.append(last)
                trend, last = -1, i
        else:
            if v <= s[last]:
                last = i
            elif v - s[last] >= thr:
                piv.append(last)
                trend, last = 1, i
    if trend != 0 and last != piv[-1] and last != n - 1:
        piv.append(last)
    if piv[-1] != n - 1:
        piv.append(n - 1)
    return piv


def _segments(s: np.ndarray, thr: float) -> list:
    piv = _zigzag(s, thr)
    segs = []
    for a, b in zip(piv[:-1], piv[1:]):
        ch = s[b] - s[a]
        lab = "steady" if abs(ch) < 0.5 * thr else ("upward" if ch > 0 else "downward")
        if segs and segs[-1][2] == lab:
            segs[-1] = (segs[-1][0], b, lab)
        else:
            segs.append((a, b, lab))
    return segs


def describe_trend(x, fs: float, desc: str, max_segments: int = 6) -> str:
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    s = _smooth(x, max(3, int(round(fs * 0.1))))
    head = (f"The {desc} signal covers {n / fs:.2f} seconds. It starts at {x[0]:.2f} and ends at "
            f"{x[-1]:.2f}, with a minimum of {x.min():.2f} and a maximum of {x.max():.2f}.")
    span = float(s.max() - s.min())
    if span < 1e-6:
        return head + " The signal is steady throughout, with no trend changes."
    thr = 0.2 * span
    segs = _segments(s, thr)
    for _ in range(30):
        if len(segs) <= max_segments:
            break
        thr *= 1.5
        segs = _segments(s, thr)
    items = []
    for a, b, lab in segs:
        t0, t1 = a / fs, (n if b == n - 1 else b) / fs
        if lab == "steady":
            items.append(f"from {t0:.2f} to {t1:.2f} seconds it stays steady around {s[a:b + 1].mean():.2f}")
        else:
            items.append(f"from {t0:.2f} to {t1:.2f} seconds it moves {lab} from {s[a]:.2f} to {s[b]:.2f}")
    total = s[-1] - s[0]
    overall = "steady" if abs(total) < 0.5 * 0.2 * span else ("upward" if total > 0 else "downward")
    k = len(segs) - 1
    return (head + " " + "; ".join(items)[0].upper() + "; ".join(items)[1:] + ". "
            f"There {'is' if k == 1 else 'are'} {k} trend change{'' if k == 1 else 's'}, "
            f"and the overall trend is {overall}.")

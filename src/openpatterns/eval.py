"""Historical hit-rate evaluation for confirmed detections.

Methodology (fixed, so published numbers are reproducible):

- Only detections with ``status == CONFIRMED`` and a directional bias are
  evaluated; entry is the close of the confirmation bar (``confirmed_at``),
  i.e. the first bar the signal was actually knowable — no lookahead.
- For each horizon ``H``, the signed forward return is
  ``(close[confirmed_at + H] / entry - 1) * direction``.
- ``hit_rate`` is the fraction of signed returns > 0.

These are descriptive statistics on raw closes: no costs, no slippage, no
position sizing, overlapping signals are all counted. They quantify the
detector, not a trading strategy.
"""

from __future__ import annotations

import numpy as np

from .core import OHLCV, Detection, Status
from .scan import scan

__all__ = ["collect_returns", "merge_returns", "summarize"]

Returns = dict[str, dict[int, list[float]]]


def collect_returns(
    data: OHLCV,
    detections: list[Detection] | None = None,
    horizons: tuple[int, ...] = (5, 10, 20),
    order: int = 5,
) -> Returns:
    """Signed forward returns per pattern per horizon for one series."""
    dets = detections if detections is not None else scan(data, order=order)
    out: Returns = {}
    n = len(data)
    for d in dets:
        if d.status is not Status.CONFIRMED or d.confirmed_at is None:
            continue
        direction = int(d.direction)
        if direction == 0:
            continue
        i = d.confirmed_at
        entry = float(data.close[i])
        if entry <= 0:
            continue
        for h in horizons:
            j = i + h
            if j >= n:
                continue
            ret = (float(data.close[j]) / entry - 1.0) * direction
            out.setdefault(d.pattern, {}).setdefault(h, []).append(ret)
    return out


def merge_returns(*parts: Returns) -> Returns:
    """Pool returns from several series (e.g. symbols) into one table."""
    out: Returns = {}
    for part in parts:
        for pat, hs in part.items():
            for h, vals in hs.items():
                out.setdefault(pat, {}).setdefault(h, []).extend(vals)
    return out


def summarize(returns: Returns) -> list[dict]:
    """Flatten pooled returns into rows: pattern, horizon, n, hit_rate, mean, median."""
    rows: list[dict] = []
    for pat in sorted(returns):
        for h in sorted(returns[pat]):
            vals = np.asarray(returns[pat][h], dtype=float)
            if len(vals) == 0:
                continue
            rows.append({
                "pattern": pat,
                "horizon": h,
                "n": int(len(vals)),
                "hit_rate": float(np.mean(vals > 0)),
                "mean_return": float(vals.mean()),
                "median_return": float(np.median(vals)),
            })
    return rows

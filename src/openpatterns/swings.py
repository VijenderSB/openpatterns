"""Swing-point (pivot) extraction with explicit confirmation indices.

Two extractors are provided; both return :class:`Pivot` lists whose
``confirmed_at`` is the first bar at which the pivot was knowable with no
future data:

- :func:`rolling_pivots` — a bar ``i`` is a pivot high if ``high[i]`` is the
  strict maximum of ``high[i-order : i+order+1]``; it is only knowable at bar
  ``i + order``, so ``confirmed_at = i + order``.
- :func:`directional_change` — zigzag by percentage reversal; an extreme
  becomes a pivot the first bar the opposite move exceeds ``threshold``;
  ``confirmed_at`` is that bar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import OHLCV

__all__ = ["Pivot", "rolling_pivots", "directional_change"]


@dataclass(frozen=True)
class Pivot:
    index: int          # bar of the extreme itself
    price: float
    kind: str           # "high" | "low"
    confirmed_at: int   # first bar at which this pivot was locked


def rolling_pivots(data: OHLCV, order: int = 5) -> list[Pivot]:
    """Strict local extrema of ``high``/``low`` with window ``order``.

    Ties break toward the earliest bar (a flat top yields its first bar).
    """
    if order < 1:
        raise ValueError("order must be >= 1")
    high, low = data.high, data.low
    n = len(data)
    pivots: list[Pivot] = []
    for i in range(order, n - order):
        w_h = high[i - order : i + order + 1]
        if high[i] == w_h.max() and (w_h == high[i]).sum() == 1:
            pivots.append(Pivot(i, float(high[i]), "high", i + order))
        w_l = low[i - order : i + order + 1]
        if low[i] == w_l.min() and (w_l == low[i]).sum() == 1:
            pivots.append(Pivot(i, float(low[i]), "low", i + order))
    pivots.sort(key=lambda p: (p.index, p.kind))
    return pivots


def directional_change(data: OHLCV, threshold: float = 0.03) -> list[Pivot]:
    """Zigzag pivots: a reversal of ``threshold`` (fraction) locks the extreme.

    Uses close-to-extreme moves on high/low arrays. Streaming-friendly: the
    state at bar ``i`` depends only on bars ``<= i``.
    """
    if not (0 < threshold < 1):
        raise ValueError("threshold must be a fraction in (0, 1)")
    high, low = data.high, data.low
    n = len(data)
    pivots: list[Pivot] = []
    # start assuming nothing; track candidate extreme in current leg
    mode = None  # "up" leg tracks a candidate high; "down" leg a candidate low
    ext_i, ext_p = 0, float(high[0])
    low_i, low_p = 0, float(low[0])
    for i in range(1, n):
        if mode in (None, "up"):
            if high[i] > ext_p:
                ext_i, ext_p = i, float(high[i])
            if low[i] <= ext_p * (1 - threshold):
                if mode == "up" or mode is None:
                    pivots.append(Pivot(ext_i, ext_p, "high", i))
                mode = "down"
                low_i, low_p = i, float(low[i])
                continue
        if mode == "down":
            if low[i] < low_p:
                low_i, low_p = i, float(low[i])
            if high[i] >= low_p * (1 + threshold):
                pivots.append(Pivot(low_i, low_p, "low", i))
                mode = "up"
                ext_i, ext_p = i, float(high[i])
        elif mode is None:
            # also allow starting with a down leg
            if low[i] < low_p:
                low_i, low_p = i, float(low[i])
            if high[i] >= low_p * (1 + threshold) and low_p < float(low[0]):
                pivots.append(Pivot(low_i, low_p, "low", i))
                mode = "up"
                ext_i, ext_p = i, float(high[i])
    return pivots

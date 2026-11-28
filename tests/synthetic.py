"""Synthetic OHLCV builders for deterministic golden tests."""

from __future__ import annotations

from openpatterns import OHLCV


def path_closes(points: list[tuple[int, float]]) -> list[float]:
    """Piecewise-linear close path through (bar_index, price) anchors."""
    closes: list[float] = []
    for (i0, p0), (i1, p1) in zip(points, points[1:]):
        for i in range(i0, i1):
            closes.append(p0 + (p1 - p0) * (i - i0) / (i1 - i0))
    closes.append(points[-1][1])
    return closes


def bars_from_closes(closes: list[float], frac: float = 0.25, pad: float = 0.05) -> OHLCV:
    """Bars whose open sits part-way along the move, so that a local extreme
    bar strictly dominates its neighbours' highs/lows (no flat ties)."""
    o, h, l, c = [], [], [], []
    prev = closes[0]
    for i, cl in enumerate(closes):
        op = prev + frac * (cl - prev) if i > 0 else cl
        o.append(op)
        h.append(max(op, cl) + pad)
        l.append(min(op, cl) - pad)
        c.append(cl)
        prev = cl
    return OHLCV(o, h, l, c)


def raw(rows: list[tuple[float, float, float, float]]) -> OHLCV:
    o, h, l, c = zip(*rows)
    return OHLCV(list(o), list(h), list(l), list(c))


def red_ramp(start: float, n: int, step: float = 1.0) -> list[tuple[float, float, float, float]]:
    """n bearish bars with body ``step``, closing lower each bar."""
    rows = []
    close = start
    for _ in range(n):
        op = close
        close = close - step
        rows.append((op, op + 0.2, close - 0.2, close))
    return rows

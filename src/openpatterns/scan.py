"""Top-level scanning API."""

from __future__ import annotations

from typing import Iterable

from .candles import CANDLE_PATTERNS, detect_candles
from .chart_patterns import CHART_PATTERNS, detect_chart_patterns
from .core import Detection, OHLCV

__all__ = ["scan", "available_patterns"]


def available_patterns() -> dict[str, list[str]]:
    return {"candles": sorted(CANDLE_PATTERNS), "chart": sorted(CHART_PATTERNS)}


def scan(
    data: OHLCV,
    patterns: Iterable[str] | None = None,
    order: int = 5,
) -> list[Detection]:
    """Detect all (or the named) patterns on one series.

    Results are sorted by ``confirmed_at`` where set, else ``formed_at``,
    so iterating the list replays events in no-lookahead order.
    """
    if patterns is None:
        candle_names = None
        chart_names = None
    else:
        names = list(patterns)
        candle_names = [n for n in names if n in CANDLE_PATTERNS] or []
        chart_names = [n for n in names if n in CHART_PATTERNS] or []
        unknown = [n for n in names if n not in CANDLE_PATTERNS and n not in CHART_PATTERNS]
        if unknown:
            raise KeyError(f"unknown patterns: {unknown}")
    out: list[Detection] = []
    if candle_names is None or candle_names:
        out += detect_candles(data, candle_names)
    if chart_names is None or chart_names:
        out += detect_chart_patterns(data, chart_names, order=order)
    out.sort(key=lambda d: (d.confirmed_at if d.confirmed_at is not None else d.formed_at))
    return out

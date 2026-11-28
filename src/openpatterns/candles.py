"""Candlestick pattern rules.

Candlestick patterns are evaluated on **completed bars only**, so every
detection is born confirmed: ``formed_at == confirmed_at`` is the last bar of
the pattern, and nothing ever repaints.

All thresholds are explicit module constants (documented in the README); the
semantics are our own frozen spec, not a copy of any other library's code.

Size references are relative to ``avg_body``: the trailing mean absolute body
of the previous ``AVG_LEN`` bars (current bar excluded), so a bar's own size
never changes the yardstick it is measured against.
"""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np

from .core import Detection, Direction, OHLCV, Status

__all__ = ["detect_candles", "CANDLE_PATTERNS"]

# ---------------------------------------------------------------- thresholds
AVG_LEN = 14          # trailing bars for avg_body
TREND_LEN = 7         # bars used to establish prior trend context
LONG_BODY = 1.3       # body >= LONG_BODY * avg_body
SHORT_BODY = 0.5      # body <= SHORT_BODY * avg_body
DOJI_BODY = 0.10      # body <= DOJI_BODY * bar range
LONG_SHADOW = 2.0     # shadow >= LONG_SHADOW * body
TINY_SHADOW = 0.10    # shadow <= TINY_SHADOW * bar range
NEAR_EDGE = 0.05      # marubozu: shadows <= NEAR_EDGE * range
TWEEZER_TOL = 0.001   # highs/lows equal within 0.1%
PIERCE_MIN = 0.5      # piercing/dark-cloud midpoint penetration
LEG_SHADOW = 0.25     # long-legged/rickshaw: each shadow >= LEG_SHADOW * bar range
NEAR_MID = 0.10       # rickshaw man: body midpoint within NEAR_MID * range of range center
NECK_PEN = 0.15       # in-neck: close penetrates at most NECK_PEN of the prior body


class _Ctx:
    """Precomputed per-series arrays shared by all rules."""

    def __init__(self, d: OHLCV) -> None:
        self.o, self.h, self.l, self.c = d.open, d.high, d.low, d.close
        self.body = np.abs(self.c - self.o)
        self.rng = np.maximum(self.h - self.l, 1e-12)
        self.upper = self.h - np.maximum(self.o, self.c)
        self.lower = np.minimum(self.o, self.c) - self.l
        self.bull = self.c > self.o
        self.bear = self.c < self.o
        n = len(d)
        # trailing mean body of previous AVG_LEN bars, current excluded
        avg = np.full(n, np.nan)
        csum = np.concatenate(([0.0], np.cumsum(self.body)))
        for i in range(n):
            lo = max(0, i - AVG_LEN)
            if i - lo > 0:
                avg[i] = (csum[i] - csum[lo]) / (i - lo)
        self.avg_body = avg
        # prior trend: close[i-1] vs close[i-1-TREND_LEN]
        self.uptrend = np.zeros(n, dtype=bool)
        self.downtrend = np.zeros(n, dtype=bool)
        for i in range(TREND_LEN + 1, n):
            self.uptrend[i] = self.c[i - 1] > self.c[i - 1 - TREND_LEN]
            self.downtrend[i] = self.c[i - 1] < self.c[i - 1 - TREND_LEN]

    def long_body(self, i: int) -> bool:
        a = self.avg_body[i]
        return bool(not np.isnan(a) and a > 0 and self.body[i] >= LONG_BODY * a)

    def short_body(self, i: int) -> bool:
        a = self.avg_body[i]
        return bool(not np.isnan(a) and self.body[i] <= SHORT_BODY * a)

    def is_doji(self, i: int) -> bool:
        return bool(self.body[i] <= DOJI_BODY * self.rng[i])


Rule = Callable[[_Ctx, int], Direction | None]
CANDLE_PATTERNS: dict[str, tuple[int, Rule]] = {}


def _rule(name: str, bars: int):
    def deco(fn: Rule) -> Rule:
        CANDLE_PATTERNS[name] = (bars, fn)
        return fn
    return deco


# ------------------------------------------------------------- single bar
@_rule("doji", 1)
def _doji(x: _Ctx, i: int):
    if x.is_doji(i) and not (x.lower[i] >= LONG_SHADOW * max(x.body[i], 1e-12)
                             and x.upper[i] <= TINY_SHADOW * x.rng[i]) \
                    and not (x.upper[i] >= LONG_SHADOW * max(x.body[i], 1e-12)
                             and x.lower[i] <= TINY_SHADOW * x.rng[i]):
        return Direction.NEUTRAL
    return None


@_rule("dragonfly_doji", 1)
def _dragonfly(x: _Ctx, i: int):
    if x.is_doji(i) and x.lower[i] >= LONG_SHADOW * max(x.body[i], 1e-12) \
            and x.upper[i] <= TINY_SHADOW * x.rng[i] and x.lower[i] > 0:
        return Direction.BULLISH
    return None


@_rule("gravestone_doji", 1)
def _gravestone(x: _Ctx, i: int):
    if x.is_doji(i) and x.upper[i] >= LONG_SHADOW * max(x.body[i], 1e-12) \
            and x.lower[i] <= TINY_SHADOW * x.rng[i] and x.upper[i] > 0:
        return Direction.BEARISH
    return None


def _hammer_shape(x: _Ctx, i: int) -> bool:
    return bool(
        not x.is_doji(i)
        and x.lower[i] >= LONG_SHADOW * x.body[i]
        and x.upper[i] <= TINY_SHADOW * x.rng[i]
    )


def _inverted_shape(x: _Ctx, i: int) -> bool:
    return bool(
        not x.is_doji(i)
        and x.upper[i] >= LONG_SHADOW * x.body[i]
        and x.lower[i] <= TINY_SHADOW * x.rng[i]
    )


@_rule("hammer", 1)
def _hammer(x: _Ctx, i: int):
    if _hammer_shape(x, i) and x.downtrend[i]:
        return Direction.BULLISH
    return None


@_rule("hanging_man", 1)
def _hanging_man(x: _Ctx, i: int):
    if _hammer_shape(x, i) and x.uptrend[i]:
        return Direction.BEARISH
    return None


@_rule("inverted_hammer", 1)
def _inverted_hammer(x: _Ctx, i: int):
    if _inverted_shape(x, i) and x.downtrend[i]:
        return Direction.BULLISH
    return None


@_rule("shooting_star", 1)
def _shooting_star(x: _Ctx, i: int):
    if _inverted_shape(x, i) and x.uptrend[i]:
        return Direction.BEARISH
    return None


@_rule("marubozu", 1)
def _marubozu(x: _Ctx, i: int):
    if x.long_body(i) and x.upper[i] <= NEAR_EDGE * x.rng[i] and x.lower[i] <= NEAR_EDGE * x.rng[i]:
        return Direction.BULLISH if x.bull[i] else Direction.BEARISH
    return None


@_rule("spinning_top", 1)
def _spinning_top(x: _Ctx, i: int):
    if not x.is_doji(i) and x.short_body(i) \
            and x.upper[i] >= x.body[i] and x.lower[i] >= x.body[i]:
        return Direction.NEUTRAL
    return None


def _marubozu_shape(x: _Ctx, i: int) -> bool:
    """Both shadows within NEAR_EDGE of the bar range."""
    return bool(x.upper[i] <= NEAR_EDGE * x.rng[i] and x.lower[i] <= NEAR_EDGE * x.rng[i])


def _btop(x: _Ctx, i: int) -> float:
    """Top of the real body."""
    return float(max(x.o[i], x.c[i]))


def _bbot(x: _Ctx, i: int) -> float:
    """Bottom of the real body."""
    return float(min(x.o[i], x.c[i]))


def _long_legs(x: _Ctx, i: int) -> bool:
    """Doji whose range dwarfs avg_body and whose shadows are both long."""
    a = x.avg_body[i]
    return bool(
        x.is_doji(i)
        and not np.isnan(a) and a > 0 and x.rng[i] >= LONG_BODY * a
        and x.upper[i] >= LEG_SHADOW * x.rng[i]
        and x.lower[i] >= LEG_SHADOW * x.rng[i]
    )


@_rule("long_legged_doji", 1)
def _long_legged_doji(x: _Ctx, i: int):
    if _long_legs(x, i):
        return Direction.NEUTRAL
    return None


@_rule("rickshaw_man", 1)
def _rickshaw_man(x: _Ctx, i: int):
    mid_body = (x.o[i] + x.c[i]) / 2
    mid_rng = (x.h[i] + x.l[i]) / 2
    if _long_legs(x, i) and abs(mid_body - mid_rng) <= NEAR_MID * x.rng[i]:
        return Direction.NEUTRAL
    return None


@_rule("high_wave", 1)
def _high_wave(x: _Ctx, i: int):
    if not x.is_doji(i) and x.short_body(i) \
            and x.upper[i] >= LONG_SHADOW * x.body[i] \
            and x.lower[i] >= LONG_SHADOW * x.body[i]:
        return Direction.NEUTRAL
    return None


@_rule("bullish_belt_hold", 1)
def _bull_belt_hold(x: _Ctx, i: int):
    if x.bull[i] and x.long_body(i) and x.lower[i] <= NEAR_EDGE * x.rng[i] \
            and x.downtrend[i]:
        return Direction.BULLISH
    return None


@_rule("bearish_belt_hold", 1)
def _bear_belt_hold(x: _Ctx, i: int):
    if x.bear[i] and x.long_body(i) and x.upper[i] <= NEAR_EDGE * x.rng[i] \
            and x.uptrend[i]:
        return Direction.BEARISH
    return None


@_rule("closing_marubozu", 1)
def _closing_marubozu(x: _Ctx, i: int):
    if x.long_body(i):
        if x.bull[i] and x.upper[i] <= NEAR_EDGE * x.rng[i]:
            return Direction.BULLISH
        if x.bear[i] and x.lower[i] <= NEAR_EDGE * x.rng[i]:
            return Direction.BEARISH
    return None


# -------------------------------------------------------------- two bars
@_rule("bullish_engulfing", 2)
def _bull_engulf(x: _Ctx, i: int):
    j = i - 1
    if x.bear[j] and x.bull[i] and x.o[i] <= x.c[j] and x.c[i] >= x.o[j] \
            and x.body[i] > x.body[j] and x.downtrend[i]:
        return Direction.BULLISH
    return None


@_rule("bearish_engulfing", 2)
def _bear_engulf(x: _Ctx, i: int):
    j = i - 1
    if x.bull[j] and x.bear[i] and x.o[i] >= x.c[j] and x.c[i] <= x.o[j] \
            and x.body[i] > x.body[j] and x.uptrend[i]:
        return Direction.BEARISH
    return None


@_rule("bullish_harami", 2)
def _bull_harami(x: _Ctx, i: int):
    j = i - 1
    if x.bear[j] and x.long_body(j) and x.bull[i] \
            and x.o[i] > x.c[j] and x.c[i] < x.o[j] and x.downtrend[i]:
        return Direction.BULLISH
    return None


@_rule("bearish_harami", 2)
def _bear_harami(x: _Ctx, i: int):
    j = i - 1
    if x.bull[j] and x.long_body(j) and x.bear[i] \
            and x.o[i] < x.c[j] and x.c[i] > x.o[j] and x.uptrend[i]:
        return Direction.BEARISH
    return None


@_rule("piercing_line", 2)
def _piercing(x: _Ctx, i: int):
    j = i - 1
    mid = (x.o[j] + x.c[j]) / 2
    if x.bear[j] and x.long_body(j) and x.bull[i] and x.o[i] < x.c[j] \
            and x.c[i] > mid and x.c[i] < x.o[j] and x.downtrend[i]:
        return Direction.BULLISH
    return None


@_rule("dark_cloud_cover", 2)
def _dark_cloud(x: _Ctx, i: int):
    j = i - 1
    mid = (x.o[j] + x.c[j]) / 2
    if x.bull[j] and x.long_body(j) and x.bear[i] and x.o[i] > x.c[j] \
            and x.c[i] < mid and x.c[i] > x.o[j] and x.uptrend[i]:
        return Direction.BEARISH
    return None


@_rule("tweezer_top", 2)
def _tweezer_top(x: _Ctx, i: int):
    j = i - 1
    if abs(x.h[i] - x.h[j]) <= TWEEZER_TOL * x.h[j] and x.bull[j] and x.bear[i] and x.uptrend[i]:
        return Direction.BEARISH
    return None


@_rule("tweezer_bottom", 2)
def _tweezer_bottom(x: _Ctx, i: int):
    j = i - 1
    if abs(x.l[i] - x.l[j]) <= TWEEZER_TOL * max(x.l[j], 1e-12) \
            and x.bear[j] and x.bull[i] and x.downtrend[i]:
        return Direction.BULLISH
    return None


@_rule("bullish_harami_cross", 2)
def _bull_harami_cross(x: _Ctx, i: int):
    j = i - 1
    if x.bear[j] and x.long_body(j) and x.is_doji(i) \
            and _bbot(x, i) > x.c[j] and _btop(x, i) < x.o[j] and x.downtrend[i]:
        return Direction.BULLISH
    return None


@_rule("bearish_harami_cross", 2)
def _bear_harami_cross(x: _Ctx, i: int):
    j = i - 1
    if x.bull[j] and x.long_body(j) and x.is_doji(i) \
            and _bbot(x, i) > x.o[j] and _btop(x, i) < x.c[j] and x.uptrend[i]:
        return Direction.BEARISH
    return None


@_rule("bullish_doji_star", 2)
def _bull_doji_star(x: _Ctx, i: int):
    j = i - 1
    if x.bear[j] and x.long_body(j) and x.is_doji(i) \
            and _btop(x, i) < x.c[j] and x.downtrend[i]:
        return Direction.BULLISH
    return None


@_rule("bearish_doji_star", 2)
def _bear_doji_star(x: _Ctx, i: int):
    j = i - 1
    if x.bull[j] and x.long_body(j) and x.is_doji(i) \
            and _bbot(x, i) > x.c[j] and x.uptrend[i]:
        return Direction.BEARISH
    return None


@_rule("matching_low", 2)
def _matching_low(x: _Ctx, i: int):
    j = i - 1
    if x.bear[j] and x.long_body(j) and x.bear[i] \
            and abs(x.c[i] - x.c[j]) <= TWEEZER_TOL * max(abs(x.c[j]), 1e-12) \
            and x.downtrend[i]:
        return Direction.BULLISH
    return None


@_rule("homing_pigeon", 2)
def _homing_pigeon(x: _Ctx, i: int):
    j = i - 1
    if x.bear[j] and x.long_body(j) and x.bear[i] \
            and x.o[i] < x.o[j] and x.c[i] > x.c[j] and x.downtrend[i]:
        return Direction.BULLISH
    return None


@_rule("on_neck", 2)
def _on_neck(x: _Ctx, i: int):
    j = i - 1
    if x.bear[j] and x.long_body(j) and x.bull[i] and x.o[i] < x.l[j] \
            and abs(x.c[i] - x.l[j]) <= TWEEZER_TOL * max(abs(x.l[j]), 1e-12) \
            and x.downtrend[i]:
        return Direction.BEARISH
    return None


@_rule("in_neck", 2)
def _in_neck(x: _Ctx, i: int):
    j = i - 1
    pen = (x.c[i] - x.c[j]) / max(x.body[j], 1e-12)
    if x.bear[j] and x.long_body(j) and x.bull[i] and x.o[i] < x.l[j] \
            and 0.0 <= pen <= NECK_PEN and x.downtrend[i]:
        return Direction.BEARISH
    return None


@_rule("thrusting", 2)
def _thrusting(x: _Ctx, i: int):
    j = i - 1
    pen = (x.c[i] - x.c[j]) / max(x.body[j], 1e-12)
    if x.bear[j] and x.long_body(j) and x.bull[i] and x.o[i] < x.c[j] \
            and NECK_PEN < pen < PIERCE_MIN and x.downtrend[i]:
        return Direction.BEARISH
    return None


@_rule("bullish_separating_lines", 2)
def _bull_sep_lines(x: _Ctx, i: int):
    j = i - 1
    if x.bear[j] and x.bull[i] and x.long_body(i) \
            and abs(x.o[i] - x.o[j]) <= TWEEZER_TOL * max(abs(x.o[j]), 1e-12) \
            and x.lower[i] <= NEAR_EDGE * x.rng[i] and x.uptrend[i]:
        return Direction.BULLISH
    return None


@_rule("bearish_separating_lines", 2)
def _bear_sep_lines(x: _Ctx, i: int):
    j = i - 1
    if x.bull[j] and x.bear[i] and x.long_body(i) \
            and abs(x.o[i] - x.o[j]) <= TWEEZER_TOL * max(abs(x.o[j]), 1e-12) \
            and x.upper[i] <= NEAR_EDGE * x.rng[i] and x.downtrend[i]:
        return Direction.BEARISH
    return None


@_rule("bullish_kicking", 2)
def _bull_kicking(x: _Ctx, i: int):
    j = i - 1
    if x.bear[j] and x.bull[i] and x.long_body(j) and x.long_body(i) \
            and _marubozu_shape(x, j) and _marubozu_shape(x, i) and x.l[i] > x.h[j]:
        return Direction.BULLISH
    return None


@_rule("bearish_kicking", 2)
def _bear_kicking(x: _Ctx, i: int):
    j = i - 1
    if x.bull[j] and x.bear[i] and x.long_body(j) and x.long_body(i) \
            and _marubozu_shape(x, j) and _marubozu_shape(x, i) and x.h[i] < x.l[j]:
        return Direction.BEARISH
    return None


# ------------------------------------------------------------ three bars
@_rule("morning_star", 3)
def _morning_star(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    mid_a = (x.o[a] + x.c[a]) / 2
    if x.bear[a] and x.long_body(a) and x.short_body(b) \
            and max(x.o[b], x.c[b]) < x.c[a] \
            and x.bull[i] and x.c[i] > mid_a and x.downtrend[i - 1]:
        return Direction.BULLISH
    return None


@_rule("evening_star", 3)
def _evening_star(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    mid_a = (x.o[a] + x.c[a]) / 2
    if x.bull[a] and x.long_body(a) and x.short_body(b) \
            and min(x.o[b], x.c[b]) > x.c[a] \
            and x.bear[i] and x.c[i] < mid_a and x.uptrend[i - 1]:
        return Direction.BEARISH
    return None


@_rule("three_white_soldiers", 3)
def _soldiers(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    ok = all(x.bull[k] and x.long_body(k) and x.upper[k] <= TINY_SHADOW * x.rng[k] * 3
             for k in (a, b, i))
    if ok and x.c[b] > x.c[a] and x.c[i] > x.c[b] \
            and x.o[b] > x.o[a] and x.o[i] > x.o[b] \
            and x.o[b] < x.c[a] and x.o[i] < x.c[b]:
        return Direction.BULLISH
    return None


@_rule("three_black_crows", 3)
def _crows(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    ok = all(x.bear[k] and x.long_body(k) and x.lower[k] <= TINY_SHADOW * x.rng[k] * 3
             for k in (a, b, i))
    if ok and x.c[b] < x.c[a] and x.c[i] < x.c[b] \
            and x.o[b] < x.o[a] and x.o[i] < x.o[b] \
            and x.o[b] > x.c[a] and x.o[i] > x.c[b]:
        return Direction.BEARISH
    return None


@_rule("morning_doji_star", 3)
def _morning_doji_star(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    mid_a = (x.o[a] + x.c[a]) / 2
    if x.bear[a] and x.long_body(a) and x.is_doji(b) \
            and _btop(x, b) < x.c[a] \
            and x.bull[i] and x.c[i] > mid_a and x.downtrend[i - 1]:
        return Direction.BULLISH
    return None


@_rule("evening_doji_star", 3)
def _evening_doji_star(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    mid_a = (x.o[a] + x.c[a]) / 2
    if x.bull[a] and x.long_body(a) and x.is_doji(b) \
            and _bbot(x, b) > x.c[a] \
            and x.bear[i] and x.c[i] < mid_a and x.uptrend[i - 1]:
        return Direction.BEARISH
    return None


@_rule("bullish_abandoned_baby", 3)
def _bull_abandoned_baby(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    if x.bear[a] and x.long_body(a) and x.is_doji(b) \
            and x.h[b] < x.l[a] and x.bull[i] and x.l[i] > x.h[b] \
            and x.downtrend[i - 1]:
        return Direction.BULLISH
    return None


@_rule("bearish_abandoned_baby", 3)
def _bear_abandoned_baby(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    if x.bull[a] and x.long_body(a) and x.is_doji(b) \
            and x.l[b] > x.h[a] and x.bear[i] and x.h[i] < x.l[b] \
            and x.uptrend[i - 1]:
        return Direction.BEARISH
    return None


@_rule("three_inside_up", 3)
def _three_inside_up(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    if x.bear[a] and x.long_body(a) and x.bull[b] \
            and x.o[b] > x.c[a] and x.c[b] < x.o[a] \
            and x.bull[i] and x.c[i] > x.c[b] and x.c[i] > x.o[a] \
            and x.downtrend[i - 1]:
        return Direction.BULLISH
    return None


@_rule("three_inside_down", 3)
def _three_inside_down(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    if x.bull[a] and x.long_body(a) and x.bear[b] \
            and x.o[b] < x.c[a] and x.c[b] > x.o[a] \
            and x.bear[i] and x.c[i] < x.c[b] and x.c[i] < x.o[a] \
            and x.uptrend[i - 1]:
        return Direction.BEARISH
    return None


@_rule("three_outside_up", 3)
def _three_outside_up(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    if x.bear[a] and x.bull[b] and x.o[b] <= x.c[a] and x.c[b] >= x.o[a] \
            and x.body[b] > x.body[a] \
            and x.bull[i] and x.c[i] > x.c[b] and x.downtrend[i - 1]:
        return Direction.BULLISH
    return None


@_rule("three_outside_down", 3)
def _three_outside_down(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    if x.bull[a] and x.bear[b] and x.o[b] >= x.c[a] and x.c[b] <= x.o[a] \
            and x.body[b] > x.body[a] \
            and x.bear[i] and x.c[i] < x.c[b] and x.uptrend[i - 1]:
        return Direction.BEARISH
    return None


@_rule("bullish_tristar", 3)
def _bull_tristar(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    if all(x.is_doji(k) for k in (a, b, i)) \
            and _btop(x, b) < _bbot(x, a) and _btop(x, b) < _bbot(x, i) \
            and x.downtrend[a]:
        return Direction.BULLISH
    return None


@_rule("bearish_tristar", 3)
def _bear_tristar(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    if all(x.is_doji(k) for k in (a, b, i)) \
            and _bbot(x, b) > _btop(x, a) and _bbot(x, b) > _btop(x, i) \
            and x.uptrend[a]:
        return Direction.BEARISH
    return None


@_rule("upside_tasuki_gap", 3)
def _upside_tasuki(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    if x.bull[a] and x.bull[b] and _bbot(x, b) > _btop(x, a) \
            and x.bear[i] and x.o[b] < x.o[i] < x.c[b] \
            and _btop(x, a) < x.c[i] < _bbot(x, b) and x.uptrend[a]:
        return Direction.BULLISH
    return None


@_rule("downside_tasuki_gap", 3)
def _downside_tasuki(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    if x.bear[a] and x.bear[b] and _btop(x, b) < _bbot(x, a) \
            and x.bull[i] and x.c[b] < x.o[i] < x.o[b] \
            and _btop(x, b) < x.c[i] < _bbot(x, a) and x.downtrend[a]:
        return Direction.BEARISH
    return None


@_rule("stick_sandwich", 3)
def _stick_sandwich(x: _Ctx, i: int):
    a, b = i - 2, i - 1
    if x.bear[a] and x.bull[b] and x.l[b] > x.c[a] and x.bear[i] \
            and abs(x.c[i] - x.c[a]) <= TWEEZER_TOL * max(abs(x.c[a]), 1e-12) \
            and x.downtrend[a]:
        return Direction.BULLISH
    return None


# ------------------------------------------------------------- five bars
@_rule("rising_three_methods", 5)
def _rising_three(x: _Ctx, i: int):
    a = i - 4
    if x.bull[a] and x.long_body(a) and x.uptrend[a] \
            and all(x.short_body(k)
                    and _btop(x, k) <= x.h[a] and _bbot(x, k) >= x.l[a]
                    for k in (i - 3, i - 2, i - 1)) \
            and x.c[i - 1] < x.c[i - 3] \
            and x.bull[i] and x.long_body(i) and x.o[i] > x.c[i - 1] \
            and x.c[i] > x.c[a]:
        return Direction.BULLISH
    return None


@_rule("falling_three_methods", 5)
def _falling_three(x: _Ctx, i: int):
    a = i - 4
    if x.bear[a] and x.long_body(a) and x.downtrend[a] \
            and all(x.short_body(k)
                    and _btop(x, k) <= x.h[a] and _bbot(x, k) >= x.l[a]
                    for k in (i - 3, i - 2, i - 1)) \
            and x.c[i - 1] > x.c[i - 3] \
            and x.bear[i] and x.long_body(i) and x.o[i] < x.c[i - 1] \
            and x.c[i] < x.c[a]:
        return Direction.BEARISH
    return None


# ------------------------------------------------------------------ driver
def detect_candles(
    data: OHLCV,
    patterns: Iterable[str] | None = None,
) -> list[Detection]:
    """Run candlestick rules over the series; returns confirmed detections."""
    names = list(patterns) if patterns is not None else list(CANDLE_PATTERNS)
    unknown = [n for n in names if n not in CANDLE_PATTERNS]
    if unknown:
        raise KeyError(f"unknown candle patterns: {unknown}")
    x = _Ctx(data)
    out: list[Detection] = []
    n = len(data)
    for name in names:
        bars, fn = CANDLE_PATTERNS[name]
        for i in range(max(bars - 1, 1), n):
            d = fn(x, i)
            if d is not None:
                out.append(Detection(
                    pattern=name,
                    direction=d,
                    status=Status.CONFIRMED,
                    formed_at=i,
                    confirmed_at=i,
                    meta={"bars": bars},
                ))
    out.sort(key=lambda d: (d.confirmed_at, d.pattern))
    return out

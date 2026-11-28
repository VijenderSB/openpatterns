"""Chart pattern detection over confirmed swing points, with full lifecycle.

Every detector follows the same discipline:

1. A candidate exists only once its last defining pivot is **confirmed**
   (``Pivot.confirmed_at``) — that bar is the detection's ``formed_at``, and
   the detection starts life as ``FORMING``.
2. From ``formed_at`` onward, each later bar either **confirms** the pattern
   (close beyond its trigger level → ``confirmed_at``), **invalidates** it
   (price violates the geometry → ``invalidated_at``), or leaves it forming.
3. Nothing is ever back-dated: ``confirmed_at >= formed_at >= `` the last
   pivot's own confirmation bar.

Tolerances are explicit module constants; see README for the frozen spec.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .core import Detection, Direction, OHLCV, Status
from .swings import Pivot, rolling_pivots

__all__ = ["detect_chart_patterns", "CHART_PATTERNS"]

# ---------------------------------------------------------------- tolerances
EQ_TOL = 0.02        # double top/bottom: peaks/troughs equal within 2%
SHOULDER_TOL = 0.04  # H&S: shoulders equal within 4%
HEAD_MIN = 0.01      # H&S: head exceeds both shoulders by >= 1%
FLAT_SLOPE = 0.0008  # triangles: |slope| per bar / mean price below this = flat
TRI_MIN_PIVOTS = 3   # triangles: pivots per side to fit a line
MAX_WAIT = 60        # bars after formed_at before a forming pattern expires

POLE_MIN_MOVE = 0.08   # flags/pennants: pole leg must move >= 8% of its start price
POLE_MAX_BARS = 15     # flags/pennants: pole leg completes within this many bars
FLAG_MIN_PIVOTS = 2    # flags/pennants: consolidation pivots per side to fit a line
FLAG_MAX_BARS = 25     # flags/pennants: consolidation pivots lie within this many
                       # bars after the pole's end pivot
FLAG_MAX_SLOPE = 0.01  # flags/pennants: max |slope| per bar / mean price of either
                       # consolidation line ("mild" drift, not a new trend)
FLAG_PARALLEL_TOL = 0.003  # flags: channel lines parallel within this relative-slope gap
FLAG_MAX_WAIT = 20     # flags/pennants: tighter expiry than MAX_WAIT (short patterns)
WEDGE_MIN_PIVOTS = 3   # wedges: pivots per side to fit a line (as triangles)
WEDGE_MIN_CONVERGENCE = 0.0005  # wedges: lower-line slope must exceed upper-line
                                # slope by this (relative) so the lines converge

CHART_PATTERNS = [
    "double_top", "double_bottom",
    "head_and_shoulders", "inverse_head_and_shoulders",
    "ascending_triangle", "descending_triangle", "symmetrical_triangle",
    "bull_flag", "bear_flag",
    "bull_pennant", "bear_pennant",
    "rising_wedge", "falling_wedge",
]


def _resolve(
    data: OHLCV, start: int, trigger: float, invalid: float, bullish: bool,
    trigger_line=None, invalid_line=None, max_wait: int = MAX_WAIT,
    cross_kills: bool = False,
) -> tuple[Status, int | None, int | None]:
    """Walk bars from ``start``: breakout past trigger confirms, crossing the
    invalidation level kills. ``trigger_line`` / ``invalid_line`` (callables
    bar -> price) override the flat levels when given. ``cross_kills`` kills
    the pattern the bar its two lines meet (apex passed; converging patterns
    only). Expires after ``max_wait`` bars."""
    n = len(data)
    end = min(n, start + max_wait + 1)
    for i in range(start, end):
        t = trigger_line(i) if trigger_line is not None else trigger
        v = invalid_line(i) if invalid_line is not None else invalid
        if cross_kills:
            up, lo = (t, v) if bullish else (v, t)
            if lo >= up:  # apex passed without breakout
                return Status.INVALIDATED, None, i
        if bullish:
            if data.close[i] > t:
                return Status.CONFIRMED, i, None
            if data.close[i] < v:
                return Status.INVALIDATED, None, i
        else:
            if data.close[i] < t:
                return Status.CONFIRMED, i, None
            if data.close[i] > v:
                return Status.INVALIDATED, None, i
    if end < n:  # expired unresolved
        return Status.INVALIDATED, None, end - 1
    return Status.FORMING, None, None


def _double(data: OHLCV, pivots: list[Pivot], kind: str) -> list[Detection]:
    """double_top (kind='high') / double_bottom (kind='low')."""
    out: list[Detection] = []
    seq = pivots
    for k in range(len(seq) - 2):
        a, m, b = seq[k], seq[k + 1], seq[k + 2]
        if a.kind != kind or b.kind != kind or m.kind == kind:
            continue
        ref = max(abs(a.price), 1e-12)
        if abs(a.price - b.price) > EQ_TOL * ref:
            continue
        bullish = kind == "low"
        neckline = m.price
        formed_at = b.confirmed_at
        if formed_at >= len(data):
            continue
        extreme = min(a.price, b.price) if bullish else max(a.price, b.price)
        invalid = extreme * (1 - EQ_TOL) if bullish else extreme * (1 + EQ_TOL)
        status, conf, inv = _resolve(data, formed_at, neckline, invalid, bullish)
        height = abs(((a.price + b.price) / 2) - neckline)
        target = neckline + height if bullish else neckline - height
        out.append(Detection(
            pattern="double_bottom" if bullish else "double_top",
            direction=Direction.BULLISH if bullish else Direction.BEARISH,
            status=status, formed_at=formed_at,
            confirmed_at=conf, invalidated_at=inv,
            pivots=[(a.index, a.price), (m.index, m.price), (b.index, b.price)],
            levels={"neckline": neckline, "target": target},
        ))
    return out


def _hns(data: OHLCV, pivots: list[Pivot], inverse: bool) -> list[Detection]:
    """head_and_shoulders (tops, bearish) / inverse (bottoms, bullish)."""
    out: list[Detection] = []
    kind = "low" if inverse else "high"
    sgn = -1.0 if inverse else 1.0
    ext = [p for p in pivots if p.kind == kind]
    opp = [p for p in pivots if p.kind != kind]
    for k in range(len(ext) - 2):
        ls, hd, rs = ext[k], ext[k + 1], ext[k + 2]
        # head must exceed both shoulders (in pattern direction)
        if not (sgn * hd.price > sgn * ls.price * (1 + sgn * HEAD_MIN)
                and sgn * hd.price > sgn * rs.price * (1 + sgn * HEAD_MIN)):
            continue
        if abs(ls.price - rs.price) > SHOULDER_TOL * abs(ls.price):
            continue
        # neckline pivots: the opposite-kind pivots between ls-hd and hd-rs
        n1 = [p for p in opp if ls.index < p.index < hd.index]
        n2 = [p for p in opp if hd.index < p.index < rs.index]
        if not n1 or not n2:
            continue
        p1, p2 = n1[-1], n2[-1]
        if p2.index == p1.index:
            continue
        slope = (p2.price - p1.price) / (p2.index - p1.index)
        def neck(i: int, p1=p1, slope=slope) -> float:
            return p1.price + slope * (i - p1.index)
        formed_at = max(rs.confirmed_at, p2.confirmed_at)
        if formed_at >= len(data):
            continue
        bullish = inverse
        invalid = hd.price * (1 - HEAD_MIN) if inverse else hd.price * (1 + HEAD_MIN)
        status, conf, inv = _resolve(
            data, formed_at, 0.0, invalid, bullish, trigger_line=neck,
        )
        height = abs(hd.price - neck(hd.index))
        base = neck(rs.index)
        target = base + height if bullish else base - height
        out.append(Detection(
            pattern="inverse_head_and_shoulders" if inverse else "head_and_shoulders",
            direction=Direction.BULLISH if bullish else Direction.BEARISH,
            status=status, formed_at=formed_at,
            confirmed_at=conf, invalidated_at=inv,
            pivots=[(ls.index, ls.price), (p1.index, p1.price), (hd.index, hd.price),
                    (p2.index, p2.price), (rs.index, rs.price)],
            levels={"neckline_start": p1.price, "neckline_slope": slope, "target": target},
        ))
    return out


def _fit(points: list[Pivot]) -> tuple[float, float]:
    xs = np.array([p.index for p in points], dtype=float)
    ys = np.array([p.price for p in points], dtype=float)
    slope, intercept = np.polyfit(xs, ys, 1)
    return float(slope), float(intercept)


def _triangles(data: OHLCV, pivots: list[Pivot]) -> list[Detection]:
    out: list[Detection] = []
    highs = [p for p in pivots if p.kind == "high"]
    lows = [p for p in pivots if p.kind == "low"]
    if len(highs) < TRI_MIN_PIVOTS or len(lows) < TRI_MIN_PIVOTS:
        return out
    hs = highs[-TRI_MIN_PIVOTS:]
    ls = lows[-TRI_MIN_PIVOTS:]
    mean_px = float(np.mean(data.close))
    h_slope, h_int = _fit(hs)
    l_slope, l_int = _fit(ls)
    rel_h, rel_l = h_slope / mean_px, l_slope / mean_px
    flat_h, flat_l = abs(rel_h) <= FLAT_SLOPE, abs(rel_l) <= FLAT_SLOPE
    name = None
    if flat_h and rel_l > FLAT_SLOPE:
        name, bullish = "ascending_triangle", True
    elif flat_l and rel_h < -FLAT_SLOPE:
        name, bullish = "descending_triangle", False
    elif rel_h < -FLAT_SLOPE and rel_l > FLAT_SLOPE:
        # symmetrical: breakout side decides; treat as neutral until confirmed
        name, bullish = "symmetrical_triangle", None
    if name is None:
        return out
    formed_at = max(hs[-1].confirmed_at, ls[-1].confirmed_at)
    if formed_at >= len(data):
        return out
    def upper(i: int) -> float:
        return h_int + h_slope * i
    def lower(i: int) -> float:
        return l_int + l_slope * i
    n = len(data)
    end = min(n, formed_at + MAX_WAIT + 1)
    status: Status = Status.FORMING
    conf = inv = None
    direction = Direction.NEUTRAL
    for i in range(formed_at, end):
        up, lo = upper(i), lower(i)
        if lo >= up:  # apex passed without breakout
            status, inv = Status.INVALIDATED, i
            break
        if data.close[i] > up and bullish in (True, None):
            status, conf, direction = Status.CONFIRMED, i, Direction.BULLISH
            break
        if data.close[i] < lo and bullish in (False, None):
            status, conf, direction = Status.CONFIRMED, i, Direction.BEARISH
            break
        if bullish is True and data.close[i] < lo:
            status, inv = Status.INVALIDATED, i
            break
        if bullish is False and data.close[i] > up:
            status, inv = Status.INVALIDATED, i
            break
    else:
        if end < n:
            status, inv = Status.INVALIDATED, end - 1
    if status != Status.CONFIRMED:
        direction = (Direction.BULLISH if bullish is True
                     else Direction.BEARISH if bullish is False else Direction.NEUTRAL)
    out.append(Detection(
        pattern=name, direction=direction, status=status,
        formed_at=formed_at, confirmed_at=conf, invalidated_at=inv,
        pivots=[(p.index, p.price) for p in sorted(hs + ls, key=lambda p: p.index)],
        levels={"upper_slope": h_slope, "upper_intercept": h_int,
                "lower_slope": l_slope, "lower_intercept": l_int},
    ))
    return out


def _flags_pennants(data: OHLCV, pivots: list[Pivot]) -> list[Detection]:
    """bull_flag / bear_flag / bull_pennant / bear_pennant.

    A pole is an impulse leg between two **adjacent** opposite-kind pivots
    moving >= ``POLE_MIN_MOVE`` within <= ``POLE_MAX_BARS`` bars. The
    consolidation is fitted through the pivot highs/lows that follow the
    pole's end pivot (>= ``FLAG_MIN_PIVOTS`` per side, all within
    ``FLAG_MAX_BARS`` bars of it):

    - flag: two roughly parallel lines (relative-slope gap within
      ``FLAG_PARALLEL_TOL``) drifting mildly against the pole direction;
    - pennant: converging lines, upper falling and lower rising (a small
      symmetrical triangle after a pole).

    Confirms on a close breaking the consolidation in the pole direction;
    invalidates on a close through the opposite line, on the pennant's apex
    passing, or after ``FLAG_MAX_WAIT`` bars.
    """
    out: list[Detection] = []
    n = len(data)
    mean_px = float(np.mean(data.close))
    for k in range(len(pivots) - 1):
        a, b = pivots[k], pivots[k + 1]  # adjacent pivots: candidate pole leg
        if a.kind == b.kind:
            continue
        bullish = a.kind == "low"  # low -> high pole; else high -> low
        move = (b.price - a.price) / max(abs(a.price), 1e-12)
        if (move if bullish else -move) < POLE_MIN_MOVE:
            continue
        if b.index - a.index > POLE_MAX_BARS:
            continue
        cons = [p for p in pivots if b.index < p.index <= b.index + FLAG_MAX_BARS]
        hs = [p for p in cons if p.kind == "high"]
        ls = [p for p in cons if p.kind == "low"]
        if len(hs) < FLAG_MIN_PIVOTS or len(ls) < FLAG_MIN_PIVOTS:
            continue
        h_slope, h_int = _fit(hs)
        l_slope, l_int = _fit(ls)
        rel_h, rel_l = h_slope / mean_px, l_slope / mean_px
        if max(abs(rel_h), abs(rel_l)) > FLAG_MAX_SLOPE:
            continue
        name = None
        parallel = abs(rel_h - rel_l) <= FLAG_PARALLEL_TOL
        if bullish and rel_h <= 0 and rel_l <= 0 and parallel:
            name = "bull_flag"
        elif not bullish and rel_h >= 0 and rel_l >= 0 and parallel:
            name = "bear_flag"
        elif rel_h < -FLAT_SLOPE and rel_l > FLAT_SLOPE:
            name = "bull_pennant" if bullish else "bear_pennant"
        if name is None:
            continue
        formed_at = max(a.confirmed_at, b.confirmed_at,
                        *[p.confirmed_at for p in cons])
        if formed_at >= n:
            continue
        def upper(i: int, s=h_slope, c=h_int) -> float:
            return c + s * i
        def lower(i: int, s=l_slope, c=l_int) -> float:
            return c + s * i
        pennant = name.endswith("pennant")
        status, conf, inv = _resolve(
            data, formed_at, 0.0, 0.0, bullish,
            trigger_line=upper if bullish else lower,
            invalid_line=lower if bullish else upper,
            max_wait=FLAG_MAX_WAIT, cross_kills=pennant,
        )
        height = abs(b.price - a.price)  # measured move: the pole's height
        brk = upper(formed_at) if bullish else lower(formed_at)
        target = brk + height if bullish else brk - height
        pts = sorted([a, b] + cons, key=lambda p: p.index)
        out.append(Detection(
            pattern=name,
            direction=Direction.BULLISH if bullish else Direction.BEARISH,
            status=status, formed_at=formed_at,
            confirmed_at=conf, invalidated_at=inv,
            pivots=[(p.index, p.price) for p in pts],
            levels={"pole_start": a.price, "pole_end": b.price,
                    "upper_slope": h_slope, "upper_intercept": h_int,
                    "lower_slope": l_slope, "lower_intercept": l_int,
                    "target": target},
        ))
    return out


def _wedges(data: OHLCV, pivots: list[Pivot]) -> list[Detection]:
    """rising_wedge (both lines rising, bearish) / falling_wedge (both
    falling, bullish).

    As with triangles, lines are fitted through the last ``WEDGE_MIN_PIVOTS``
    pivot highs and lows. Both relative slopes must exceed ``FLAT_SLOPE`` in
    the same direction, and the lower line's slope must exceed the upper
    line's by ``WEDGE_MIN_CONVERGENCE`` (relative) so the lines converge.
    A rising wedge confirms on a close below the lower line; a falling wedge
    on a close above the upper line. A close through the opposite line, the
    apex passing, or ``MAX_WAIT`` bars elapsing invalidates.
    """
    out: list[Detection] = []
    highs = [p for p in pivots if p.kind == "high"]
    lows = [p for p in pivots if p.kind == "low"]
    if len(highs) < WEDGE_MIN_PIVOTS or len(lows) < WEDGE_MIN_PIVOTS:
        return out
    hs = highs[-WEDGE_MIN_PIVOTS:]
    ls = lows[-WEDGE_MIN_PIVOTS:]
    mean_px = float(np.mean(data.close))
    h_slope, h_int = _fit(hs)
    l_slope, l_int = _fit(ls)
    rel_h, rel_l = h_slope / mean_px, l_slope / mean_px
    if rel_l - rel_h < WEDGE_MIN_CONVERGENCE:
        return out
    if rel_h > FLAT_SLOPE and rel_l > FLAT_SLOPE:
        name, bullish = "rising_wedge", False
    elif rel_h < -FLAT_SLOPE and rel_l < -FLAT_SLOPE:
        name, bullish = "falling_wedge", True
    else:
        return out
    formed_at = max(hs[-1].confirmed_at, ls[-1].confirmed_at)
    if formed_at >= len(data):
        return out
    def upper(i: int) -> float:
        return h_int + h_slope * i
    def lower(i: int) -> float:
        return l_int + l_slope * i
    status, conf, inv = _resolve(
        data, formed_at, 0.0, 0.0, bullish,
        trigger_line=upper if bullish else lower,
        invalid_line=lower if bullish else upper,
        cross_kills=True,
    )
    out.append(Detection(
        pattern=name,
        direction=Direction.BULLISH if bullish else Direction.BEARISH,
        status=status, formed_at=formed_at,
        confirmed_at=conf, invalidated_at=inv,
        pivots=[(p.index, p.price) for p in sorted(hs + ls, key=lambda p: p.index)],
        levels={"upper_slope": h_slope, "upper_intercept": h_int,
                "lower_slope": l_slope, "lower_intercept": l_int},
    ))
    return out


def detect_chart_patterns(
    data: OHLCV,
    patterns: Iterable[str] | None = None,
    order: int = 5,
    pivots: list[Pivot] | None = None,
) -> list[Detection]:
    names = set(patterns) if patterns is not None else set(CHART_PATTERNS)
    unknown = names - set(CHART_PATTERNS)
    if unknown:
        raise KeyError(f"unknown chart patterns: {sorted(unknown)}")
    pv = pivots if pivots is not None else rolling_pivots(data, order=order)
    out: list[Detection] = []
    if {"double_top"} & names:
        out += [d for d in _double(data, pv, "high")]
    if {"double_bottom"} & names:
        out += [d for d in _double(data, pv, "low")]
    if "head_and_shoulders" in names:
        out += _hns(data, pv, inverse=False)
    if "inverse_head_and_shoulders" in names:
        out += _hns(data, pv, inverse=True)
    if names & {"ascending_triangle", "descending_triangle", "symmetrical_triangle"}:
        out += [d for d in _triangles(data, pv) if d.pattern in names]
    if names & {"bull_flag", "bear_flag", "bull_pennant", "bear_pennant"}:
        out += [d for d in _flags_pennants(data, pv) if d.pattern in names]
    if names & {"rising_wedge", "falling_wedge"}:
        out += [d for d in _wedges(data, pv) if d.pattern in names]
    out.sort(key=lambda d: d.formed_at)
    return out

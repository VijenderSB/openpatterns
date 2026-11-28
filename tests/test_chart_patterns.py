from openpatterns import Status, detect_chart_patterns, rolling_pivots, scan

from synthetic import bars_from_closes, path_closes


def test_double_top_confirms_on_neckline_break():
    closes = path_closes([(0, 80), (9, 100), (14, 90), (19, 99.5), (24, 88)])
    data = bars_from_closes(closes)
    dets = detect_chart_patterns(data, ["double_top"], order=3)
    assert len(dets) == 1
    d = dets[0]
    assert d.status is Status.CONFIRMED
    assert d.levels["neckline"] == data.low[14]  # the trough pivot's low
    # second peak pivot (bar 19) locks at 19+3=22; break must come after
    assert d.formed_at == 22
    assert d.confirmed_at is not None and d.confirmed_at >= d.formed_at
    assert data.close[d.confirmed_at] < d.levels["neckline"]


def test_double_bottom_still_forming_without_break():
    closes = path_closes([(0, 110), (9, 90), (14, 100), (19, 90.5), (26, 96)])
    data = bars_from_closes(closes)
    dets = detect_chart_patterns(data, ["double_bottom"], order=3)
    assert len(dets) == 1
    d = dets[0]
    assert d.status is Status.FORMING          # close never exceeded neckline 100
    assert d.confirmed_at is None and d.invalidated_at is None


def test_head_and_shoulders_confirms_below_neckline():
    closes = path_closes([
        (0, 90), (10, 100), (13, 95), (19, 110), (25, 96), (30, 100), (36, 92),
    ])
    data = bars_from_closes(closes)
    dets = detect_chart_patterns(data, ["head_and_shoulders"], order=3)
    assert len(dets) == 1
    d = dets[0]
    assert d.status is Status.CONFIRMED
    assert [i for i, _ in d.pivots] == [10, 13, 19, 25, 30]
    assert d.confirmed_at is not None and d.confirmed_at >= d.formed_at


def test_symmetrical_triangle_breakout():
    closes = path_closes([
        (0, 90), (5, 101), (10, 93), (15, 99.5), (20, 94.5), (25, 98),
        (28, 95.5), (32, 103),
    ])
    data = bars_from_closes(closes)
    dets = detect_chart_patterns(data, ["symmetrical_triangle"], order=2)
    assert len(dets) == 1
    d = dets[0]
    assert d.status is Status.CONFIRMED
    assert int(d.direction) == 1               # upside breakout


def test_bull_flag_confirms_on_channel_break():
    # pole 100 -> 115 in 8 bars (>= POLE_MIN_MOVE), then a parallel channel
    # drifting down (highs 114 -> 113, lows 112 -> 111 -> 110.5), then breakout
    closes = path_closes([
        (0, 105), (4, 100), (12, 115), (15, 112), (18, 114),
        (21, 111), (24, 113), (27, 110.5), (30, 111.5), (34, 120),
    ])
    data = bars_from_closes(closes)
    dets = detect_chart_patterns(data, ["bull_flag"], order=2)
    assert len(dets) == 1
    d = dets[0]
    assert d.status is Status.CONFIRMED
    assert int(d.direction) == 1
    # pole pivots: low at bar 4, high at bar 12 (pivot prices carry the pad)
    assert d.pivots[0] == (4, data.low[4])
    assert d.pivots[1] == (12, data.high[12])
    # last consolidation pivot (low at bar 27) locks at 27+2=29
    assert d.formed_at == 29
    assert d.confirmed_at == 31  # first close above the upper channel line
    up = d.levels["upper_intercept"] + d.levels["upper_slope"] * d.confirmed_at
    assert data.close[d.confirmed_at] > up


def test_bull_flag_invalidated_on_lower_channel_break():
    # same pole and channel, but price falls out of the channel instead
    closes = path_closes([
        (0, 105), (4, 100), (12, 115), (15, 112), (18, 114),
        (21, 111), (24, 113), (30, 104),
    ])
    data = bars_from_closes(closes)
    dets = detect_chart_patterns(data, ["bull_flag"], order=2)
    assert len(dets) == 1
    d = dets[0]
    assert d.status is Status.INVALIDATED
    assert d.confirmed_at is None
    # channel-high pivot at bar 24 locks at 26; that same bar's close (110.0)
    # is already through the lower channel line
    assert d.formed_at == 26
    assert d.invalidated_at == 26
    assert d.invalidated_at >= d.formed_at


def test_bull_pennant_confirms_in_pole_direction():
    # pole 100 -> 118, then converging lines: highs 116 -> 115 falling,
    # lows 110 -> 111 -> 112 rising; breaks out upward before the apex
    closes = path_closes([
        (0, 105), (4, 100), (12, 118), (15, 110), (18, 116),
        (21, 111), (24, 115), (27, 112), (32, 120),
    ])
    data = bars_from_closes(closes)
    dets = detect_chart_patterns(data, ["bull_pennant"], order=2)
    assert len(dets) == 1
    d = dets[0]
    assert d.status is Status.CONFIRMED
    assert int(d.direction) == 1
    assert d.confirmed_at is not None and d.confirmed_at >= d.formed_at


def test_falling_wedge_confirms_above_upper_line():
    # highs fall fast (100 -> 98 -> 96), lows fall slowly (92 -> 91 -> 90):
    # converging, both falling -> bullish; breaks above the upper line
    closes = path_closes([
        (0, 94), (3, 100), (6, 92), (9, 98), (12, 91),
        (15, 96), (18, 90), (21, 94), (24, 97),
    ])
    data = bars_from_closes(closes)
    dets = detect_chart_patterns(data, ["falling_wedge"], order=2)
    assert len(dets) == 1
    d = dets[0]
    assert d.status is Status.CONFIRMED
    assert int(d.direction) == 1
    assert [i for i, _ in d.pivots] == [3, 6, 9, 12, 15, 18]
    assert d.formed_at == 20  # last defining pivot (low at 18) locks at 18+2
    assert d.confirmed_at == 22
    up = d.levels["upper_intercept"] + d.levels["upper_slope"] * d.confirmed_at
    assert data.close[d.confirmed_at] > up


def test_no_lookahead_invariant():
    closes = path_closes([(0, 80), (9, 100), (14, 90), (19, 99.5), (24, 88), (30, 95)])
    data = bars_from_closes(closes)
    pivots = rolling_pivots(data, order=3)
    for p in pivots:
        assert p.confirmed_at >= p.index
    for d in scan(data, order=3):
        assert d.formed_at >= 0
        if d.confirmed_at is not None:
            assert d.confirmed_at >= d.formed_at
        if d.invalidated_at is not None:
            assert d.invalidated_at >= d.formed_at

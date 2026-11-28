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

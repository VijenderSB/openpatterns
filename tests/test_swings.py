from openpatterns import directional_change, rolling_pivots

from synthetic import bars_from_closes, path_closes


def test_rolling_pivots_confirm_lag():
    closes = path_closes([(0, 90), (10, 100), (20, 90), (30, 100)])
    data = bars_from_closes(closes)
    pivots = rolling_pivots(data, order=3)
    highs = [p for p in pivots if p.kind == "high"]
    lows = [p for p in pivots if p.kind == "low"]
    assert any(p.index == 10 for p in highs)
    assert any(p.index == 20 for p in lows)
    for p in pivots:
        assert p.confirmed_at == p.index + 3  # the no-repaint contract


def test_directional_change_confirms_after_reversal():
    closes = path_closes([(0, 100), (10, 120), (20, 100)])
    data = bars_from_closes(closes)
    pivots = directional_change(data, threshold=0.05)
    highs = [p for p in pivots if p.kind == "high"]
    assert highs, "expected the 120 top to be detected"
    top = highs[0]
    assert top.index == 10
    # confirmed only once price fell 5% below the top, never before
    assert top.confirmed_at > top.index
    assert data.low[top.confirmed_at] <= top.price * 0.95

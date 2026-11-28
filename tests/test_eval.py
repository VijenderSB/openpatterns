import numpy as np

from openpatterns import Detection, Direction, Status
from openpatterns.eval import collect_returns, merge_returns, summarize

from synthetic import bars_from_closes, path_closes


def _det(pattern, confirmed_at, direction):
    return Detection(
        pattern=pattern, direction=direction, status=Status.CONFIRMED,
        formed_at=confirmed_at, confirmed_at=confirmed_at,
    )


def test_signed_returns_and_hit_rate():
    closes = list(np.linspace(100, 120, 30))  # steady rise
    data = bars_from_closes(closes)
    dets = [
        _det("bullish_thing", 5, Direction.BULLISH),
        _det("bearish_thing", 5, Direction.BEARISH),
    ]
    ret = collect_returns(data, detections=dets, horizons=(10,))
    assert ret["bullish_thing"][10][0] > 0      # rise helps the bull signal
    assert ret["bearish_thing"][10][0] < 0      # and hurts the bear signal
    rows = summarize(ret)
    bull = next(r for r in rows if r["pattern"] == "bullish_thing")
    bear = next(r for r in rows if r["pattern"] == "bearish_thing")
    assert bull["hit_rate"] == 1.0 and bear["hit_rate"] == 0.0


def test_horizon_beyond_series_is_skipped_and_neutral_ignored():
    data = bars_from_closes(path_closes([(0, 100), (10, 110)]))
    dets = [
        _det("late", 8, Direction.BULLISH),       # 8 + 5 > last index 10
        _det("neutral", 2, Direction.NEUTRAL),
    ]
    ret = collect_returns(data, detections=dets, horizons=(5,))
    assert "late" not in ret and "neutral" not in ret


def test_merge_returns_pools_symbols():
    a = {"p": {5: [0.1]}}
    b = {"p": {5: [-0.2]}, "q": {5: [0.3]}}
    m = merge_returns(a, b)
    assert m["p"][5] == [0.1, -0.2] and m["q"][5] == [0.3]
    rows = summarize(m)
    p5 = next(r for r in rows if r["pattern"] == "p")
    assert p5["n"] == 2 and p5["hit_rate"] == 0.5

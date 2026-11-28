from openpatterns import Status, detect_candles

from synthetic import raw, red_ramp


def find(dets, name):
    return [d for d in dets if d.pattern == name]


def test_bullish_engulfing_in_downtrend():
    rows = red_ramp(101, 12)                      # closes 100 -> 89
    rows.append((89.0, 89.2, 88.4, 88.6))         # small red
    rows.append((88.4, 89.4, 88.2, 89.2))         # engulfs prior body
    dets = detect_candles(raw(rows), ["bullish_engulfing"])
    hits = find(dets, "bullish_engulfing")
    assert len(hits) == 1
    d = hits[0]
    assert d.status is Status.CONFIRMED
    assert d.formed_at == d.confirmed_at == 13    # born confirmed, no repaint


def test_hammer_requires_downtrend():
    rows = red_ramp(101, 10)                      # downtrend context
    rows.append((90.8, 91.02, 89.8, 91.0))        # long lower shadow, tiny upper
    dets = detect_candles(raw(rows))
    assert find(dets, "hammer"), "hammer should fire in a downtrend"
    assert not find(dets, "hanging_man"), "same shape must not fire without an uptrend"


def test_doji_not_dragonfly_or_gravestone():
    rows = [(100.0, 100.8, 99.4, 100.5), (100.5, 101.0, 99.8, 100.0)] * 5
    rows.append((100.0, 100.6, 99.4, 100.02))     # balanced doji
    dets = detect_candles(raw(rows), ["doji", "dragonfly_doji", "gravestone_doji"])
    assert find(dets, "doji")
    assert not find(dets, "dragonfly_doji")
    assert not find(dets, "gravestone_doji")


def test_morning_star():
    rows = red_ramp(101, 10)                      # closes 100 -> 91
    rows.append((92.0, 92.2, 89.8, 90.0))         # long red
    rows.append((89.5, 89.7, 89.1, 89.3))         # small star, gapped down
    rows.append((89.5, 91.7, 89.3, 91.5))         # green close above midpoint 91
    dets = detect_candles(raw(rows), ["morning_star"])
    hits = find(dets, "morning_star")
    assert len(hits) == 1
    assert hits[0].confirmed_at == 12


def test_unknown_pattern_raises():
    import pytest
    rows = red_ramp(101, 5)
    with pytest.raises(KeyError):
        detect_candles(raw(rows), ["not_a_pattern"])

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


def green_ramp(start, n, step=1.0):
    """n bullish bars with body ``step``, closing higher each bar."""
    rows = []
    close = start
    for _ in range(n):
        op = close
        close = close + step
        rows.append((op, close + 0.2, op - 0.2, close))
    return rows


def flat_context(n_pairs=5):
    """2*n_pairs bars with body 0.5 and no net trend (avg_body context)."""
    return [(100.0, 100.7, 99.8, 100.5), (100.5, 100.7, 99.8, 100.0)] * n_pairs


def test_bullish_harami_cross():
    rows = red_ramp(101, 12)                      # closes 100 -> 89
    rows.append((89.0, 89.2, 86.8, 87.0))         # long red
    rows.append((88.0, 88.3, 87.7, 88.02))        # doji inside prior body
    dets = detect_candles(raw(rows), ["bullish_harami_cross", "bullish_doji_star"])
    hits = find(dets, "bullish_harami_cross")
    assert len(hits) == 1
    d = hits[0]
    assert d.status is Status.CONFIRMED
    assert d.formed_at == d.confirmed_at == 13
    # doji did not gap below the prior close, so no doji star
    assert not find(dets, "bullish_doji_star")


def test_morning_doji_star():
    rows = red_ramp(101, 10)                      # closes 100 -> 91
    rows.append((92.0, 92.2, 89.8, 90.0))         # long red
    rows.append((89.3, 89.5, 89.1, 89.32))        # doji gapped below prior close
    rows.append((89.5, 91.7, 89.3, 91.5))         # green close above midpoint 91
    dets = detect_candles(raw(rows), ["morning_doji_star", "bullish_abandoned_baby"])
    hits = find(dets, "morning_doji_star")
    assert len(hits) == 1
    assert hits[0].status is Status.CONFIRMED
    assert hits[0].formed_at == hits[0].confirmed_at == 12
    # third bar's low (89.3) overlaps the doji's high (89.5): no abandoned baby
    assert not find(dets, "bullish_abandoned_baby")


def test_bullish_abandoned_baby():
    rows = red_ramp(101, 10)                      # closes 100 -> 91
    rows.append((92.0, 92.2, 89.8, 90.0))         # long red, low 89.8
    rows.append((89.3, 89.5, 89.1, 89.32))        # doji, high 89.5 < 89.8 (full gap)
    rows.append((89.7, 91.7, 89.6, 91.5))         # green, low 89.6 > 89.5 (gap up)
    dets = detect_candles(raw(rows), ["bullish_abandoned_baby"])
    hits = find(dets, "bullish_abandoned_baby")
    assert len(hits) == 1
    assert hits[0].status is Status.CONFIRMED
    assert hits[0].formed_at == hits[0].confirmed_at == 12


def test_three_inside_up():
    rows = red_ramp(101, 12)                      # closes 100 -> 89
    rows.append((89.0, 89.2, 86.8, 87.0))         # long red
    rows.append((87.5, 88.6, 87.3, 88.5))         # green inside prior body (harami)
    rows.append((88.5, 89.8, 88.3, 89.6))         # green close above first open 89
    dets = detect_candles(raw(rows), ["three_inside_up"])
    hits = find(dets, "three_inside_up")
    assert len(hits) == 1
    assert hits[0].status is Status.CONFIRMED
    assert hits[0].formed_at == hits[0].confirmed_at == 14


def test_three_outside_down():
    rows = green_ramp(100, 12)                    # closes 101 -> 112
    rows.append((112.0, 112.4, 111.8, 112.3))     # small green
    rows.append((112.4, 112.6, 111.5, 111.7))     # red engulfs prior body
    rows.append((111.5, 111.6, 110.9, 111.0))     # red close below engulfing close
    dets = detect_candles(raw(rows), ["three_outside_down"])
    hits = find(dets, "three_outside_down")
    assert len(hits) == 1
    assert hits[0].status is Status.CONFIRMED
    assert hits[0].formed_at == hits[0].confirmed_at == 14


def test_rising_three_methods():
    rows = green_ramp(100, 10)                    # closes 101 -> 110
    rows.append((110.0, 112.6, 109.9, 112.5))     # long green
    rows.append((112.2, 112.4, 111.6, 111.8))     # three small pullback bars
    rows.append((111.8, 112.0, 111.2, 111.4))     # ... bodies inside first range
    rows.append((111.4, 111.6, 110.8, 111.0))
    rows.append((111.2, 113.4, 111.1, 113.2))     # long green above first close
    dets = detect_candles(raw(rows), ["rising_three_methods"])
    hits = find(dets, "rising_three_methods")
    assert len(hits) == 1
    assert hits[0].status is Status.CONFIRMED
    assert hits[0].formed_at == hits[0].confirmed_at == 14


def test_upside_tasuki_gap():
    rows = green_ramp(100, 10)                    # closes 101 -> 110
    rows.append((110.0, 111.2, 109.8, 111.0))     # green
    rows.append((111.5, 112.7, 111.4, 112.5))     # green, body gaps above 111.0
    rows.append((112.0, 112.1, 111.1, 111.2))     # red into the gap, gap not closed
    dets = detect_candles(raw(rows), ["upside_tasuki_gap"])
    hits = find(dets, "upside_tasuki_gap")
    assert len(hits) == 1
    assert hits[0].status is Status.CONFIRMED
    assert hits[0].formed_at == hits[0].confirmed_at == 12


def test_bullish_kicking():
    rows = flat_context()                         # 10 bars, avg body 0.5
    rows.append((100.0, 100.0, 99.0, 99.0))       # red marubozu
    rows.append((100.5, 101.5, 100.5, 101.5))     # green marubozu, full gap up
    dets = detect_candles(raw(rows), ["bullish_kicking", "bearish_kicking"])
    hits = find(dets, "bullish_kicking")
    assert len(hits) == 1
    assert hits[0].status is Status.CONFIRMED
    assert hits[0].formed_at == hits[0].confirmed_at == 11
    assert not find(dets, "bearish_kicking")


def test_on_neck_in_neck_thrusting_are_disjoint():
    base = red_ramp(101, 12)                      # closes 100 -> 89
    base.append((89.0, 89.2, 86.8, 87.0))         # long red: close 87, low 86.8
    names = ["on_neck", "in_neck", "thrusting"]

    on = base + [(86.2, 86.9, 86.0, 86.8)]        # closes at prior low
    dets = detect_candles(raw(on), names)
    assert [d.pattern for d in dets] == ["on_neck"]
    assert dets[0].formed_at == dets[0].confirmed_at == 13
    assert dets[0].status is Status.CONFIRMED

    inn = base + [(86.2, 87.3, 86.0, 87.2)]       # closes just inside prior body
    dets = detect_candles(raw(inn), names)
    assert [d.pattern for d in dets] == ["in_neck"]
    assert dets[0].formed_at == dets[0].confirmed_at == 13

    thr = base + [(86.2, 87.9, 86.0, 87.8)]       # well into body, below midpoint
    dets = detect_candles(raw(thr), names)
    assert [d.pattern for d in dets] == ["thrusting"]
    assert dets[0].formed_at == dets[0].confirmed_at == 13


def test_matching_low_vs_homing_pigeon():
    base = red_ramp(101, 12)                      # closes 100 -> 89
    base.append((89.0, 89.2, 86.8, 87.0))         # long red
    names = ["matching_low", "homing_pigeon"]

    ml = base + [(88.0, 88.1, 86.9, 87.0)]        # red, same close
    dets = detect_candles(raw(ml), names)
    assert [d.pattern for d in dets] == ["matching_low"]
    assert dets[0].formed_at == dets[0].confirmed_at == 13
    assert dets[0].status is Status.CONFIRMED

    hp = base + [(88.5, 88.6, 87.6, 87.8)]        # red body inside prior body
    dets = detect_candles(raw(hp), names)
    assert [d.pattern for d in dets] == ["homing_pigeon"]
    assert dets[0].formed_at == dets[0].confirmed_at == 13


def test_bullish_belt_hold():
    rows = red_ramp(101, 10)                      # closes 100 -> 91
    rows.append((90.0, 92.2, 90.0, 92.0))         # long green opening at its low
    dets = detect_candles(raw(rows), ["bullish_belt_hold"])
    hits = find(dets, "bullish_belt_hold")
    assert len(hits) == 1
    assert hits[0].status is Status.CONFIRMED
    assert hits[0].formed_at == hits[0].confirmed_at == 10


def test_long_legged_doji_and_rickshaw_man():
    rows = flat_context()                         # 10 bars, avg body 0.5
    rows.append((100.0, 101.0, 99.0, 100.02))     # wide doji, body centered
    dets = detect_candles(raw(rows), ["long_legged_doji", "rickshaw_man"])
    ll = find(dets, "long_legged_doji")
    rm = find(dets, "rickshaw_man")
    assert len(ll) == 1 and len(rm) == 1
    assert ll[0].formed_at == ll[0].confirmed_at == 10
    assert rm[0].formed_at == rm[0].confirmed_at == 10
    assert ll[0].status is Status.CONFIRMED

import asyncio

import pytest

pytest.importorskip("mcp")

from openpatterns.mcp_server import app, detect, detect_csv, list_patterns  # noqa: E402

from synthetic import bars_from_closes, path_closes  # noqa: E402


def _double_top_bars():
    closes = path_closes([(0, 80), (9, 100), (14, 90), (19, 99.5), (24, 88)])
    data = bars_from_closes(closes)
    return [
        {"open": float(data.open[i]), "high": float(data.high[i]),
         "low": float(data.low[i]), "close": float(data.close[i])}
        for i in range(len(data))
    ]


def test_tools_registered():
    names = sorted(t.name for t in asyncio.run(app.list_tools()))
    assert names == ["detect", "detect_csv", "list_patterns"]


def test_list_patterns_counts():
    p = list_patterns()
    assert len(p["candles"]) >= 55 and len(p["chart"]) >= 13


def test_detect_finds_double_top_with_lifecycle_fields():
    out = detect(_double_top_bars(), patterns=["double_top"], order=3)
    assert len(out) == 1
    d = out[0]
    assert d["pattern"] == "double_top" and d["status"] == "confirmed"
    assert d["confirmed_at"] >= d["formed_at"]
    assert "neckline" in d["levels"]


def test_detect_csv_matches_detect():
    bars = _double_top_bars()
    csv_text = "open,high,low,close\n" + "\n".join(
        f"{b['open']},{b['high']},{b['low']},{b['close']}" for b in bars
    )
    a = detect(bars, patterns=["double_top"], order=3)
    b = detect_csv(csv_text, patterns=["double_top"], order=3)
    assert a == b

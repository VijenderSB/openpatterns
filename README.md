# openpatterns

[![PyPI](https://img.shields.io/pypi/v/openpatterns)](https://pypi.org/project/openpatterns/)
[![CI](https://github.com/VijenderSB/openpatterns/actions/workflows/ci.yml/badge.svg)](https://github.com/VijenderSB/openpatterns/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**Candlestick and chart pattern detection with no-repaint semantics.** Apache-2.0.

```
pip install openpatterns
```

Most pattern detectors repaint: a zigzag pivot isn't knowable until price has already moved away from it, so patterns appear in history that were never tradable in real time — and backtests built on them are fiction. `openpatterns` makes the lifecycle explicit on every detection:

- `formed_at` — the bar where the pattern's geometry was complete (may still repaint at this point)
- `confirmed_at` — the **first bar where the detection was locked using no future data**: all pivots confirmed and, for breakout patterns, the trigger level crossed. Key alerts and backtests off this.
- `invalidated_at` — the bar where a forming pattern died (geometry violated or expired)

Status is `forming → confirmed | invalidated`. Candlestick patterns evaluate on completed bars only, so they are born confirmed and never repaint.

## Install

```
pip install -e .            # library (numpy only)
pip install -e .[mcp]       # + MCP server
pip install -e .[dev]       # + pytest
```

## Quickstart

```python
from openpatterns import OHLCV, scan

data = OHLCV(open=o, high=h, low=l, close=c)   # arrays/lists, oldest first
for d in scan(data):
    print(d.pattern, d.status.value, d.formed_at, d.confirmed_at, d.levels)
```

`OHLCV.from_dataframe(df)` and `OHLCV.from_records([{...}])` are also provided.

## MCP server

Agents bring their own bars — the engine never touches market data, so there is no market-data redistribution licensing surface.

```
pip install -e .[mcp]
openpatterns-mcp          # or: python -m openpatterns.mcp_server
```

Tools: `list_patterns`, `detect(bars, patterns?, order?)`, `detect_csv(csv_text, ...)`. Works with the `mcp` SDK v1 (FastMCP) and v2 (MCPServer).

Claude Desktop / Claude Code config snippet:

```json
{
  "mcpServers": {
    "openpatterns": {
      "command": "openpatterns-mcp"
    }
  }
}
```

## Patterns

**Candlesticks (55):** the doji family (doji, dragonfly, gravestone, long_legged, rickshaw_man, tristar ×2, doji_star ×2, morning/evening_doji_star, harami_cross ×2, abandoned_baby ×2), hammer family (hammer, inverted_hammer, hanging_man, shooting_star), body patterns (marubozu, closing_marubozu, spinning_top, high_wave, belt_hold ×2, kicking ×2), two-bar reversals (engulfing ×2, harami ×2, piercing_line, dark_cloud_cover, tweezer top/bottom, matching_low, homing_pigeon, on_neck, in_neck, thrusting, separating_lines ×2), and multi-bar structures (morning/evening_star, three_white_soldiers, three_black_crows, three_inside/outside up & down, upside/downside_tasuki_gap, stick_sandwich, rising/falling_three_methods). Run `openpatterns.available_patterns()` for the exact registry keys.

**Chart patterns (13):** double_top, double_bottom, head_and_shoulders, inverse_head_and_shoulders, ascending_triangle, descending_triangle, symmetrical_triangle, bull_flag, bear_flag, bull_pennant, bear_pennant, rising_wedge, falling_wedge.

**Hit rates:** [HITRATES.md](HITRATES.md) publishes per-pattern historical hit rates on real crypto OHLCV, regenerated with `scripts/hitrates.py` (entries at each signal's `confirmed_at` close — no lookahead; descriptive statistics, not advice).

## The frozen rule spec

All thresholds are named constants, part of the public contract (changing them is a breaking change):

| Constant | Value | Meaning |
|---|---|---|
| `AVG_LEN` | 14 | trailing bars for the average-body yardstick (current bar excluded) |
| `TREND_LEN` | 7 | prior-trend context: close[i-1] vs close[i-1-7] |
| `LONG_BODY` | 1.3 | long body ≥ 1.3 × avg body |
| `SHORT_BODY` | 0.5 | short body ≤ 0.5 × avg body |
| `DOJI_BODY` | 0.10 | doji body ≤ 10% of bar range |
| `LONG_SHADOW` | 2.0 | long shadow ≥ 2 × body |
| `TINY_SHADOW` | 0.10 | tiny shadow ≤ 10% of range |
| `EQ_TOL` | 0.02 | double top/bottom peak equality (2%) |
| `SHOULDER_TOL` | 0.04 | H&S shoulder equality (4%) |
| `HEAD_MIN` | 0.01 | head must exceed shoulders by ≥ 1% |
| `FLAT_SLOPE` | 0.0008 | triangle flat-line threshold (slope/bar ÷ mean price) |
| `MAX_WAIT` | 60 | bars a forming pattern may wait for its breakout |

Swing points come from `rolling_pivots(data, order)` — a pivot at bar *i* is only knowable at bar *i + order*, and that is exactly its `confirmed_at` — or from `directional_change(data, threshold)`, where the pivot confirms the bar the opposite move exceeds the threshold.

## Design notes

- Rule-based by intent: rules return the pivots, necklines, and trendlines they matched (explainability is a feature); ML belongs later as an optional false-positive filter, not as the detector.
- Clean-room: the chart-pattern rules are implemented from public verbal definitions (Bulkowski; Lo–Mamaysky–Wang's extremum-sequence framing). No code was taken from non-permissive projects.
- Candlestick semantics are our own frozen spec; they are inspired by the public TA-Lib (BSD) behavior but do not copy its code.

## Roadmap

- More chart patterns: rounding, cup-and-handle; trendline & support/resistance detection
- Streaming/incremental detection via directional-change pivots
- Hit-rate tables on equities (EOD) alongside crypto
- Confidence scoring and liquidity filters for scanning

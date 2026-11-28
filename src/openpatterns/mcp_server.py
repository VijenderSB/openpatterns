"""MCP server exposing openpatterns over caller-supplied OHLCV.

The server never fetches market data: the agent brings its own bars, which
keeps the engine entirely outside market-data redistribution licensing.

Run (requires the ``mcp`` extra: ``pip install openpatterns[mcp]``):

    python -m openpatterns.mcp_server
"""

from __future__ import annotations

import json
from typing import Any

from .core import OHLCV
from .scan import available_patterns, scan

try:
    from mcp.server.mcpserver import MCPServer as _Server  # mcp >= 2
except ImportError:  # pragma: no cover
    try:
        from mcp.server.fastmcp import FastMCP as _Server  # mcp 1.x
    except ImportError as e:
        raise SystemExit(
            "The MCP server needs the 'mcp' package: pip install openpatterns[mcp]"
        ) from e

app = _Server(
    "openpatterns",
    instructions=(
        "Candlestick and chart pattern detection on OHLCV bars you supply. "
        "Detections carry no-repaint lifecycle fields: formed_at, confirmed_at "
        "(first bar the pattern was locked with no future data), invalidated_at. "
        "Use confirmed_at for alerts and backtests."
    ),
)


@app.tool()
def list_patterns() -> dict[str, list[str]]:
    """List every supported candlestick and chart pattern name."""
    return available_patterns()


@app.tool()
def detect(
    bars: list[dict[str, Any]],
    patterns: list[str] | None = None,
    order: int = 5,
) -> list[dict[str, Any]]:
    """Detect patterns on OHLCV bars.

    bars: list of {open, high, low, close[, volume, timestamp]} dicts
    (keys o/h/l/c/v/t also accepted), oldest first, completed bars only.
    patterns: optional subset of names from list_patterns.
    order: swing-point window for chart patterns (bars on each side).
    """
    data = OHLCV.from_records(bars)
    return [d.to_dict() for d in scan(data, patterns, order=order)]


@app.tool()
def detect_csv(
    csv_text: str,
    patterns: list[str] | None = None,
    order: int = 5,
) -> list[dict[str, Any]]:
    """Same as detect, but takes CSV text with an open,high,low,close header."""
    import csv as _csv
    import io
    rows = list(_csv.DictReader(io.StringIO(csv_text)))
    if not rows:
        raise ValueError("empty CSV")
    records = [{k.strip().lower(): v for k, v in r.items()} for r in rows]
    for r in records:
        for k in ("open", "high", "low", "close", "o", "h", "l", "c"):
            if k in r and r[k] not in (None, ""):
                r[k] = float(r[k])
    data = OHLCV.from_records(records)
    return [d.to_dict() for d in scan(data, patterns, order=order)]


def main() -> None:
    app.run()


if __name__ == "__main__":
    main()

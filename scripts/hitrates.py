#!/usr/bin/env python3
"""Generate HITRATES.md: per-pattern historical hit rates on real crypto OHLCV.

Data is fetched at run time from Binance's public klines endpoint (stdlib
urllib, no key) and is NOT committed to the repo; only the derived statistics
are published. Run from the repo root:

    .venv/bin/python scripts/hitrates.py
"""

from __future__ import annotations

import datetime as dt
import json
import ssl
import sys
import urllib.request
from pathlib import Path

try:  # some Pythons lack a usable default CA bundle
    import certifi
    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    _SSL_CTX = ssl.create_default_context()

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openpatterns import OHLCV, __version__, scan  # noqa: E402
from openpatterns.eval import collect_returns, merge_returns, summarize  # noqa: E402

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT"]
INTERVALS = {"1d": "daily", "4h": "4-hour"}
LIMIT = 1000
HORIZONS = (5, 10, 20)
ORDER = 5


def fetch(symbol: str, interval: str) -> OHLCV:
    url = (f"https://api.binance.com/api/v3/klines?symbol={symbol}"
           f"&interval={interval}&limit={LIMIT}")
    req = urllib.request.Request(url, headers={"User-Agent": "openpatterns-hitrates"})
    with urllib.request.urlopen(req, timeout=30, context=_SSL_CTX) as r:
        rows = json.load(r)
    return OHLCV(
        open=[float(x[1]) for x in rows],
        high=[float(x[2]) for x in rows],
        low=[float(x[3]) for x in rows],
        close=[float(x[4]) for x in rows],
        volume=[float(x[5]) for x in rows],
        timestamp=[int(x[0]) for x in rows],
    )


def main() -> None:
    today = dt.date.today().isoformat()
    sections: list[str] = []
    for interval, label in INTERVALS.items():
        parts = []
        used = []
        for sym in SYMBOLS:
            try:
                data = fetch(sym, interval)
            except Exception as e:  # network/geo failures: skip, report
                print(f"skip {sym} {interval}: {e}", file=sys.stderr)
                continue
            parts.append(collect_returns(data, horizons=HORIZONS, order=ORDER))
            used.append(sym)
        rows = summarize(merge_returns(*parts))
        lines = [
            f"## {label} bars ({interval})",
            "",
            f"Symbols pooled: {', '.join(used)} — last {LIMIT} bars each as of {today}.",
            "",
            "| pattern | H (bars) | n | hit rate | mean move | median move |",
            "|---|---|---|---|---|---|",
        ]
        for r in rows:
            lines.append(
                f"| {r['pattern']} | {r['horizon']} | {r['n']} "
                f"| {r['hit_rate']:.0%} | {r['mean_return']:+.2%} "
                f"| {r['median_return']:+.2%} |"
            )
        sections.append("\n".join(lines))

    doc = f"""# Historical hit rates — openpatterns v{__version__}

Generated {today} by `scripts/hitrates.py`. **Descriptive statistics, not a
backtest and not investment advice**: entries are the close of each signal's
`confirmed_at` bar (first bar the signal was knowable — no lookahead), the
"move" is the signed raw close-to-close change over the horizon in the
pattern's direction, with no costs, slippage, sizing, or overlap handling.
A hit rate near 50% means the pattern alone carried little directional edge
on this sample. Neutral-direction patterns (doji, spinning_top, ...) are not
scored. Raw exchange data is fetched at run time and not redistributed here.

{chr(10).join(sections)}
"""
    out = Path(__file__).resolve().parents[1] / "HITRATES.md"
    out.write_text(doc)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

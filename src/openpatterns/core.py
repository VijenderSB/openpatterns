"""Core types: OHLCV container and the Detection lifecycle.

The central contract of this library is repaint-safety. Every detection
carries explicit lifecycle indices:

- ``formed_at``: the bar index at which the pattern's geometry was complete
  (last defining bar or pivot in place). At this bar the pattern may still
  repaint: a pivot is not knowable until later bars rule out a higher high /
  lower low.
- ``confirmed_at``: the first bar index at which the detection was fully
  locked using **no future data** — all defining pivots confirmed and, for
  breakout patterns, the trigger level crossed. Alerts and backtests must key
  off this index.
- ``invalidated_at``: the bar at which a forming pattern stopped being valid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

import numpy as np

__all__ = ["Status", "Direction", "Detection", "OHLCV"]


class Status(str, Enum):
    FORMING = "forming"
    CONFIRMED = "confirmed"
    INVALIDATED = "invalidated"


class Direction(int, Enum):
    BULLISH = 1
    BEARISH = -1
    NEUTRAL = 0


@dataclass
class Detection:
    """One pattern instance found on a series."""

    pattern: str
    direction: Direction
    status: Status
    formed_at: int
    confirmed_at: int | None = None
    invalidated_at: int | None = None
    # (bar_index, price) of each defining pivot, oldest first
    pivots: list[tuple[int, float]] = field(default_factory=list)
    # named price levels: e.g. "neckline", "breakout", "target"
    levels: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pattern": self.pattern,
            "direction": int(self.direction),
            "status": self.status.value,
            "formed_at": self.formed_at,
            "confirmed_at": self.confirmed_at,
            "invalidated_at": self.invalidated_at,
            "pivots": [[int(i), float(p)] for i, p in self.pivots],
            "levels": {k: float(v) for k, v in self.levels.items()},
            "meta": self.meta,
        }


class OHLCV:
    """Column-oriented OHLCV container over numpy arrays.

    Accepts any sequences; validates lengths and OHLC sanity. ``volume``
    and ``timestamp`` are optional.
    """

    def __init__(
        self,
        open: Sequence[float],
        high: Sequence[float],
        low: Sequence[float],
        close: Sequence[float],
        volume: Sequence[float] | None = None,
        timestamp: Sequence[Any] | None = None,
    ) -> None:
        self.open = np.asarray(open, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
        self.low = np.asarray(low, dtype=np.float64)
        self.close = np.asarray(close, dtype=np.float64)
        n = len(self.open)
        if not (len(self.high) == len(self.low) == len(self.close) == n):
            raise ValueError("open/high/low/close must have equal length")
        if n == 0:
            raise ValueError("empty series")
        if volume is not None:
            self.volume = np.asarray(volume, dtype=np.float64)
            if len(self.volume) != n:
                raise ValueError("volume length mismatch")
        else:
            self.volume = None
        self.timestamp = list(timestamp) if timestamp is not None else None
        if self.timestamp is not None and len(self.timestamp) != n:
            raise ValueError("timestamp length mismatch")
        bad = (self.high < self.low) | (self.high < np.maximum(self.open, self.close)) | (
            self.low > np.minimum(self.open, self.close)
        )
        if bool(bad.any()):
            raise ValueError(f"invalid OHLC rows at indices {np.flatnonzero(bad)[:10].tolist()}")

    def __len__(self) -> int:
        return len(self.open)

    @classmethod
    def from_dataframe(cls, df: Any) -> "OHLCV":
        cols = {c.lower(): c for c in df.columns}
        def col(name: str):
            return df[cols[name]].to_numpy() if name in cols else None
        ts = None
        if "timestamp" in cols:
            ts = list(df[cols["timestamp"]])
        elif df.index is not None:
            ts = list(df.index)
        return cls(
            open=col("open"), high=col("high"), low=col("low"), close=col("close"),
            volume=col("volume"), timestamp=ts,
        )

    @classmethod
    def from_records(cls, records: Sequence[dict[str, Any]]) -> "OHLCV":
        def pick(r: dict[str, Any], *names: str):
            for n in names:
                if n in r:
                    return r[n]
            raise KeyError(names[0])
        return cls(
            open=[pick(r, "open", "o") for r in records],
            high=[pick(r, "high", "h") for r in records],
            low=[pick(r, "low", "l") for r in records],
            close=[pick(r, "close", "c") for r in records],
            volume=[r.get("volume", r.get("v")) for r in records]
            if all(("volume" in r or "v" in r) for r in records) else None,
            timestamp=[r.get("timestamp", r.get("t")) for r in records]
            if all(("timestamp" in r or "t" in r) for r in records) else None,
        )

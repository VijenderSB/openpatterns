"""openpatterns: candlestick & chart pattern detection with no-repaint semantics."""

from .core import Detection, Direction, OHLCV, Status
from .swings import Pivot, directional_change, rolling_pivots
from .candles import CANDLE_PATTERNS, detect_candles
from .chart_patterns import CHART_PATTERNS, detect_chart_patterns
from .scan import available_patterns, scan

__version__ = "0.1.1"

__all__ = [
    "OHLCV", "Detection", "Direction", "Status", "Pivot",
    "rolling_pivots", "directional_change",
    "detect_candles", "detect_chart_patterns", "scan",
    "available_patterns", "CANDLE_PATTERNS", "CHART_PATTERNS",
]

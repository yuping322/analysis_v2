"""
StateRouter — 四状态市场路由器。

基于宽度(Breadth)+情绪(Sentiment)+估值(Valuation)+RSRS趋势的四态状态机，
输出各状态下的股/债/动量/现金配置比例。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from .sentiment_gate import SentimentGate

logger = logging.getLogger(__name__)

PROJ = Path(__file__).resolve().parent.parent.parent
DAILY_DIR = PROJ / "data_cache" / "market_data" / "daily" / "stock_daily"


@dataclass
class RouterState:
    name: str
    equity_pct: float
    bond_pct: float
    momentum_pct: float
    cash_pct: float
    description: str
    signals: dict[str, Any] = field(default_factory=dict)


_STATE_CONFIG: dict[str, dict[str, float]] = {
    "close": {
        "equity_pct": 0.30,
        "bond_pct": 0.30,
        "momentum_pct": 0.10,
        "cash_pct": 0.30,
    },
    "defense": {
        "equity_pct": 0.35,
        "bond_pct": 0.25,
        "momentum_pct": 0.20,
        "cash_pct": 0.20,
    },
    "normal": {
        "equity_pct": 0.40,
        "bond_pct": 0.20,
        "momentum_pct": 0.30,
        "cash_pct": 0.10,
    },
    "attack": {
        "equity_pct": 0.15,
        "bond_pct": 0.40,
        "momentum_pct": 0.05,
        "cash_pct": 0.40,
    },
}

_STATE_DESCRIPTIONS: dict[str, str] = {
    "close": "底部试探 — 宽基<15%, 情绪冰点, 防御为主",
    "defense": "震荡轮动 — 宽基15-35%, 情绪回升, 均衡配置",
    "normal": "趋势进攻 — 宽基35-50%, 情绪活跃, 权益加仓",
    "attack": "高估防守 — 宽基>70%(过热), 降低权益敞口",
}


class StateRouter:
    """四状态市场路由器。

    输入信号：
        breadth:   % 个股站上MA20 (0-100)
        zt_count:  涨停家数
        fed_index:  FED模型 = 1/PE - 10Y国债收益率
        rsrs_trend: RSRS斜率信号 (-1,0,1)

    状态转移表：
        | State  | Breadth | Sentiment | Equity | Bond | Momentum | Cash |
        |--------|---------|-----------|--------|------|----------|------|
        | close  | <15%    | <30       | 30%    | 30%  | 10%      | 30%  |
        | defense| 15-35%  | 30-80     | 35%    | 25%  | 20%      | 20%  |
        | normal | 35-50%  | 50-80     | 40%    | 20%  | 30%      | 10%  |
        | attack | >70%    | any       | 15%    | 40%  | 5%       | 40%  |
    """

    def __init__(self, sentiment_mode: str = "standard"):
        self._sentiment_gate = SentimentGate(mode=sentiment_mode)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def determine_state(self, date_str: str | None = None) -> RouterState:
        signals = self._collect_signals(date_str)
        name = self._classify(signals)
        cfg = _STATE_CONFIG[name]
        return RouterState(
            name=name,
            equity_pct=cfg["equity_pct"],
            bond_pct=cfg["bond_pct"],
            momentum_pct=cfg["momentum_pct"],
            cash_pct=cfg["cash_pct"],
            description=_STATE_DESCRIPTIONS[name],
            signals=signals,
        )

    def get_allocation(self, date_str: str | None = None) -> dict[str, float]:
        state = self.determine_state(date_str)
        return {
            "equity": state.equity_pct,
            "bond": state.bond_pct,
            "momentum": state.momentum_pct,
            "cash": state.cash_pct,
        }

    # ------------------------------------------------------------------
    # Signal collection
    # ------------------------------------------------------------------

    def _collect_signals(self, date_str: str | None = None) -> dict[str, Any]:
        if date_str is None:
            date_str = str(date.today())
        sent = self._sentiment_gate.check(date_str)
        return {
            "date": date_str,
            "breadth": self._get_breadth(date_str),
            "zt_count": sent.zt_count,
            "sentiment_level": sent.sentiment_level,
            "sentiment_phase": sent.phase,
            "fed_index": self._get_fed_index(date_str),
            "rsrs_trend": self._get_rsrs_trend(date_str),
        }

    def _get_breadth(self, date_str: str) -> float:
        """% of stocks with close > MA20 (0-100)."""
        try:
            df = _read_stock_snapshot(date_str)
            if df is None or df.empty:
                logger.debug("state_router: no data for %s, breadth=0", date_str)
                return 0.0
            if "close" not in df.columns or "ma20" not in df.columns:
                if "close" in df.columns:
                    df["ma20"] = df["close"].rolling(20, min_periods=10).mean()
                else:
                    return 0.0
            above = (df["close"] > df["ma20"]).sum()
            total = df["close"].notna().sum()
            return float(above / total * 100) if total > 0 else 0.0
        except Exception:
            logger.debug("breadth calc failed for %s", date_str, exc_info=True)
            return 0.0

    def _get_fed_index(self, date_str: str) -> float:
        """FED模型 = 1/PE_ttm - 10Y国债收益率."""
        try:
            df = _read_stock_snapshot(date_str)
            if df is None or "pe_ttm" not in df.columns:
                return 0.0
            pe = df["pe_ttm"].replace([float("inf"), -float("inf")], float("nan"))
            median_pe = float(pe.median())
            if pd.isna(median_pe) or median_pe <= 0:
                return 0.0
            bond_yield = _get_10y_yield(date_str)
            return 1.0 / median_pe - bond_yield
        except Exception:
            logger.debug("fed_index calc failed for %s", date_str, exc_info=True)
            return 0.0

    def _get_rsrs_trend(self, date_str: str) -> int:
        """RSRS斜率信号: -1(下跌) / 0(震荡) / 1(上涨)."""
        try:
            idx = _read_index_breadth(date_str)
            if idx is None or "rsrs_slope" not in idx.columns:
                return 0
            slope = float(idx["rsrs_slope"].iloc[-1])
            if slope > 0.8:
                return 1
            if slope < -0.8:
                return -1
            return 0
        except Exception:
            logger.debug("rsrs calc failed for %s", date_str, exc_info=True)
            return 0

    # ------------------------------------------------------------------
    # State classification
    # ------------------------------------------------------------------

    def _classify(self, s: dict[str, Any]) -> str:
        breadth = s.get("breadth", 0.0)
        zt = s.get("zt_count", 0)
        fed = s.get("fed_index", 0.0)
        rsrs = s.get("rsrs_trend", 0)

        if breadth > 70:
            return "attack"
        if breadth < 15 and zt < 30:
            return "close"
        if breadth < 35 or zt < 50:
            return "defense"
        if breadth >= 35 and zt >= 50:
            if rsrs == -1:
                return "defense"
            return "normal"
        return "close"


# ------------------------------------------------------------------
# Module-level helpers (lazy reads from parquet)
# ------------------------------------------------------------------


def _read_stock_snapshot(date_str: str) -> pd.DataFrame | None:
    """Read one day of stock_daily with pe_ttm and ma20 if available."""
    try:
        import duckdb

        con = duckdb.connect()
        df = con.execute(f"""
            SELECT code AS symbol, close, pre_close, change_pct,
                   pe_ttm, ma20
            FROM read_parquet('{DAILY_DIR}/*/data.parquet',
                              union_by_name=true, hive_partitioning=true)
            WHERE date::DATE = '{date_str}'
              AND close IS NOT NULL
        """).fetchdf()
        con.close()
        return df if not df.empty else None
    except Exception:
        return None


def _get_10y_yield(date_str: str) -> float:
    """Placeholder: return 0.025 (2.5%) as default 10Y bond yield."""
    return 0.025


def _read_index_breadth(date_str: str) -> pd.DataFrame | None:
    """Read index-level breadth data for RSRS slope."""
    try:
        import duckdb

        con = duckdb.connect()
        df = con.execute(f"""
            SELECT date, rsrs_slope
            FROM read_parquet('{DAILY_DIR}/*/data.parquet',
                              union_by_name=true, hive_partitioning=true)
            WHERE date::DATE <= '{date_str}'
              AND rsrs_slope IS NOT NULL
            ORDER BY date DESC
            LIMIT 1
        """).fetchdf()
        con.close()
        return df if not df.empty else None
    except Exception:
        return None

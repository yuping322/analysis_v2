"""ETF+Alpha two-layer strategy: ETF rotation → sector → stock selection.

Pipeline:
  Beta:   R²-momentum(20d) on ETF universe → Top-N ETFs
  Bridge: ETF→申万一级 industry map
  Alpha:  R²-momentum(20d) on HS300 constituents → Top-K stocks per sector
  Risk:   Individual stock -STOP_LOSS% trailing stop

Config keys (passed via on_init):
  etf_close, stock_close   — pre-aligned DataFrames (date×symbol)
  hs300_industry           — dict {symbol(str): industry(str)}
  etf_codes                — dict {code(str): name(str)}   ETF universe
  etf_to_industry          — dict {code(str): industry(str)}  ETF→行业映射
  top_n_etf (default 3)
  top_n_stock (default 5)
  stop_loss (default 0.10)
  rebalance_freq (default "ME")  — month-end rebalance
  comm_slip (default 0.0015)     — 15bps round-trip cost
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .base import BaseStrategy
from .etf_common import top_n_symbols
from .registry import StrategyMeta, strategy_registry

logger = logging.getLogger(__name__)

logger = logging.getLogger(__name__)


# ── Default mapping ─────────────────────────────────────────────────────────

DEFAULT_ETF_CODES: dict[str, str] = {
    "510300.SH": "沪深300",
    "510050.SH": "上证50",
    "510500.SH": "中证500",
    "512100.SH": "中证1000",
    "159915.SZ": "创业板",
    "512880.SH": "证券",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "512690.SH": "酒",
    "159928.SZ": "消费",
    "512010.SH": "医药",
    "512170.SH": "医疗",
    "512760.SH": "芯片",
    "512480.SH": "半导体",
    "515700.SH": "新能源车",
    "515030.SH": "新能源车2",
    "515050.SH": "通信",
    "159980.SZ": "有色",
    "518880.SH": "黄金",
    "513100.SH": "纳指",
    "513500.SH": "标普500",
    "513050.SH": "中概互联网",
    "511010.SH": "国债",
    "511220.SH": "城投债",
    "511880.SH": "货币",
}

DEFAULT_ETF2IND: dict[str, str] = {
    "512010.SH": "医药生物",
    "512170.SH": "医药生物",
    "512690.SH": "食品饮料",
    "512760.SH": "电子",
    "512480.SH": "电子",
    "512880.SH": "非银金融",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "159928.SZ": "商贸零售",
    "515700.SH": "汽车",
    "515030.SH": "汽车",
    "515050.SH": "通信",
    "159980.SZ": "有色金属",
}


# ── Factor helpers ───────────────────────────────────────────────────────────


def _r2_momentum(arr: np.ndarray) -> float:
    if len(arr) < 5:
        return np.nan
    y = np.log(arr)
    x = np.arange(len(y))
    if not np.all(np.isfinite(y)):
        return np.nan
    try:
        s, i = np.polyfit(x, y, 1)
        p = s * x + i
        ss_res = np.sum((y - p) ** 2)
        ss_tot = max(np.sum((y - np.mean(y)) ** 2), 1e-10)
        r2 = 1 - ss_res / ss_tot
        return (np.exp(s * 250) - 1) * r2
    except np.linalg.LinAlgError:
        return np.nan


def _score_panel(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    mom = close.rolling(window).apply(_r2_momentum, raw=True)
    mom_rank = mom.rank(axis=1, pct=True).fillna(0)
    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(window).std() * np.sqrt(252)
    vol_rank = vol.rank(axis=1, pct=True).fillna(0)
    return 0.7 * mom_rank + 0.3 * (1 - vol_rank)


# ── Strategy ─────────────────────────────────────────────────────────────────


class ETFAlphaTwoLayer(BaseStrategy):
    name = "etf_alpha_two_layer"
    version = "1.0.0"
    author = "analysis_v2"
    description = "ETF轮动+BetaAlpha两层: ETF R²动量→行业→Top-5个股+止损10%"
    tags: list[str] = ["etf", "alpha", "two-layer", "multi-asset", "stop-loss"]

    # Config
    etf_close: pd.DataFrame | None = None
    stock_close: pd.DataFrame | None = None
    hs300_industry: dict[str, str] | None = None
    etf_codes: dict[str, str] = DEFAULT_ETF_CODES
    etf_to_industry: dict[str, str] = DEFAULT_ETF2IND
    top_n_etf: int = 3
    top_n_stock: int = 5
    stop_loss: float = 0.10
    rebalance_freq: str = "ME"
    comm_slip: float = 0.0015

    def on_init(self, config: dict) -> None:
        super().on_init(config)
        for key, value in config.items():
            if hasattr(self, key):
                setattr(self, key, value)

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def run(self) -> dict:
        ec = self.etf_close
        sc = self.stock_close
        im = self.hs300_industry
        if ec is None or sc is None or im is None:
            return {"error": "etf_close, stock_close, hs300_industry required"}

        i2s: dict[str, list[str]] = {}
        for s, i in im.items():
            i2s.setdefault(i, []).append(s)

        dates = ec.index.tolist()
        nav = pd.Series(1.0, index=dates)
        # Last trading day per period — a calendar period-end falling on a
        # non-trading day must still produce a rebalance date.
        idx = pd.DatetimeIndex(dates)
        rd = set(
            pd.Series(idx, index=idx).resample(self.rebalance_freq).last().dropna()
        )

        es = _score_panel(ec[[c for c in self.etf_codes if c in ec.columns]])
        st = _score_panel(sc[[c for c in im if c in sc.columns]])

        pos: list = []
        cost: dict[str, float] = {}
        comm = self.comm_slip / 2

        for i, t in enumerate(dates):
            if i == 0:
                continue
            y = dates[i - 1]

            # Daily P&L on existing positions
            if pos:
                dr = 0.0
                np2: list = []
                for it, w in pos:
                    if it in ec.columns:
                        vt = ec.loc[t, it]
                        vy = ec.loc[y, it]
                        if pd.notna(vt) and pd.notna(vy) and vy > 0:
                            dr += w * (vt / vy - 1)
                        np2.append((it, w))
                    elif it in sc.columns:
                        vt = sc.loc[t, it]
                        vy = sc.loc[y, it]
                        if pd.notna(vt) and pd.notna(vy) and vy > 0:
                            # Book today's P&L first, then drop the position if
                            # the trailing stop is breached — exiting at close.
                            dr += w * (vt / vy - 1)
                            if (
                                self.stop_loss
                                and it in cost
                                and vt / cost[it] - 1 < -self.stop_loss
                            ):
                                continue
                            np2.append((it, w))
                pos = np2
                nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
            else:
                nav.iloc[i] = nav.iloc[i - 1]

            # Rebalance
            if t in rd:
                pk = top_n_symbols(es.loc[y].dropna(), self.top_n_etf).tolist()
                if not pk:
                    pos = []
                    continue
                ew = 1.0 / len(pk)
                sw: dict[str, float] = {}
                for e in pk:
                    ind = self.etf_to_industry.get(e)
                    if ind and ind in i2s:
                        sw[ind] = sw.get(ind, 0) + ew
                np2 = []
                for ind, ww in sw.items():
                    cand = [s for s in i2s[ind] if s in sc.columns]
                    if not cand:
                        continue
                    ts = st.loc[y, cand].dropna()
                    if len(ts) == 0:
                        continue
                    top = top_n_symbols(ts, self.top_n_stock).tolist()
                    for s in top:
                        cost[s] = sc.loc[y, s]
                        np2.append((s, ww / len(top)))
                if not np2:
                    np2 = [(e, ew) for e in pk]
                pos = np2
                nav.iloc[i] *= 1 - comm * 4

        # Compute metrics (sharpe/maxdd via core.metrics — audit case 1;
        # annual return stays geometric, which core.metrics does not provide)
        from analysis_v2.core.metrics import max_drawdown, sharpe_ratio

        r = nav.pct_change().dropna()
        ar = (nav.iloc[-1] / nav.iloc[0]) ** (252 / len(r)) - 1
        sp = sharpe_ratio(r)
        dd = max_drawdown(r)
        cm = ar / abs(dd) if dd < 0 else 0
        ir = sp

        # Benchmark: HS300
        bench = (
            ec["510300.SH"] / ec["510300.SH"].iloc[0]
            if "510300.SH" in ec.columns
            else nav * 0 + 1
        )
        br = bench.pct_change().dropna()
        ba = (bench.iloc[-1] / bench.iloc[0]) ** (252 / len(br)) - 1

        return {
            "strategy": self.name,
            "annual_return": ar,
            "sharpe_ratio": sp,
            "max_drawdown": dd,
            "calmar_ratio": cm,
            "ir": ir,
            "benchmark_return": ba,
            "nav": nav,
        }


# ── Auto-register ────────────────────────────────────────────────────────────

strategy_registry.register(
    ETFAlphaTwoLayer,
    name=ETFAlphaTwoLayer.name,
    metadata=StrategyMeta(
        name=ETFAlphaTwoLayer.name,
        version=ETFAlphaTwoLayer.version,
        strategy_class=(
            f"{ETFAlphaTwoLayer.__module__}.{ETFAlphaTwoLayer.__qualname__}"
        ),
        author=ETFAlphaTwoLayer.author,
        description=ETFAlphaTwoLayer.description,
        tags=list(ETFAlphaTwoLayer.tags),
    ),
)


__all__ = [
    "DEFAULT_ETF2IND",
    "DEFAULT_ETF_CODES",
    "ETFAlphaTwoLayer",
]

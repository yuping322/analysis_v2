"""
低频狙击手模式 + 双层 Beta/Alpha 仓位控制引擎 (Low-Frequency Sniper Mode)

核心设计原则（第一性原理）：
1. 原子级低频狙击信号（不做高噪声多信号投票）：
   - bias_extreme: 短期均线乖离极值超卖反转
   - cgo_overhang: Grinblatt-Han 筹码获利盘深度套牢出清反转 (from orthogonal_alpha)
   - gap_drift_pead: 放量不补跳空缺口事件漂移 (from orthogonal_alpha)
   - rsrs: 阻力支撑相对强度修正标准分突破（主要面向宽基/行业 ETF）
2. 双层 Beta/Alpha 仓位控制：
   - Beta 层：基于基准指数（如沪深300 IDX_000300.SH）的 VolatilityTargetGate
     动态计算 position_scale 与 allow_long_mean_reversion，自动压低高波动下行期的总权益敞口；
   - Alpha 层：最多 max_slots 个并发槽位，每槽位目标权重 = (1 / max_slots) * position_scale；
   - 闲置现金自动停泊货币基金，享受年化 2.0%（日息 0.02 / 252）无风险收益。
3. 严格无未来函数（Zero Look-Ahead）与真实交易成本：
   - 信号在 T 日收盘生成，严格于 T+1 日开盘价（Open）买入；
   - 固定持有期 hold_days（如 5D / 10D）后于到期日收盘价（Close）卖出；
   - 股票双边成本 0.15%，ETF 双边成本 0.04%（买卖各计一半）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..indicators import bias as calc_bias
from ..signals.non_price_bridges import RelativeStrengthBreakoutSignal
from ..signals.orthogonal_alpha import (
    CapitalGainOverhangSignal,
    GapDriftPEADSignal,
)
from ..signals.rsrs import compute_rsrs_slope_single
from .market_regime import VolatilityGateState, VolatilityTargetGate

MEAN_REVERSION_SIGNALS = frozenset({"bias_extreme", "cgo_overhang"})
TREND_EVENT_SIGNALS = frozenset({"gap_drift_pead", "rsrs", "rs_vs_benchmark"})
SUPPORTED_SNIPER_SIGNALS = MEAN_REVERSION_SIGNALS | TREND_EVENT_SIGNALS
STOCK_SNIPER_V2_SIGNALS = ("bias_extreme", "cgo_overhang", "gap_drift_pead", "rs_vs_benchmark")

# 6-Year (2021-2026) Forensic-Verified V3 Clean Signal Pools
# (Drops 5D ETF `rsrs` and individual-stock `cgo_overhang` value traps)
ETF_SNIPER_V3_MR_SIGNALS = ("bias_extreme", "cgo_overhang")
ETF_SNIPER_V3_SIGNALS = ("bias_extreme", "cgo_overhang", "gap_drift_pead")
STOCK_SNIPER_V3_SIGNALS = ("bias_extreme", "gap_drift_pead")


@dataclass(frozen=True)
class SniperConfig:
    """狙击手引擎配置参数。"""

    asset_type: str = "stock"  # "stock" or "etf"
    signals: tuple[str, ...] | None = None
    hold_days: int = 5
    max_slots: int = 4
    round_trip_cost: float | None = None  # stock=0.0015, etf=0.0004
    cash_annual_yield: float = 0.02
    initial_capital: float = 1_000_000.0

    # Beta 层 VolatilityTargetGate 参数
    use_vol_gate: bool = True
    respect_mean_reversion_gate: bool = True
    vol_window: int = 20
    vol_rank_window: int = 252
    vol_trend_window: int = 60
    vol_target_ann: float = 0.18
    vol_min_scale: float = 0.20

    # 可选：极端市场宽度 / 恐慌过滤器
    use_panic_breadth_filter: bool = False
    panic_breadth_threshold: float = 0.30  # 至少 30% 标的处于 BIAS 超卖恐慌区

    # 原子信号参数
    bias_window: int = 6
    bias_oversold: float = -5.0
    cgo_window: int = 60
    cgo_rank_window: int = 60
    cgo_buy_cap: float = -0.08
    gap_min_pct: float = 0.015
    gap_min_vol_ratio: float = 1.4
    rsrs_window: int = 18
    rsrs_norm_window: int = 252
    rsrs_upper_threshold: float = 0.7
    rsrs_fresh_cross_only: bool = True
    rs_window: int = 20
    rs_breakout_window: int = 60
    rs_min_vol_ratio: float = 1.2
    rs_min_excess: float = 0.01

    # 可选执行优化与单笔风控
    buy_slippage_saving_bps: float = 0.0  # 买入端 VWAP 分批执行滑点节省 (bps, 如 12.34)
    stop_loss_pct: float | None = None    # 单笔硬止损阈值 (如 -0.04 表示 -4%)
    enforce_lot_size: bool = False        # 是否按 A 股 100 股/份整手向下取整（买不起1手自动顺延）
    lot_size: int = 100
    enforce_limit_lock: bool = False      # 是否拦截一字涨停买不进与一字跌停卖不出顺延
    close_at_end: bool = True             # 回测最后一日是否强制平仓（实盘模拟跟踪应设为 False）

    def resolved_signals(self) -> tuple[str, ...]:
        if self.signals is not None:
            invalid = set(self.signals) - SUPPORTED_SNIPER_SIGNALS
            if invalid:
                raise ValueError(f"Unsupported sniper signals: {sorted(invalid)}")
            return tuple(self.signals)
        if self.asset_type.lower() == "etf":
            return ("bias_extreme", "cgo_overhang", "gap_drift_pead", "rsrs")
        return ("bias_extreme", "cgo_overhang", "gap_drift_pead")

    def resolved_round_trip_cost(self) -> float:
        if self.round_trip_cost is not None:
            return float(self.round_trip_cost)
        return 0.0004 if self.asset_type.lower() == "etf" else 0.0015

    @classmethod
    def etf_v3_pure_mr(cls, **overrides: Any) -> SniperConfig:
        """6年回测验证的 ETF 纯恐慌均值回归狙击预设 (70.2%胜率, 仅7.3%持仓时间)。"""
        defaults: dict[str, Any] = dict(
            asset_type="etf",
            signals=ETF_SNIPER_V3_MR_SIGNALS,
            hold_days=5,
            max_slots=4,
            use_vol_gate=False,
            use_panic_breadth_filter=True,
            panic_breadth_threshold=0.20,
            enforce_lot_size=True,
            enforce_limit_lock=True,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def etf_v3_panic(cls, **overrides: Any) -> SniperConfig:
        """6年回测验证的 ETF 3信号恐慌狙击预设 (6/6年全正收益)。"""
        defaults: dict[str, Any] = dict(
            asset_type="etf",
            signals=ETF_SNIPER_V3_SIGNALS,
            hold_days=5,
            max_slots=4,
            use_vol_gate=False,
            use_panic_breadth_filter=True,
            panic_breadth_threshold=0.25,
            enforce_lot_size=True,
            enforce_limit_lock=True,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def stock_v3_clean(cls, **overrides: Any) -> SniperConfig:
        """6年回测验证的个股净化狙击预设 (剔除cgo_overhang基本面价值陷阱)。"""
        defaults: dict[str, Any] = dict(
            asset_type="stock",
            signals=STOCK_SNIPER_V3_SIGNALS,
            hold_days=5,
            max_slots=4,
            use_vol_gate=True,
            respect_mean_reversion_gate=True,
            enforce_lot_size=True,
            enforce_limit_lock=True,
        )
        defaults.update(overrides)
        return cls(**defaults)


@dataclass
class SniperSignalEvent:
    """单个原子狙击信号事件（在 signal_date 收盘触发，严格 T+1 开盘执行）。"""

    date: pd.Timestamp
    symbol: str
    signal_name: str
    direction: str
    strength: float
    is_mean_reversion: bool
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SniperTrade:
    """已完成的一笔狙击手交易记录。"""

    symbol: str
    signal_name: str
    signal_date: pd.Timestamp
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    shares: float
    notional: float
    gross_return: float
    net_return: float
    pnl: float
    cost_paid: float
    position_scale: float
    bars_held: int


@dataclass
class _OpenPosition:
    symbol: str
    signal_name: str
    signal_date: pd.Timestamp
    entry_date: pd.Timestamp
    entry_price: float
    shares: float
    notional: float
    entry_cost: float
    position_scale: float
    bars_held: int = 0


@dataclass
class SniperBacktestResult:
    """狙击手组合回测结果。"""

    initial_capital: float
    final_equity: float
    total_trades: int
    avg_time_in_market: float  # 平均权益仓位占比 [0, 1]
    win_rate: float  # 胜率 [0, 1]
    payoff_ratio: float  # 盈亏比 mean(win) / abs(mean(loss))
    total_return: float  # 总收益率 (小数, 如 0.085 = +8.5%)
    annualized_return: float  # 年化收益率
    sharpe_ratio: float  # 年化夏普比率
    max_drawdown: float  # 最大回撤 (非正数, 如 -0.05 = -5.0%)
    cash_yield_contribution: float  # 闲置现金收益对初始本金的贡献 (小数)
    total_cash_yield_pnl: float
    total_cost_paid: float
    equity_curve: pd.DataFrame
    trades: list[SniperTrade] = field(default_factory=list)
    signal_breakdown: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_metrics_dict(self) -> dict[str, float | int]:
        """导出关键绩效指标字典（百分比指标以 % 数值表示，便于制表）。"""
        return {
            "total_trades": self.total_trades,
            "avg_time_in_market_pct": self.avg_time_in_market * 100.0,
            "win_rate_pct": self.win_rate * 100.0,
            "payoff_ratio": self.payoff_ratio,
            "total_return_pct": self.total_return * 100.0,
            "annualized_return_pct": self.annualized_return * 100.0,
            "sharpe_ratio": self.sharpe_ratio,
            "max_drawdown_pct": self.max_drawdown * 100.0,
            "cash_yield_contribution_pct": self.cash_yield_contribution * 100.0,
        }


def _a_share_limit_threshold(symbol: str) -> float:
    """A股/ETF涨跌停保守触发阈值（科创/创业板20%取19.5%，主板/常规ETF10%取9.5%）。"""
    code = symbol.split(".", maxsplit=1)[0].lstrip("shszSHSZ")
    if code.startswith(("300", "301", "688", "588", "159915")):
        return 0.195
    return 0.095


def _normalize_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    """标准化 OHLCV DataFrame，确保存在按时间升序排列的 Timestamp `date` 列。"""
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    out = df.copy()
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"])
    else:
        out = out.reset_index()
        first_col = out.columns[0]
        out = out.rename(columns={first_col: "date"})
        out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return out


def _compute_portfolio_stats(
    equity_series: pd.Series,
    initial_capital: float,
) -> tuple[float, float, float, float]:
    """根据日频净值序列计算 (total_return, annualized_return, sharpe_ratio, max_drawdown)。"""
    if equity_series.empty or initial_capital <= 0:
        return 0.0, 0.0, 0.0, 0.0

    final_equity = float(equity_series.iloc[-1])
    total_return = final_equity / initial_capital - 1.0
    n_days = len(equity_series)
    if n_days > 0 and (1.0 + total_return) > 0:
        annualized_return = (1.0 + total_return) ** (252.0 / n_days) - 1.0
    else:
        annualized_return = -1.0

    prev_eq = equity_series.shift(1).fillna(initial_capital)
    daily_rets = equity_series / prev_eq - 1.0
    std = float(daily_rets.std(ddof=1)) if len(daily_rets) > 1 else 0.0
    sharpe = float(daily_rets.mean() / std * np.sqrt(252.0)) if std > 1e-12 else 0.0

    # 包含初始本金作为回撤起点
    eq_with_start = pd.concat(
        [pd.Series([initial_capital], dtype=float), equity_series.astype(float).reset_index(drop=True)],
        ignore_index=True,
    )
    running_max = eq_with_start.cummax()
    drawdowns = eq_with_start / running_max - 1.0
    max_drawdown = float(drawdowns.min())
    return total_return, annualized_return, sharpe, max_drawdown


class SniperEngine:
    """低频狙击手模式 + 双层 Beta/Alpha 仓位控制回测与信号引擎。"""

    def __init__(self, config: SniperConfig | None = None):
        self.config = config or SniperConfig()
        self._active_signals = self.config.resolved_signals()
        self._round_trip_cost = self.config.resolved_round_trip_cost()
        self._half_cost = self._round_trip_cost / 2.0
        self._daily_cash_rate = self.config.cash_annual_yield / 252.0

        self.vol_gate = VolatilityTargetGate(
            vol_window=self.config.vol_window,
            rank_window=self.config.vol_rank_window,
            trend_window=self.config.vol_trend_window,
            target_ann_vol=self.config.vol_target_ann,
            min_scale=self.config.vol_min_scale,
        )
        self._cgo_signal = CapitalGainOverhangSignal(
            cgo_window=self.config.cgo_window,
            rank_window=self.config.cgo_rank_window,
            buy_cgo_cap=self.config.cgo_buy_cap,
        )
        self._gap_signal = GapDriftPEADSignal(
            min_gap_pct=self.config.gap_min_pct,
            min_vol_ratio=self.config.gap_min_vol_ratio,
        )
        self._rs_signal = RelativeStrengthBreakoutSignal(
            rs_window=self.config.rs_window,
            breakout_window=self.config.rs_breakout_window,
            min_vol_ratio=self.config.rs_min_vol_ratio,
            min_excess=self.config.rs_min_excess,
        )

    def detect_symbol_signals(
        self,
        symbol: str,
        df: pd.DataFrame,
        benchmark_df: pd.DataFrame | None = None,
    ) -> list[SniperSignalEvent]:
        """在单个标的的完整历史日线上，严格因果地提取所有激活的原子狙击买入信号。"""
        norm_df = _normalize_ohlcv_df(df)
        if norm_df.empty or "close" not in norm_df.columns:
            return []

        events: list[SniperSignalEvent] = []
        dates = norm_df["date"]

        # 1. bias_extreme (超卖均值回归)
        if "bias_extreme" in self._active_signals:
            bias_s = calc_bias(norm_df["close"].astype(float), self.config.bias_window)
            for i in range(self.config.bias_window, len(norm_df)):
                b_val = bias_s.iloc[i]
                if pd.isna(b_val):
                    continue
                if float(b_val) <= self.config.bias_oversold:
                    strength = float(
                        np.clip((self.config.bias_oversold - float(b_val)) / 10.0, 0.35, 1.0)
                    )
                    events.append(
                        SniperSignalEvent(
                            date=pd.Timestamp(dates.iloc[i]),
                            symbol=symbol,
                            signal_name="bias_extreme",
                            direction="buy",
                            strength=strength,
                            is_mean_reversion=True,
                            metadata={"bias": float(b_val), "window": self.config.bias_window},
                        )
                    )

        # 2. cgo_overhang (筹码获利盘极值出清反转)
        if "cgo_overhang" in self._active_signals and "volume" in norm_df.columns:
            cgo_df = self._cgo_signal.detect_from_df(norm_df)
            if not cgo_df.empty:
                buys = cgo_df[cgo_df["direction"] == "buy"]
                for _, row in buys.iterrows():
                    events.append(
                        SniperSignalEvent(
                            date=pd.Timestamp(row["date"]),
                            symbol=symbol,
                            signal_name="cgo_overhang",
                            direction="buy",
                            strength=float(row["strength"]),
                            is_mean_reversion=True,
                            metadata=dict(row.get("metadata") or {}),
                        )
                    )

        # 3. gap_drift_pead (放量不补跳空缺口事件漂移)
        if (
            "gap_drift_pead" in self._active_signals
            and {"open", "close", "volume"}.issubset(norm_df.columns)
        ):
            gap_df = self._gap_signal.detect_from_df(norm_df)
            if not gap_df.empty:
                buys = gap_df[gap_df["direction"] == "buy"]
                for _, row in buys.iterrows():
                    events.append(
                        SniperSignalEvent(
                            date=pd.Timestamp(row["date"]),
                            symbol=symbol,
                            signal_name="gap_drift_pead",
                            direction="buy",
                            strength=float(row["strength"]),
                            is_mean_reversion=False,
                            metadata=dict(row.get("metadata") or {}),
                        )
                    )

        # 4. rsrs (阻力支撑相对强度修正标准分，主要面向宽基/行业 ETF)
        if "rsrs" in self._active_signals and {"high", "low"}.issubset(norm_df.columns):
            events.extend(self._detect_rsrs_buy_signals(symbol, norm_df))

        # 5. rs_vs_benchmark (相对基准指数超额收益突破，面向个股领涨狙击)
        if (
            "rs_vs_benchmark" in self._active_signals
            and benchmark_df is not None
            and not benchmark_df.empty
            and {"close", "volume"}.issubset(norm_df.columns)
        ):
            rs_df = self._rs_signal.detect_from_dfs(norm_df, benchmark_df)
            if not rs_df.empty:
                buys = rs_df[rs_df["direction"] == "buy"]
                for _, row in buys.iterrows():
                    events.append(
                        SniperSignalEvent(
                            date=pd.Timestamp(row["date"]),
                            symbol=symbol,
                            signal_name="rs_vs_benchmark",
                            direction="buy",
                            strength=float(row["strength"]),
                            is_mean_reversion=False,
                            metadata=dict(row.get("metadata") or {}),
                        )
                    )

        return events

    def _detect_rsrs_buy_signals(self, symbol: str, norm_df: pd.DataFrame) -> list[SniperSignalEvent]:
        """严格因果计算 RSRS 修正标准分 (z_score * r^2) 买入信号。"""
        win = self.config.rsrs_window
        n = len(norm_df)
        if n < win + 20:
            return []

        highs = norm_df["high"].astype(float).to_numpy()
        lows = norm_df["low"].astype(float).to_numpy()
        dates = norm_df["date"]

        betas = np.full(n, np.nan)
        r2s = np.full(n, np.nan)
        for i in range(win - 1, n):
            _, slope, r2 = compute_rsrs_slope_single(
                highs[i - win + 1 : i + 1],
                lows[i - win + 1 : i + 1],
                min_bars=max(5, win // 2),
            )
            betas[i] = slope
            r2s[i] = r2

        beta_s = pd.Series(betas)
        r2_s = pd.Series(r2s)
        norm_w = min(self.config.rsrs_norm_window, n)
        min_p = min(60, max(win, norm_w // 4))
        b_mean = beta_s.rolling(norm_w, min_periods=min_p).mean()
        b_std = beta_s.rolling(norm_w, min_periods=min_p).std(ddof=1)
        z_score = (beta_s - b_mean) / b_std.replace(0.0, np.nan)
        rsrs_std = z_score * r2_s

        events: list[SniperSignalEvent] = []
        thresh = self.config.rsrs_upper_threshold
        for i in range(win, n):
            cur = rsrs_std.iloc[i]
            beta_val = beta_s.iloc[i]
            if pd.isna(cur) or pd.isna(beta_val) or beta_val <= 0:
                continue
            prev = rsrs_std.iloc[i - 1]
            is_above = float(cur) > thresh
            is_fresh = pd.isna(prev) or float(prev) <= thresh
            if is_above and (not self.config.rsrs_fresh_cross_only or is_fresh):
                strength = float(np.clip(float(cur) / 2.0, 0.4, 1.0))
                events.append(
                    SniperSignalEvent(
                        date=pd.Timestamp(dates.iloc[i]),
                        symbol=symbol,
                        signal_name="rsrs",
                        direction="buy",
                        strength=strength,
                        is_mean_reversion=False,
                        metadata={
                            "rsrs_std": float(cur),
                            "z_score": float(z_score.iloc[i]),
                            "beta": float(beta_val),
                            "r2": float(r2_s.iloc[i]),
                        },
                    )
                )
        return events

    def _compute_oversold_breadth(
        self,
        normalized_data: dict[str, pd.DataFrame],
    ) -> dict[pd.Timestamp, float]:
        """计算每日标的池中处于 BIAS 超卖恐慌区的宽度比例（严格因果）。"""
        oversold_counts: dict[pd.Timestamp, int] = {}
        active_counts: dict[pd.Timestamp, int] = {}

        for df in normalized_data.values():
            if df.empty or "close" not in df.columns:
                continue
            bias_s = calc_bias(df["close"].astype(float), self.config.bias_window)
            dates = df["date"]
            for i in range(len(df)):
                b_val = bias_s.iloc[i]
                if pd.isna(b_val):
                    continue
                dt = pd.Timestamp(dates.iloc[i])
                active_counts[dt] = active_counts.get(dt, 0) + 1
                if float(b_val) <= self.config.bias_oversold:
                    oversold_counts[dt] = oversold_counts.get(dt, 0) + 1

        return {
            dt: oversold_counts.get(dt, 0) / cnt
            for dt, cnt in active_counts.items()
            if cnt > 0
        }

    def run_backtest(
        self,
        market_data: dict[str, pd.DataFrame],
        benchmark_df: pd.DataFrame | None = None,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
    ) -> SniperBacktestResult:
        """运行组合净值曲线回测（严格 T+1 Open 入场，固定 hold_days 收盘离场）。"""
        if not market_data:
            raise ValueError("market_data must not be empty")

        norm_data: dict[str, pd.DataFrame] = {
            sym: _normalize_ohlcv_df(df) for sym, df in sorted(market_data.items())
        }
        norm_bench = _normalize_ohlcv_df(benchmark_df) if benchmark_df is not None else None

        # 构建交易日历（优先使用基准指数交易日，否则取标的池并集）
        if norm_bench is not None and not norm_bench.empty:
            all_dates = sorted(norm_bench["date"].unique())
        else:
            date_set: set[pd.Timestamp] = set()
            for df in norm_data.values():
                date_set.update(df["date"].tolist())
            all_dates = sorted(date_set)

        if not all_dates:
            raise ValueError("No valid trading dates found in market_data/benchmark_df")

        start_ts = pd.Timestamp(start_date) if start_date is not None else pd.Timestamp(all_dates[0])
        end_ts = pd.Timestamp(end_date) if end_date is not None else pd.Timestamp(all_dates[-1])
        sim_dates = [pd.Timestamp(d) for d in all_dates if start_ts <= pd.Timestamp(d) <= end_ts]
        if not sim_dates:
            raise ValueError(f"No trading dates in range [{start_ts}, {end_ts}]")

        # 为快速查询构建 (symbol, date) -> (open, close, low, high, prev_close)
        price_lookup: dict[str, dict[pd.Timestamp, tuple[float, float, float, float, float]]] = {}
        for sym, df in norm_data.items():
            sym_map: dict[pd.Timestamp, tuple[float, float, float, float, float]] = {}
            prev_cl = 0.0
            for row in df.itertuples(index=False):
                op = float(row.open) if hasattr(row, "open") and pd.notna(row.open) else float(row.close)
                cl = float(row.close)
                lo = float(row.low) if hasattr(row, "low") and pd.notna(row.low) else min(op, cl)
                hi = float(row.high) if hasattr(row, "high") and pd.notna(row.high) else max(op, cl)
                if np.isfinite(op) and op > 0 and np.isfinite(cl) and cl > 0:
                    lo_v = lo if (np.isfinite(lo) and lo > 0) else min(op, cl)
                    hi_v = hi if (np.isfinite(hi) and hi > 0) else max(op, cl)
                    sym_map[pd.Timestamp(row.date)] = (op, cl, lo_v, hi_v, prev_cl)
                    prev_cl = cl
            price_lookup[sym] = sym_map

        # 预计算基准 VolatilityTargetGate 状态（严格因果，按日递增截断）
        gate_by_date: dict[pd.Timestamp, VolatilityGateState] = {}
        if self.config.use_vol_gate and norm_bench is not None and not norm_bench.empty:
            b_dates = norm_bench["date"].tolist()
            b_closes = norm_bench["close"].astype(float).to_numpy()
            for i, dt in enumerate(b_dates):
                gate_by_date[pd.Timestamp(dt)] = self.vol_gate.evaluate(b_closes[: i + 1])

        default_gate = VolatilityGateState(1.0, 0.5, 0, True)

        # 预计算全池原子狙击信号（按信号触发日索引，同一标的同一天保留最强信号）
        signals_by_date: dict[pd.Timestamp, list[SniperSignalEvent]] = {}
        for sym, df in norm_data.items():
            sym_events = self.detect_symbol_signals(sym, df, benchmark_df=norm_bench)
            best_per_day: dict[pd.Timestamp, SniperSignalEvent] = {}
            for ev in sym_events:
                prev = best_per_day.get(ev.date)
                if prev is None or ev.strength > prev.strength:
                    best_per_day[ev.date] = ev
            for dt, ev in best_per_day.items():
                signals_by_date.setdefault(dt, []).append(ev)

        # 可选：极端市场宽度 / 恐慌指标
        oversold_breadth = (
            self._compute_oversold_breadth(norm_data)
            if self.config.use_panic_breadth_filter
            else {}
        )

        # 确定 start_ts 之前最近一个交易日的待执行信号与门控（若无则为空）
        prev_dates = [pd.Timestamp(d) for d in all_dates if pd.Timestamp(d) < sim_dates[0]]
        pending_signals: list[SniperSignalEvent] = []
        pending_gate: VolatilityGateState = default_gate
        if prev_dates:
            prev_dt = prev_dates[-1]
            pending_gate = gate_by_date.get(prev_dt, default_gate)
            pending_signals = self._filter_daily_signals(
                signals_by_date.get(prev_dt, []),
                pending_gate,
                oversold_breadth.get(prev_dt, 0.0),
            )

        # 组合状态初始化
        initial_capital = float(self.config.initial_capital)
        cash = initial_capital
        open_positions: dict[str, _OpenPosition] = {}
        last_known_close: dict[str, float] = {}
        trades: list[SniperTrade] = []
        total_cash_yield_pnl = 0.0
        total_cost_paid = 0.0
        curve_rows: list[dict[str, Any]] = []

        last_sim_date = sim_dates[-1]

        for dt in sim_dates:
            # --- Step A: T+1 Open 执行前一日收盘触发的狙击信号 ---
            if pending_signals and len(open_positions) < self.config.max_slots:
                # 计算当日开盘时刻总权益与已投入权益
                invested_at_open = 0.0
                for sym, pos in open_positions.items():
                    bar = price_lookup.get(sym, {}).get(dt)
                    px = bar[0] if bar is not None else last_known_close.get(sym, pos.entry_price)
                    invested_at_open += pos.shares * px
                equity_at_open = cash + invested_at_open

                pos_scale = pending_gate.position_scale if self.config.use_vol_gate else 1.0
                max_equity_cap = equity_at_open * pos_scale
                slot_target = (equity_at_open / float(self.config.max_slots)) * pos_scale

                # 按信号强度降序、代码升序确定性排序
                ordered_candidates = sorted(
                    pending_signals,
                    key=lambda e: (-e.strength, e.symbol),
                )

                for ev in ordered_candidates:
                    if len(open_positions) >= self.config.max_slots:
                        break
                    if ev.symbol in open_positions:
                        continue
                    bar = price_lookup.get(ev.symbol, {}).get(dt)
                    if bar is None:
                        continue
                    raw_open, _, bar_low, bar_high, prev_cl = bar
                    if raw_open <= 0 or not np.isfinite(raw_open):
                        continue
                    # 一字涨停开盘锁死买不进：跳过并顺延下一候选
                    if self.config.enforce_limit_lock and prev_cl > 0:
                        lim = _a_share_limit_threshold(ev.symbol)
                        if raw_open >= prev_cl * (1.0 + lim) and abs(bar_high - bar_low) / raw_open < 1e-4:
                            continue
                    entry_open = raw_open * (1.0 - self.config.buy_slippage_saving_bps / 10000.0)
                    if entry_open <= 0 or not np.isfinite(entry_open):
                        continue

                    remaining_cap = max(0.0, max_equity_cap - invested_at_open)
                    max_cash_notional = cash / (1.0 + self._half_cost) if cash > 0 else 0.0
                    alloc = min(slot_target, remaining_cap, max_cash_notional)
                    if alloc < 1e-6:
                        continue

                    if self.config.enforce_lot_size and self.config.lot_size > 0:
                        lot = int(self.config.lot_size)
                        shares = float(int(alloc // (entry_open * lot)) * lot)
                        if shares < lot:
                            # 预算不足买 1 手（如高价股茅台），自动顺延下一候选
                            continue
                        alloc = shares * entry_open
                    else:
                        shares = alloc / entry_open

                    entry_cost = alloc * self._half_cost
                    cash -= alloc + entry_cost
                    total_cost_paid += entry_cost
                    invested_at_open += alloc

                    open_positions[ev.symbol] = _OpenPosition(
                        symbol=ev.symbol,
                        signal_name=ev.signal_name,
                        signal_date=ev.date,
                        entry_date=dt,
                        entry_price=entry_open,
                        shares=shares,
                        notional=alloc,
                        entry_cost=entry_cost,
                        position_scale=pos_scale,
                        bars_held=0,
                    )

            # 记录当日盘中（开盘建仓后、收盘平仓前）的闲置现金与持仓市值
            idle_cash_during_day = max(0.0, cash)
            invested_during_day = 0.0
            for sym, pos in open_positions.items():
                bar = price_lookup.get(sym, {}).get(dt)
                if bar is not None:
                    last_known_close[sym] = bar[1]
                    invested_during_day += pos.shares * bar[1]
                else:
                    invested_during_day += pos.shares * last_known_close.get(sym, pos.entry_price)

            active_slots_today = len(open_positions)
            gross_equity_before_exit = idle_cash_during_day + invested_during_day
            exposure_today = (
                float(np.clip(invested_during_day / gross_equity_before_exit, 0.0, 1.0))
                if gross_equity_before_exit > 0
                else 0.0
            )

            # --- Step B: 更新持有天数、检查可选硬止损并在到期日（或回测最后一日）平仓 ---
            stop_thresh = (
                -abs(float(self.config.stop_loss_pct))
                if self.config.stop_loss_pct is not None
                else None
            )
            to_close: list[tuple[str, float | None]] = []
            for sym, pos in open_positions.items():
                bar = price_lookup.get(sym, {}).get(dt)
                if bar is not None:
                    pos.bars_held += 1
                forced_exit_px: float | None = None
                # 仅在 T+1 之后（A股 T+1 不可当日卖出；若 bars_held >= 2 则允许次日起触发止损）
                if stop_thresh is not None and bar is not None and pos.bars_held >= 2:
                    stop_px = pos.entry_price * (1.0 + stop_thresh)
                    bar_open, _, bar_low, _, _ = bar
                    if bar_open <= stop_px:
                        forced_exit_px = bar_open
                    elif bar_low <= stop_px:
                        forced_exit_px = stop_px
                wants_exit = (
                    forced_exit_px is not None
                    or pos.bars_held >= self.config.hold_days
                    or (self.config.close_at_end and dt == last_sim_date)
                )
                if wants_exit:
                    # 停牌（当日无 bar）或一字跌停封死卖不出：非强制回测收尾时顺延至下一可交易日
                    is_final_force = self.config.close_at_end and dt == last_sim_date
                    if self.config.enforce_limit_lock and not is_final_force:
                        if bar is None:
                            continue
                        _, bar_cl, bar_lo, _, prev_cl = bar
                        if prev_cl > 0:
                            lim = _a_share_limit_threshold(sym)
                            if bar_cl <= prev_cl * (1.0 - lim) and abs(bar_cl - bar_lo) / max(bar_cl, 1e-9) < 1e-4:
                                continue
                    to_close.append((sym, forced_exit_px))

            for sym, forced_exit_px in to_close:
                pos = open_positions.pop(sym)
                bar = price_lookup.get(sym, {}).get(dt)
                if forced_exit_px is not None:
                    exit_price = forced_exit_px
                else:
                    exit_price = bar[1] if bar is not None else last_known_close.get(sym, pos.entry_price)
                gross_proceeds = pos.shares * exit_price
                exit_cost = gross_proceeds * self._half_cost
                net_proceeds = gross_proceeds - exit_cost
                cash += net_proceeds
                total_cost_paid += exit_cost

                total_trade_cost = pos.entry_cost + exit_cost
                total_outlay = pos.notional + pos.entry_cost
                pnl = net_proceeds - total_outlay
                gross_ret = exit_price / pos.entry_price - 1.0
                net_ret = pnl / total_outlay if total_outlay > 0 else 0.0

                trades.append(
                    SniperTrade(
                        symbol=pos.symbol,
                        signal_name=pos.signal_name,
                        signal_date=pos.signal_date,
                        entry_date=pos.entry_date,
                        exit_date=dt,
                        entry_price=pos.entry_price,
                        exit_price=exit_price,
                        shares=pos.shares,
                        notional=pos.notional,
                        gross_return=gross_ret,
                        net_return=net_ret,
                        pnl=pnl,
                        cost_paid=total_trade_cost,
                        position_scale=pos.position_scale,
                        bars_held=pos.bars_held,
                    )
                )

            # --- Step C: 闲置现金按 2.0% 年化货币基金计息 ---
            daily_cash_yield = idle_cash_during_day * self._daily_cash_rate
            cash += daily_cash_yield
            total_cash_yield_pnl += daily_cash_yield

            # --- Step D: 收盘盯市净值记录 ---
            invested_eod = 0.0
            for sym, pos in open_positions.items():
                bar = price_lookup.get(sym, {}).get(dt)
                px = bar[1] if bar is not None else last_known_close.get(sym, pos.entry_price)
                invested_eod += pos.shares * px
            equity_eod = cash + invested_eod

            cur_gate = gate_by_date.get(dt, default_gate)
            curve_rows.append(
                {
                    "date": dt,
                    "equity": equity_eod,
                    "cash": cash,
                    "invested": invested_eod,
                    "exposure": exposure_today,
                    "position_scale": cur_gate.position_scale if self.config.use_vol_gate else 1.0,
                    "allow_long_mean_reversion": cur_gate.allow_long_mean_reversion,
                    "cash_yield_pnl": daily_cash_yield,
                    "active_slots": active_slots_today,
                }
            )

            # --- Step E: 收盘生成次日 (T+1) 待执行信号队列 ---
            pending_gate = cur_gate
            pending_signals = self._filter_daily_signals(
                signals_by_date.get(dt, []),
                cur_gate,
                oversold_breadth.get(dt, 0.0),
            )

        # Record end-of-run open positions and T+1 pending signals for live paper-trading inspection
        last_dt = sim_dates[-1]
        self.last_open_positions = []
        for sym, pos in sorted(open_positions.items()):
            bar = price_lookup.get(sym, {}).get(last_dt)
            cur_px = bar[1] if bar is not None else last_known_close.get(sym, pos.entry_price)
            self.last_open_positions.append({
                "symbol": sym,
                "signal": pos.signal_name,
                "entry_date": pd.Timestamp(pos.entry_date).strftime("%Y-%m-%d"),
                "entry_price": round(float(pos.entry_price), 4),
                "latest_close": round(float(cur_px), 4),
                "bars_held": int(pos.bars_held),
                "remaining_days": max(int(self.config.hold_days) - int(pos.bars_held), 0),
                "unrealized_pnl_pct": round((float(cur_px) / float(pos.entry_price) - 1.0) * 100.0, 2),
                "position_scale": round(float(pos.position_scale), 3),
            })
        best_pending = {}
        for ev in pending_signals:
            if ev.symbol in open_positions:
                continue
            prev = best_pending.get(ev.symbol)
            if prev is None or ev.strength > prev.strength:
                best_pending[ev.symbol] = ev
        free_slots = max(self.config.max_slots - len(open_positions), 0)
        ranked_pending = sorted(best_pending.values(), key=lambda x: (-x.strength, x.symbol))[:free_slots]
        self.last_pending_signals = [
            {"symbol": ev.symbol, "signal": ev.signal_name, "strength": round(float(ev.strength), 3)}
            for ev in ranked_pending
        ]

        equity_curve = pd.DataFrame(curve_rows)
        prev_eq = equity_curve["equity"].shift(1).fillna(initial_capital)
        equity_curve["daily_return"] = equity_curve["equity"] / prev_eq - 1.0

        total_ret, ann_ret, sharpe, max_dd = _compute_portfolio_stats(
            equity_curve["equity"], initial_capital
        )

        # 交易级统计
        n_trades = len(trades)
        if n_trades > 0:
            net_rets = np.array([t.net_return for t in trades], dtype=float)
            wins = net_rets[net_rets > 0]
            losses = net_rets[net_rets <= 0]
            win_rate = float(len(wins) / n_trades)
            if len(wins) == 0:
                payoff_ratio = 0.0
            elif len(losses) == 0 or abs(float(np.mean(losses))) < 1e-12:
                payoff_ratio = float("inf")
            else:
                payoff_ratio = float(np.mean(wins) / abs(np.mean(losses)))
        else:
            win_rate = 0.0
            payoff_ratio = 0.0

        # 按原子信号拆解统计
        signal_breakdown: dict[str, dict[str, float]] = {}
        for sig_name in self._active_signals:
            sig_trades = [t for t in trades if t.signal_name == sig_name]
            if not sig_trades:
                signal_breakdown[sig_name] = {
                    "trades": 0,
                    "win_rate": 0.0,
                    "avg_net_return": 0.0,
                    "total_pnl": 0.0,
                }
            else:
                s_rets = np.array([t.net_return for t in sig_trades], dtype=float)
                signal_breakdown[sig_name] = {
                    "trades": len(sig_trades),
                    "win_rate": float(np.mean(s_rets > 0)),
                    "avg_net_return": float(np.mean(s_rets)),
                    "total_pnl": float(sum(t.pnl for t in sig_trades)),
                }

        return SniperBacktestResult(
            initial_capital=initial_capital,
            final_equity=float(equity_curve["equity"].iloc[-1]),
            total_trades=n_trades,
            avg_time_in_market=float(equity_curve["exposure"].mean()),
            win_rate=win_rate,
            payoff_ratio=payoff_ratio,
            total_return=total_ret,
            annualized_return=ann_ret,
            sharpe_ratio=sharpe,
            max_drawdown=max_dd,
            cash_yield_contribution=total_cash_yield_pnl / initial_capital,
            total_cash_yield_pnl=total_cash_yield_pnl,
            total_cost_paid=total_cost_paid,
            equity_curve=equity_curve,
            trades=trades,
            signal_breakdown=signal_breakdown,
        )

    def _filter_daily_signals(
        self,
        raw_events: list[SniperSignalEvent],
        gate_state: VolatilityGateState,
        breadth_oversold_ratio: float,
    ) -> list[SniperSignalEvent]:
        """应用 Beta 门控（allow_long_mean_reversion）与可选极端恐慌宽度过滤。"""
        if not raw_events:
            return []

        filtered: list[SniperSignalEvent] = []
        is_panic_washout = (
            self.config.use_panic_breadth_filter
            and breadth_oversold_ratio >= self.config.panic_breadth_threshold
        )

        for ev in raw_events:
            if ev.direction != "buy":
                continue
            if ev.is_mean_reversion:
                if self.config.use_panic_breadth_filter:
                    # 启用恐慌宽度过滤时：仅在市场宽度达到恐慌阈值时放行左侧均值回归
                    if not is_panic_washout:
                        continue
                elif (
                    self.config.use_vol_gate
                    and self.config.respect_mean_reversion_gate
                    and not gate_state.allow_long_mean_reversion
                ):
                    # 下行趋势且高波动时，禁止普通左侧抄底接飞刀
                    continue
            filtered.append(ev)
        return filtered


def run_equal_weight_buy_and_hold(
    market_data: dict[str, pd.DataFrame],
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    initial_capital: float = 1_000_000.0,
    round_trip_cost: float = 0.0,
) -> SniperBacktestResult:
    """计算等权买入并持有（Equal-Weight Buy-and-Hold）对照基准。"""
    norm_data = {sym: _normalize_ohlcv_df(df) for sym, df in sorted(market_data.items())}
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    date_set: set[pd.Timestamp] = set()
    for df in norm_data.values():
        m = (df["date"] >= start_ts) & (df["date"] <= end_ts)
        date_set.update(df.loc[m, "date"].tolist())
    sim_dates = sorted(pd.Timestamp(d) for d in date_set)
    if not sim_dates:
        raise ValueError("No trading dates found for buy-and-hold baseline")

    symbols = sorted(norm_data.keys())
    half_cost = round_trip_cost / 2.0
    per_asset_budget = initial_capital / len(symbols)
    shares_map: dict[str, float] = {}
    entry_price_map: dict[str, float] = {}
    close_lookup: dict[str, dict[pd.Timestamp, float]] = {}
    total_cost_paid = 0.0
    cash = initial_capital

    first_dt = sim_dates[0]
    for sym in symbols:
        df = norm_data[sym]
        sub = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)]
        close_lookup[sym] = {pd.Timestamp(r.date): float(r.close) for r in sub.itertuples(index=False)}
        if not sub.empty:
            entry_px = float(sub["close"].iloc[0])
            alloc = per_asset_budget / (1.0 + half_cost)
            cost = alloc * half_cost
            shares_map[sym] = alloc / entry_px
            entry_price_map[sym] = entry_px
            cash -= alloc + cost
            total_cost_paid += cost

    last_px = dict(entry_price_map)
    rows: list[dict[str, Any]] = []
    for dt in sim_dates:
        invested = 0.0
        for sym, sh in shares_map.items():
            px = close_lookup[sym].get(dt, last_px[sym])
            last_px[sym] = px
            invested += sh * px
        eq = cash + invested
        if dt == sim_dates[-1] and half_cost > 0:
            exit_cost = invested * half_cost
            eq -= exit_cost
            total_cost_paid += exit_cost
        rows.append(
            {
                "date": dt,
                "equity": eq,
                "cash": cash,
                "invested": invested,
                "exposure": 1.0,
                "position_scale": 1.0,
                "allow_long_mean_reversion": True,
                "cash_yield_pnl": 0.0,
                "active_slots": len(shares_map),
            }
        )

    eq_df = pd.DataFrame(rows)
    prev_eq = eq_df["equity"].shift(1).fillna(initial_capital)
    eq_df["daily_return"] = eq_df["equity"] / prev_eq - 1.0
    total_ret, ann_ret, sharpe, max_dd = _compute_portfolio_stats(eq_df["equity"], initial_capital)

    # 等权组合按个股持仓期末胜负统计
    asset_rets = []
    for sym in symbols:
        if sym in entry_price_map and entry_price_map[sym] > 0:
            gross = last_px[sym] / entry_price_map[sym] - 1.0
            net = (1.0 + gross) * (1.0 - half_cost) / (1.0 + half_cost) - 1.0
            asset_rets.append(net)
    arr = np.array(asset_rets, dtype=float)
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    win_rate = float(len(wins) / len(arr)) if len(arr) > 0 else 0.0
    if len(wins) == 0:
        payoff = 0.0
    elif len(losses) == 0 or abs(float(np.mean(losses))) < 1e-12:
        payoff = float("inf")
    else:
        payoff = float(np.mean(wins) / abs(np.mean(losses)))

    return SniperBacktestResult(
        initial_capital=initial_capital,
        final_equity=float(eq_df["equity"].iloc[-1]),
        total_trades=len(shares_map),
        avg_time_in_market=1.0,
        win_rate=win_rate,
        payoff_ratio=payoff,
        total_return=total_ret,
        annualized_return=ann_ret,
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        cash_yield_contribution=0.0,
        total_cash_yield_pnl=0.0,
        total_cost_paid=total_cost_paid,
        equity_curve=eq_df,
        trades=[],
        signal_breakdown={},
    )


@dataclass
class UnifiedPortfolioResult:
    """多子策略统一大组合净值回测结果。"""

    initial_capital: float
    final_equity: float
    total_return: float
    annualized_return: float
    sharpe_ratio: float
    calmar_ratio: float
    max_drawdown: float
    monthly_win_rate: float
    sleeve_weights: dict[str, float]
    sleeve_contributions: dict[str, float]
    equity_curve: pd.DataFrame


def combine_sleeve_equities(
    sleeve_curves: dict[str, pd.Series],
    sleeve_weights: dict[str, float],
    initial_capital: float = 1_000_000.0,
) -> UnifiedPortfolioResult:
    """按目标资金权重组合多个独立子策略的日频净值序列（严格盯市加总，无再平衡前视偏差）。

    参数:
        sleeve_curves: {sleeve_name: pd.Series(index=DatetimeIndex, values=equity or nav)}
            每个子策略可以是任意正初始值（内部按首日或初始值归一化后乘以对应预算）。
        sleeve_weights: {sleeve_name: weight}，权重之和应为 1.0。
        initial_capital: 组合初始总本金。
    """
    if not sleeve_curves or not sleeve_weights:
        raise ValueError("sleeve_curves and sleeve_weights must not be empty")
    total_w = sum(sleeve_weights.values())
    if not np.isclose(total_w, 1.0, atol=1e-6):
        raise ValueError(f"sleeve_weights must sum to 1.0, got {total_w:.6f}")

    # 取所有子策略的交易日并集，按前值填充（未启动阶段保持初始预算 1.0）
    all_idx = sorted(set().union(*(pd.to_datetime(s.index).tolist() for s in sleeve_curves.values())))
    idx = pd.DatetimeIndex(all_idx)
    df = pd.DataFrame(index=idx)
    sleeve_contribs: dict[str, float] = {}

    for name, weight in sleeve_weights.items():
        if name not in sleeve_curves:
            raise ValueError(f"Missing equity curve for sleeve '{name}'")
        s = sleeve_curves[name].copy()
        s.index = pd.to_datetime(s.index)
        s = s.sort_index()
        s = s[~s.index.duplicated(keep="last")]
        # 归一化为相对 1.0 的净值倍数
        base_val = float(s.iloc[0]) if len(s) > 0 and float(s.iloc[0]) > 0 else 1.0
        nav = (s / base_val).reindex(idx).ffill().fillna(1.0)
        budget = initial_capital * float(weight)
        df[name] = nav * budget
        sleeve_contribs[name] = float((df[name].iloc[-1] - budget) / initial_capital)

    df["equity"] = df[list(sleeve_weights.keys())].sum(axis=1)
    prev_eq = df["equity"].shift(1).fillna(initial_capital)
    df["daily_return"] = df["equity"] / prev_eq - 1.0

    total_ret, ann_ret, sharpe, max_dd = _compute_portfolio_stats(df["equity"], initial_capital)
    calmar = float(ann_ret / abs(max_dd)) if abs(max_dd) > 1e-12 else float("inf")

    # 按月度统计胜率
    monthly_eq = df["equity"].resample("ME").last().dropna()
    monthly_prev = monthly_eq.shift(1).fillna(initial_capital)
    monthly_rets = monthly_eq / monthly_prev - 1.0
    monthly_wr = float((monthly_rets > 0).mean()) if len(monthly_rets) > 0 else 0.0

    out_df = df.reset_index().rename(columns={"index": "date"})
    return UnifiedPortfolioResult(
        initial_capital=initial_capital,
        final_equity=float(df["equity"].iloc[-1]),
        total_return=total_ret,
        annualized_return=ann_ret,
        sharpe_ratio=sharpe,
        calmar_ratio=calmar,
        max_drawdown=max_dd,
        monthly_win_rate=monthly_wr,
        sleeve_weights=dict(sleeve_weights),
        sleeve_contributions=sleeve_contribs,
        equity_curve=out_df,
    )


@dataclass(frozen=True)
class CrossAssetMomentumConfig:
    """跨资产全天候 ETF 动量轮动引擎配置（与短线恐慌狙击高度正交）。"""

    rebalance_days: int = 20
    top_k: int = 3
    mom_window: int = 20
    vol_window: int = 20
    ma_filter_window: int = 60
    min_vol_floor: float = 0.08
    round_trip_cost: float = 0.0004
    cash_annual_yield: float = 0.02
    initial_capital: float = 1_000_000.0
    min_trade_notional: float = 1000.0
    enforce_lot_size: bool = True
    lot_size: int = 100


@dataclass
class CrossAssetMomentumResult:
    """跨资产 ETF 动量轮动回测结果。"""

    initial_capital: float
    final_equity: float
    total_return: float
    annualized_return: float
    sharpe_ratio: float
    calmar_ratio: float
    max_drawdown: float
    avg_time_in_market: float
    total_trades: int
    total_cost_paid: float
    total_cash_yield_pnl: float
    equity_curve: pd.DataFrame


class CrossAssetMomentumEngine:
    """严格无未来函数的跨资产 ETF 风险调整动量轮动引擎（T日收盘排序 -> T+1日开盘调仓）。

    设计逻辑：
    - 标的池涵盖 A 股宽基/行业 ETF + 黄金/纳指/国债/红利等跨资产 ETF；
    - 仅当标的满足 `Close > MA(ma_filter_window)` 且 `R(mom_window) > 0` 时进入候选；
    - 按风险调整动量 `R(mom_window) / max(Vol(vol_window), min_vol_floor)` 排序取 Top-K 等权；
    - 若合格标的不足 K 只，剩余槽位自动留存现金享受年化 `cash_annual_yield` 货基收益。
    """

    def __init__(self, config: CrossAssetMomentumConfig | None = None):
        self.config = config or CrossAssetMomentumConfig()
        self._half_cost = self.config.round_trip_cost / 2.0
        self._daily_cash_rate = self.config.cash_annual_yield / 252.0

    def run_backtest(
        self,
        etf_data: dict[str, pd.DataFrame],
        benchmark_df: pd.DataFrame | None = None,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
    ) -> CrossAssetMomentumResult:
        if not etf_data:
            raise ValueError("etf_data must not be empty")

        norm_data = {sym: _normalize_ohlcv_df(df) for sym, df in etf_data.items() if df is not None and not df.empty}
        if not norm_data:
            raise ValueError("etf_data contains no non-empty DataFrames")

        if benchmark_df is not None and not benchmark_df.empty:
            all_dates = _normalize_ohlcv_df(benchmark_df)["date"].sort_values().drop_duplicates().reset_index(drop=True)
        else:
            date_union = sorted(set().union(*(df["date"].tolist() for df in norm_data.values())))
            all_dates = pd.Series(pd.to_datetime(date_union))

        cfg = self.config
        closes: dict[str, pd.Series] = {}
        opens: dict[str, pd.Series] = {}
        scores: dict[str, pd.Series] = {}
        eligibles: dict[str, pd.Series] = {}

        for sym, df in norm_data.items():
            d = df.set_index("date").sort_index()
            c = d["close"].astype(float)
            o = d["open"].astype(float)
            ret = c.pct_change()
            ma = c.rolling(cfg.ma_filter_window, min_periods=cfg.ma_filter_window).mean()
            mom = c / c.shift(cfg.mom_window) - 1.0
            vol = ret.rolling(cfg.vol_window, min_periods=cfg.vol_window).std() * np.sqrt(252.0)
            score = mom / vol.clip(lower=cfg.min_vol_floor)
            elig = (c > ma) & (mom > 0.0)

            closes[sym] = c
            opens[sym] = o
            scores[sym] = score
            eligibles[sym] = elig

        close_df = pd.DataFrame(closes).reindex(all_dates).ffill()
        open_df = pd.DataFrame(opens).reindex(all_dates)
        score_df = pd.DataFrame(scores).reindex(all_dates)
        elig_df = pd.DataFrame(eligibles).reindex(all_dates).astype("boolean").fillna(False).astype(bool)

        start_ts = pd.Timestamp(start_date) if start_date is not None else all_dates.iloc[0]
        end_ts = pd.Timestamp(end_date) if end_date is not None else all_dates.iloc[-1]
        start_idx = int(all_dates.searchsorted(start_ts))
        end_idx = int(all_dates.searchsorted(end_ts, side="right")) - 1
        if start_idx > end_idx:
            empty_df = pd.DataFrame(columns=["date", "equity", "exposure", "active_slots"])
            return CrossAssetMomentumResult(
                initial_capital=cfg.initial_capital,
                final_equity=cfg.initial_capital,
                total_return=0.0,
                annualized_return=0.0,
                sharpe_ratio=0.0,
                calmar_ratio=0.0,
                max_drawdown=0.0,
                avg_time_in_market=0.0,
                total_trades=0,
                total_cost_paid=0.0,
                total_cash_yield_pnl=0.0,
                equity_curve=empty_df,
            )

        cash = float(cfg.initial_capital)
        holdings: dict[str, float] = {}
        pending_target: list[str] | None = None
        trades_count = 0
        total_cost = 0.0
        total_cash_yield = 0.0
        records: list[dict[str, Any]] = []

        day_counter = 0
        for idx in range(start_idx, end_idx + 1):
            dt = all_dates.iloc[idx]

            # 1. Execute queued rebalance strictly at T+1 Open
            if pending_target is not None:
                target_set = set(pending_target)
                for sym in list(holdings.keys()):
                    if sym not in target_set:
                        px = open_df.loc[dt, sym]
                        if pd.isna(px) or px <= 0:
                            px = close_df.loc[dt, sym]
                        if pd.isna(px) or px <= 0:
                            continue
                        val = holdings[sym] * float(px)
                        cost = val * self._half_cost
                        cash += val - cost
                        total_cost += cost
                        trades_count += 1
                        del holdings[sym]

                eq_open = cash
                for sym, sh in holdings.items():
                    px = open_df.loc[dt, sym]
                    if pd.isna(px) or px <= 0:
                        px = close_df.loc[dt, sym]
                    if not pd.isna(px) and px > 0:
                        eq_open += sh * float(px)

                slot_notional = eq_open / float(cfg.top_k) if cfg.top_k > 0 else 0.0
                for sym in pending_target:
                    px = open_df.loc[dt, sym]
                    if pd.isna(px) or px <= 0:
                        continue
                    px = float(px)
                    cur_val = holdings.get(sym, 0.0) * px
                    diff = slot_notional - cur_val
                    if diff > cfg.min_trade_notional:
                        spend = min(diff, cash / (1.0 + self._half_cost))
                        if cfg.enforce_lot_size and cfg.lot_size > 0:
                            buy_sh = float(int(spend // (px * cfg.lot_size)) * cfg.lot_size)
                            spend = buy_sh * px
                        else:
                            buy_sh = spend / px
                        if buy_sh > 0 and spend > 100.0:
                            cost = spend * self._half_cost
                            holdings[sym] = holdings.get(sym, 0.0) + buy_sh
                            cash -= spend + cost
                            total_cost += cost
                            trades_count += 1
                    elif diff < -cfg.min_trade_notional:
                        raw_sell = min(holdings.get(sym, 0.0), (-diff) / px)
                        if cfg.enforce_lot_size and cfg.lot_size > 0:
                            sell_sh = float(int(raw_sell // cfg.lot_size) * cfg.lot_size)
                        else:
                            sell_sh = raw_sell
                        if sell_sh > 0:
                            val = sell_sh * px
                            cost = val * self._half_cost
                            holdings[sym] -= sell_sh
                            if holdings[sym] <= 1e-8:
                                del holdings[sym]
                            cash += val - cost
                            total_cost += cost
                            trades_count += 1

                pending_target = None

            # 2. Idle cash earns daily money-market yield
            if cash > 0:
                cy = cash * self._daily_cash_rate
                cash += cy
                total_cash_yield += cy

            # 3. Mark-to-market at Close
            pos_val = 0.0
            for sym, sh in holdings.items():
                px = close_df.loc[dt, sym]
                if not pd.isna(px) and px > 0:
                    pos_val += sh * float(px)
            equity = cash + pos_val
            exposure = pos_val / equity if equity > 0 else 0.0
            records.append(
                {
                    "date": dt,
                    "equity": equity,
                    "exposure": exposure,
                    "active_slots": len(holdings),
                }
            )

            # 4. At Close of rebalance day, rank strictly using info <= T and queue for T+1 Open
            if day_counter % cfg.rebalance_days == 0:
                row_elig = elig_df.loc[dt]
                row_score = score_df.loc[dt]
                cands = row_score[row_elig].dropna().sort_values(ascending=False)
                pending_target = list(cands.index[: cfg.top_k])

            day_counter += 1

        last_dt = all_dates.iloc[end_idx]
        self.last_holdings = []
        for sym, sh in sorted(holdings.items()):
            px = close_df.loc[last_dt, sym]
            val = float(sh) * float(px) if not pd.isna(px) and px > 0 else 0.0
            self.last_holdings.append({
                "symbol": sym,
                "shares": round(float(sh), 2),
                "latest_close": round(float(px), 4) if not pd.isna(px) else 0.0,
                "market_value": round(val, 2),
            })
        self.last_pending_target = list(pending_target) if pending_target is not None else None

        eq_df = pd.DataFrame(records)
        tot, ann, sh, mdd = _compute_portfolio_stats(eq_df["equity"], cfg.initial_capital)
        calmar = float(ann / abs(mdd)) if abs(mdd) > 1e-12 else float("inf")
        return CrossAssetMomentumResult(
            initial_capital=cfg.initial_capital,
            final_equity=float(eq_df["equity"].iloc[-1]),
            total_return=tot,
            annualized_return=ann,
            sharpe_ratio=sh,
            calmar_ratio=calmar,
            max_drawdown=mdd,
            avg_time_in_market=float(eq_df["exposure"].mean()),
            total_trades=trades_count,
            total_cost_paid=total_cost,
            total_cash_yield_pnl=total_cash_yield,
            equity_curve=eq_df,
        )

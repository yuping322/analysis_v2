"""防御底仓 — 分红派生因子（4 个）

本文件汇总 dividend_yield_trailing 之外、与"分红持续性 / 增长 / 覆盖"相关的
截面因子，配合 events.DividendYieldTrailingFactor 一起构成防御底仓的分红子维度。

子因子列表:
- dividend_payout_ratio     最近 12 月现金分红 / 归母净利润 TTM
- dividend_consistency_3y   过去 3 年中实际分红年数 / 3
- dividend_growth_3y        最近 12 月每股分红 / 3 年前 12 月每股分红 - 1
- dividend_coverage         最近 12 月现金分红 / 经营性现金流 TTM

数据来源约定:
- get_dividend(symbol) -> DataFrame(index=ex_date, columns=[cash_dividend, ...])
  cash_dividend 已是「每股」口径，无需再除以总股本
- get_valuation(symbol) -> DataFrame, market_cap / total_shares
- get_finance_indicators(symbol) -> DataFrame, np_parent_company_owners_ttm /
  net_operate_cash_flow_ttm 等 TTM 指标
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.utils import safe_divide
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

__all__ = [
    "DividendConsistency3yFactor",
    "DividendCoverageFactor",
    "DividendGrowth3yFactor",
    "DividendPayoutRatioFactor",
    "build_dividend_ttm_panel",
]


# ── 工具 ───────────────────────────────────────────────────────────


def _trailing_12m_dps(div_df: pd.DataFrame, daily_index: pd.DatetimeIndex) -> pd.Series:
    """把每年若干次的不定期分红展铺为日频，并对 365D 滚动求和。

    返回与 daily_index 对齐的「过去 12 个月每股现金分红累计」序列。
    """
    if div_df is None or div_df.empty or "cash_dividend" not in div_df.columns:
        return pd.Series(np.nan, index=daily_index)

    cash = div_df["cash_dividend"].astype(float)
    if cash.empty:
        return pd.Series(np.nan, index=daily_index)

    full_idx = pd.date_range(cash.index.min(), cash.index.max(), freq="B")
    daily = cash.reindex(full_idx).fillna(0.0)
    trailing = daily.rolling(window="365D", min_periods=1).sum()
    return trailing.reindex(daily_index, method="ffill")


# ── dividend_payout_ratio ─────────────────────────────────────────


@FactorRegistry.register("dividend_payout_ratio", aliases=["分红比例", "dpr"])
class DividendPayoutRatioFactor(FactorBase):
    """分红比例：最近 12 月现金分红总额 / 归母净利润 TTM。"""

    name = "dividend_payout_ratio"
    category = "portfolio_dividend"
    description = "最近 12 月现金分红总额 / 归母净利润 TTM"
    detail = (
        "数据来源：get_dividend(cash_dividend) + get_valuation(total_shares) + "
        "get_finance_indicators(np_parent_company_owners_ttm)\n"
        "构造/计算方法：\n"
        "1. 用 365D 滚动把不定期现金分红展铺为日频、得到 12 月累计每股分红 DPS\n"
        "2. 总分红 = DPS × total_shares\n"
        "3. payout_ratio = 总分红 / np_parent_company_owners_ttm\n"
        "经济含义：衡量利润中实际派发给股东的比例；过低可能意味盈利质量或派现意愿弱，"
        "过高需警惕利润不可持续的高分红。\n"
        "符号处理：正值越高代表派息率越慷慨；负值通常出现在归母净利润为负的情形。\n"
        "缺失：现金分红、市值或归母净利润任一缺失时返回空 Series。\n"
        "使用场景/局限：作为防御底仓分红子维度的核心因子，建议与 dividend_yield_trailing "
        "和 dividend_consistency_3y 配合使用，单独使用易被一次性大额分红扭曲。"
    )
    min_history = 252

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count") or 252
        fetch_count = max(count + 365, 750)
        daily_df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if daily_df is None or daily_df.empty:
            return pd.Series(dtype=float)

        div_df = self.data_source.get_dividend(symbol)
        if div_df is None or div_df.empty:
            return pd.Series(dtype=float)

        val_df = self.data_source.get_valuation(symbol, end_date=end_date)
        if val_df is None or val_df.empty or "total_shares" not in val_df.columns:
            return pd.Series(dtype=float)

        fi_df = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        np_parent_col = None
        for cand in ("np_parent_company_owners_ttm", "net_profit_parent_company_ttm"):
            if fi_df is not None and not fi_df.empty and cand in fi_df.columns:
                np_parent_col = cand
                break
        if np_parent_col is None:
            return pd.Series(dtype=float)

        dps = _trailing_12m_dps(div_df, daily_df.index)
        shares = val_df["total_shares"].reindex(daily_df.index, method="ffill")
        np_parent = fi_df[np_parent_col].reindex(daily_df.index, method="ffill")

        total_div = safe_divide(dps * shares, 1.0)
        result = safe_divide(total_div, np_parent)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        # 退化为单股循环（dividend 数据形态异构，无 panel 优化空间）
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            try:
                s = self.compute(sym, end_date=end_date, **kwargs)
                if s is not None and not s.empty:
                    cols[sym] = s
            except Exception as exc:
                logger.debug("dividend_payout_ratio %s: %s", sym, exc)
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df


# ── dividend_consistency_3y ───────────────────────────────────────


@FactorRegistry.register("dividend_consistency_3y", aliases=["分红连续性3年", "dcon3y"])
class DividendConsistency3yFactor(FactorBase):
    """过去 3 年中实际有现金分红的自然年数 / 3。"""

    name = "dividend_consistency_3y"
    category = "portfolio_dividend"
    description = "过去 3 年中实际有现金分红的年数 / 3"
    detail = (
        "数据来源：get_dividend(cash_dividend)\n"
        "构造/计算方法：\n"
        "1. 取过去 3 个自然年（按 ex_date 所在年份）\n"
        "2. 每年是否至少存在一次 cash_dividend > 0 的事件\n"
        "3. consistency = 有分红的年数 / 3\n"
        "经济含义：反映分红政策的稳定性，连续 3 年分红通常代表公司有较稳的现金流"
        "支撑与回报股东意愿。\n"
        "符号处理：取值范围 [0, 1]，1 表示连续 3 年都有分红。\n"
        "缺失：过去 3 年无任何分红事件时返回 0；有数据但不足 3 年时按已有年数计算。\n"
        "使用场景/局限：剔除一次性高分红陷阱（如重组/卖资产）需要结合 dividend_coverage。"
    )
    min_history = 252

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count") or 252
        daily_df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=max(count + 30, 280), adjust="qfq"
        )
        if daily_df is None or daily_df.empty:
            return pd.Series(dtype=float)

        div_df = self.data_source.get_dividend(symbol)
        if div_df is None or div_df.empty or "cash_dividend" not in div_df.columns:
            return pd.Series(0.0, index=daily_df.index)

        cash = div_df["cash_dividend"].astype(float)
        cash = cash[cash > 0]
        if cash.empty:
            return pd.Series(0.0, index=daily_df.index)

        div_years = set(cash.index.year)

        end_ts = pd.Timestamp(end_date) if end_date else daily_df.index[-1]
        result = pd.Series(index=daily_df.index, dtype=float)
        for d in daily_df.index:
            window_years = [d.year, d.year - 1, d.year - 2]
            hits = sum(1 for y in window_years if y in div_years)
            result.loc[d] = hits / 3.0
            if d > end_ts:
                break

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            try:
                s = self.compute(sym, end_date=end_date, **kwargs)
                if s is not None and not s.empty:
                    cols[sym] = s
            except Exception as exc:
                logger.debug("dividend_consistency_3y %s: %s", sym, exc)
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df


# ── dividend_growth_3y ────────────────────────────────────────────


@FactorRegistry.register("dividend_growth_3y", aliases=["分红增长率3年", "dgr3y"])
class DividendGrowth3yFactor(FactorBase):
    """3 年每股分红增长率：(DPS_now / DPS_(t-3y) - 1)。"""

    name = "dividend_growth_3y"
    category = "portfolio_dividend"
    description = "近 12 月每股分红 / 3 年前 12 月每股分红 - 1"
    detail = (
        "数据来源：get_dividend(cash_dividend)\n"
        "构造/计算方法：\n"
        "1. 用 365D 滚动求和把分红展铺为日频 DPS_t\n"
        "2. 取 3 年前同窗口的 DPS_3y\n"
        "3. growth_3y = DPS_t / DPS_3y - 1（两端任一为零或缺失时为 NaN）\n"
        "经济含义：捕捉分红政策的成长性，3 年窗口足以平滑年度波动；高增长 + 高 payout "
        "通常意味着公司处于成熟期、利润向股东释放加速。\n"
        "符号处理：正值代表分红扩张，负值代表分红萎缩。\n"
        "缺失：DPS_3y 为 0 或缺失时返回 NaN（IPO 不满 3 年天然会有此情况）。\n"
        "使用场景/局限：防御底仓分红子维度的成长分量，需配合 payout_ratio 防止高增长"
        "是基数过低造成。"
    )
    min_history = 252

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count") or 252
        fetch_count = max(count + 365 * 3 + 30, 1500)
        daily_df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if daily_df is None or daily_df.empty:
            return pd.Series(dtype=float)

        div_df = self.data_source.get_dividend(symbol)
        if div_df is None or div_df.empty or "cash_dividend" not in div_df.columns:
            return pd.Series(dtype=float)

        cash = div_df["cash_dividend"].astype(float)
        if cash.empty:
            return pd.Series(dtype=float)

        full_idx = pd.date_range(cash.index.min(), cash.index.max(), freq="B")
        daily_cash = cash.reindex(full_idx).fillna(0.0)
        trailing = daily_cash.rolling(window="365D", min_periods=1).sum()

        aligned_now = trailing.reindex(daily_df.index, method="ffill")
        # 3 年前同期窗口：把 trailing 向前平移 3 年的交易日数
        shift_n = 252 * 3  # ≈ 3 年的交易日数
        aligned_3y = trailing.shift(shift_n).reindex(daily_df.index, method="ffill")

        result = safe_divide(aligned_now, aligned_3y) - 1.0

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            try:
                s = self.compute(sym, end_date=end_date, **kwargs)
                if s is not None and not s.empty:
                    cols[sym] = s
            except Exception as exc:
                logger.debug("dividend_growth_3y %s: %s", sym, exc)
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df


# ── dividend_coverage ─────────────────────────────────────────────


@FactorRegistry.register("dividend_coverage", aliases=["分红覆盖率", "dcoverage"])
class DividendCoverageFactor(FactorBase):
    """分红覆盖率：最近 12 月现金分红 / 经营性现金流 TTM。"""

    name = "dividend_coverage"
    category = "portfolio_dividend"
    description = "最近 12 月现金分红 / 经营性现金流 TTM"
    detail = (
        "数据来源：get_dividend(cash_dividend) + get_valuation(total_shares) + "
        "get_finance_indicators(net_operate_cash_flow_ttm)\n"
        "构造/计算方法：\n"
        "1. 12 月累计现金分红总额（每股 × 总股本）\n"
        "2. coverage = 总额 / net_operate_cash_flow_ttm\n"
        "经济含义：衡量分红对经营性现金流的占用率。<30% 通常代表分红可持续；"
        "50%-70% 需观察利润含金量；>100% 则分红已开始消耗本金，需警惕。\n"
        "符号处理：取值范围通常 [0, 1]，越低代表分红现金安全垫越厚。\n"
        "缺失：现金流为 0 或负时返回 NaN（覆盖率为负或无穷大不具经济意义）。\n"
        "使用场景/局限：防御底仓分红子维度的稳健性分量，用于剔除高分红陷阱。"
    )
    min_history = 252

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count") or 252
        fetch_count = max(count + 365, 750)
        daily_df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if daily_df is None or daily_df.empty:
            return pd.Series(dtype=float)

        div_df = self.data_source.get_dividend(symbol)
        val_df = self.data_source.get_valuation(symbol, end_date=end_date)
        if div_df is None or div_df.empty or val_df is None or val_df.empty:
            return pd.Series(dtype=float)
        if "total_shares" not in val_df.columns:
            return pd.Series(dtype=float)

        fi_df = self.data_source.get_finance_indicators(symbol, end_date=end_date)
        ocf_col = None
        for cand in (
            "net_operate_cash_flow_ttm",
            "ocf_ttm",
            "operating_cash_flow_per_share_ttm",
        ):
            if fi_df is not None and not fi_df.empty and cand in fi_df.columns:
                ocf_col = cand
                break
        if ocf_col is None:
            return pd.Series(dtype=float)

        dps = _trailing_12m_dps(div_df, daily_df.index)
        shares = val_df["total_shares"].reindex(daily_df.index, method="ffill")
        ocf = fi_df[ocf_col].reindex(daily_df.index, method="ffill")

        total_div = dps * shares
        result = safe_divide(total_div, ocf)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            try:
                s = self.compute(sym, end_date=end_date, **kwargs)
                if s is not None and not s.empty:
                    cols[sym] = s
            except Exception as exc:
                logger.debug("dividend_coverage %s: %s", sym, exc)
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df


# ── Panel-level TTM construction (for evaluation) ──────────────


def build_dividend_ttm_panel(
    cache_dir: str = "data_cache",
    close: pd.DataFrame | None = None,
    start_date: str = "2020-01-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    """从 meta/dividend/ 重建完整的分红 TTM 收益率面板。

    不依赖 stock_valuation.dv_ttm（仅34天的瓶颈字段）。
    分红 TTM = trailing 12-month 每股现金分红 / 收盘价
    """
    from analysis_v2.core import FactorCache

    base = Path(cache_dir) / "market_data" / "meta" / "dividend"
    if not base.exists():
        logger.warning("[DividendTTM] meta/dividend not found at %s", base)
        return pd.DataFrame()

    # ── 1. 加载所有分红事件（走 FactorCache.load_meta_panel，partition_key=ex_date）──
    parts = FactorCache(cache_dir).load_meta_panel(
        "dividend",
        None,
        None,
        ignore_partition=True,
        partition_key="ex_date",
    )
    if not isinstance(parts, dict) or not parts:
        logger.warning("[DividendTTM] No dividend event files found")
        return pd.DataFrame()

    div_parts = []
    for ex_date_str, df in parts.items():
        if df is None or df.empty:
            continue
        sub = df.copy()
        # ex_date 来自分区目录名，需注入为列（Hive 风格）
        if "ex_date" not in sub.columns:
            sub["ex_date"] = ex_date_str
        div_parts.append(sub)
    all_div = pd.concat(div_parts, ignore_index=True)
    all_div["ex_date"] = pd.to_datetime(all_div["ex_date"])
    all_div = all_div.dropna(subset=["cash_dividend"])
    all_div = all_div[all_div["cash_dividend"] > 0]
    logger.info(
        "[DividendTTM] Loaded %d events for %d symbols (%s ~ %s)",
        len(all_div),
        all_div["symbol"].nunique(),
        all_div["ex_date"].min().strftime("%Y-%m-%d"),
        all_div["ex_date"].max().strftime("%Y-%m-%d"),
    )

    # ── 2. 构建逐 stock 的 TTM 序列并组装面板 ──
    ttm_dict = {}
    symbols = all_div["symbol"].unique()
    for sym in symbols:
        sdf = all_div[all_div["symbol"] == sym][["ex_date", "cash_dividend"]]
        sdf = sdf.set_index("ex_date").sort_index()
        sdf = sdf.resample("B").asfreq().fillna(0.0)
        ttm = sdf["cash_dividend"].rolling(window=252, min_periods=60).sum()
        ttm_dict[sym] = ttm

    # ── 3. 合成为面板并除权 ──
    panel = pd.DataFrame(ttm_dict)
    panel.index = (
        panel.index.tz_localize(None) if panel.index.tz is not None else panel.index
    )
    logger.info("[DividendTTM] Panel shape before division: %s", panel.shape)
    logger.info(
        "[DividendTTM] Non-NaN cells: %.1f%%",
        panel.notna().sum().sum() / panel.size * 100,
    )

    if close is not None:
        close_idx = close.index if hasattr(close, "index") else panel.index
        close_cols = close.columns if hasattr(close, "columns") else panel.columns
        panel_adj = panel.reindex(index=close_idx, columns=close_cols)
        aligned_close = close.reindex(index=panel_adj.index, columns=panel_adj.columns)
        dv_ttm = panel_adj / aligned_close.replace(0, np.nan)
        dv_ttm = dv_ttm.where(np.isfinite(dv_ttm), np.nan)
        logger.info(
            "[DividendTTM] Final panel shape: %s, %.1f%% non-NaN",
            dv_ttm.shape,
            dv_ttm.notna().sum().sum() / dv_ttm.size * 100,
        )
        return dv_ttm

    return panel

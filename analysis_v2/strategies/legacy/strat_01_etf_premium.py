"""Strat01_ETF_Premium — ETF 折价溢价套利策略。

移植自 JoinQuant「76 ETF基金溢价高收益低回测策略 改进版」
（原文 https://www.joinquant.com/post/33636 ，作者：发锅，修订：王巨明）。

核心思路
--------
1. 每个交易日扫描全部 ETF 的二级市场价 + 基金净值（NAV），
   计算 ``premium = price / NAV - 1``（折价 < 0，溢价 > 0）。
2. **买入**：折价幅度 ≤ ``-least_premium%`` 的 ETF 中折价最大的前
   ``max_hold`` 只，等权持有。
3. **卖出**：持仓中不再满足折价条件的 ETF 全部清仓。
4. ``least_premium`` 起步 2.5%，无符合条件标的时自适应放松至 1.5%。

适配说明
--------
- 不再爬 eastmoney 实时净值；改用本地 ``data_cache/market_data/daily/etf_hist``
  里的 OHLCV 与 ``data_cache/market_data/daily/fund_nav`` 里的 NAV。
- 信号 / 权重接口沿用 :class:`BaseStrategy` 的
  :meth:`generate_signals` / :meth:`get_weights`。
- 全量回测由比较脚本通过逐日调用
  :meth:`generate_signals` + :meth:`get_weights` 驱动。
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from analysis_v2.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)

# 项目根
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_ETF_HIST_DIR = _PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "etf_hist"
_FUND_NAV_DIR = _PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "fund_nav"


# ---------------------------------------------------------------------------
# Panel loaders — single-partition safe (避免 date 字段类型不一致的合并错误)
# ---------------------------------------------------------------------------


def _load_etf_hist_panel(
    start: str,
    end: str,
    column: str = "close",
) -> pd.DataFrame:
    """扫描 ``etf_hist`` 分区，返回 ``DataFrame(date × etf_code)`` 单列面板。

    每个分区单独读取，避免 pyarrow 在合并 date 字段时遇到
    ``date32[day] vs dictionary<string>`` 类型冲突。
    """
    if not _ETF_HIST_DIR.exists():
        logger.warning("ETF hist dir not found: %s", _ETF_HIST_DIR)
        return pd.DataFrame()

    s_dt = pd.to_datetime(start)
    e_dt = pd.to_datetime(end)
    records: list[pd.DataFrame] = []

    for fp in sorted(f for f in _ETF_HIST_DIR.glob("*.parquet") if f.is_file() and not f.name.endswith(".tmp")):
        try:
            df = pd.read_parquet(fp, columns=["date", "etf_code", column, "amount"])
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= s_dt) & (df["date"] <= e_dt)]
            if not df.empty:
                records.append(df[["date", "etf_code", column, "amount"]])
        except Exception as e:
            logger.debug("Skip %s: %s", fp, e)
    for pdir in sorted(_ETF_HIST_DIR.glob("date=*")):
        try:
            dt = pd.to_datetime(pdir.name.replace("date=", ""))
        except ValueError:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        for fp in pdir.glob("*.parquet"):
            try:
                df = pd.read_parquet(fp, columns=["etf_code", column, "amount"])
                df["date"] = dt
                records.append(df[["date", "etf_code", column, "amount"]])
            except Exception as e:
                logger.debug("Skip %s: %s", fp, e)
                continue

    if not records:
        return pd.DataFrame()

    raw = pd.concat(records, ignore_index=True)
    raw["etf_code"] = raw["etf_code"].str.upper()
    panel = raw.pivot_table(
        index="date", columns="etf_code", values=column, aggfunc="first"
    ).sort_index()
    amount_panel = raw.pivot_table(
        index="date", columns="etf_code", values="amount", aggfunc="first"
    ).sort_index()
    # stash amount as attribute for downstream filtering
    panel.attrs["amount"] = amount_panel
    return panel


def _load_fund_nav_panel(start: str, end: str) -> pd.DataFrame:
    """扫描 ``fund_nav`` 分区，返回 ``DataFrame(date × fund_code)`` NAV 面板。"""
    if not _FUND_NAV_DIR.exists():
        logger.warning("Fund NAV dir not found: %s", _FUND_NAV_DIR)
        return pd.DataFrame()

    s_dt = pd.to_datetime(start)
    e_dt = pd.to_datetime(end)
    records: list[pd.DataFrame] = []

    for fp in sorted(f for f in _FUND_NAV_DIR.glob("*.parquet") if f.is_file() and not f.name.endswith(".tmp")):
        try:
            df = pd.read_parquet(fp, columns=["date", "fund_code", "nav"])
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= s_dt) & (df["date"] <= e_dt)]
            if not df.empty:
                records.append(df[["date", "fund_code", "nav"]])
        except Exception as e:
            logger.debug("Skip %s: %s", fp, e)
    for pdir in sorted(_FUND_NAV_DIR.glob("date=*")):
        try:
            dt = pd.to_datetime(pdir.name.replace("date=", ""))
        except ValueError:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        for fp in pdir.glob("*.parquet"):
            try:
                df = pd.read_parquet(fp, columns=["fund_code", "nav"])
                df["date"] = dt
                records.append(df[["date", "fund_code", "nav"]])
            except Exception as e:
                logger.debug("Skip %s: %s", fp, e)
                continue

    if not records:
        return pd.DataFrame()

    raw = pd.concat(records, ignore_index=True)
    raw["fund_code"] = raw["fund_code"].str.upper()
    return raw.pivot_table(
        index="date", columns="fund_code", values="nav", aggfunc="first"
    ).sort_index()


def compute_premium_panel(
    start: str,
    end: str,
) -> pd.DataFrame:
    """计算 ``DataFrame(date × etf_code)`` 的溢价率（小数，0.01 = 1%）。"""
    close = _load_etf_hist_panel(start, end, "close")
    nav = _load_fund_nav_panel(start, end)
    if close.empty or nav.empty:
        return pd.DataFrame()

    # 对齐索引/列：只保留同时有行情和净值的 ETF
    common_dates = close.index.intersection(nav.index)
    common_cols = close.columns.intersection(nav.columns)
    if len(common_dates) == 0 or len(common_cols) == 0:
        logger.warning(
            "No overlap between ETF hist and fund NAV: dates=%d cols=%d",
            len(common_dates),
            len(common_cols),
        )
        return pd.DataFrame()

    close = close.loc[common_dates, common_cols]
    nav = nav.loc[common_dates, common_cols]

    # NAV 是 T 日收盘后公布，T 日盘中无法获知；用前一日 NAV 作为当下可获取的净值
    nav_known = nav.shift(1)
    premium = close / nav_known - 1.0

    # 过滤异常值（|premium| > 30% 视为脏数据/分红未复权）
    return premium.where(premium.abs() < 0.30)


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------


class Strat01_ETF_Premium(BaseStrategy):
    """ETF 折价溢价套利策略。

    每个交易日：
      1. 计算 ETF 折价率（``premium = close / prev_nav - 1``）
      2. 过滤流动性（昨日成交额 ≥ ``min_amount``）
      3. 选择折价最大（``premium`` 最负）且 ``premium < -least_premium%`` 的
         前 ``max_hold`` 只
      4. 等权持仓；不在选中的当前持仓全部清仓
      5. 若当日无符合条件标的，``least_premium`` 自适应放松（最低 1.5%）

    参数
    -----
    max_hold : int
        最大同时持有 ETF 数量（JoinQuant 默认 2）。
    least_premium : float
        触发买入所需的最小折价幅度（百分数，2.5 表示 2.5%）。缺省 2.5。
    min_premium_floor : float
        自适应放松的下限（百分数）。缺省 1.5。
    relax_step : float
        每日无标的后放松步长（百分数）。缺省 0.15。
    min_amount : float
        流动性过滤门槛（昨日成交额，单位元）。缺省 1e7。
    commission : float
        单边手续费率（用于回测净值扣除）。缺省 0.00025。
    """

    name: str = "Strat01_ETF_Premium"
    version: str = "1.0.0"
    author: str = "JoinQuant-port"
    description: str = (
        "ETF 折价溢价套利：买入折价最大且 < -least_premium% 的 ETF，等权持有"
    )
    tags: list[str] = ["etf", "premium", "arbitrage"]

    def __init__(
        self,
        max_hold: int = 2,
        least_premium: float = 2.5,
        min_premium_floor: float = 1.5,
        relax_step: float = 0.15,
        min_amount: float = 1.0e7,
        commission: float = 0.00025,
    ) -> None:
        self.max_hold = max_hold
        self.least_premium = least_premium
        self.min_premium_floor = min_premium_floor
        self.relax_step = relax_step
        self.min_amount = min_amount
        self.commission = commission
        # state
        self._premium_panel: pd.DataFrame | None = None
        self._amount_panel: pd.DataFrame | None = None
        self._current_least_premium: float = least_premium
        self._config: dict = {}

    # -- lifecycle -------------------------------------------------------

    def on_init(self, config: dict) -> None:
        super().on_init(config)
        start = config.get("start")
        end = config.get("end")
        if start and end:
            self._premium_panel = compute_premium_panel(start, end)
            close_panel = _load_etf_hist_panel(start, end, "close")
            self._amount_panel = (
                close_panel.attrs.get("amount") if not close_panel.empty else None
            )
        for k, v in config.items():
            if hasattr(self, k):
                setattr(self, k, v)
        self._current_least_premium = self.least_premium

    # -- selection -------------------------------------------------------

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """从一行 premium 数据生成 0/1 信号。

        ``factor`` 应是某日的 ``premium`` 序列（index=etf_code，值=溢价率小数）。
        会优先使用 kwargs 里的 ``amount``（成交额序列）做流动性过滤。
        """
        least_pct = kwargs.get("least_premium", self._current_least_premium) / 100.0
        max_hold = kwargs.get("max_hold", self.max_hold)
        amount: pd.Series | None = kwargs.get("amount")
        min_amount = kwargs.get("min_amount", self.min_amount)

        # 仅保留有效折价（NaN 视为不可交易）
        valid = factor.dropna()
        if amount is not None:
            liquid = amount.reindex(valid.index).dropna()
            liquid = liquid[liquid >= min_amount]
            valid = valid.reindex(liquid.index).dropna()
        if valid.empty:
            return pd.Series(0, index=factor.index, dtype=float)

        # 仅保留折价超过阈值的标的（折价即 premium < -threshold）
        threshold = -least_pct
        discounted = valid[valid < threshold]
        if discounted.empty:
            return pd.Series(0, index=factor.index, dtype=float)

        # 折价最大（premium 最负）的前 max_hold 只
        selected = discounted.nsmallest(min(max_hold, len(discounted))).index
        signals = pd.Series(0.0, index=factor.index)
        signals[selected] = 1.0
        return signals

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """等权分配。"""
        selected = signals[signals > 0]
        if selected.empty:
            return pd.Series(0.0, index=signals.index)
        return pd.Series(1.0 / len(selected), index=selected.index).reindex(
            signals.index, fill_value=0.0
        )

    # Backtesting is performed by the shared engine (ADR-0004): drive
    # generate_signals()/get_weights() day-by-day upstream (e.g. via the
    # BaseStrategyAdapter) to build a weight matrix, then pass it to
    # analysis_v2.backtesting.run_strategy_backtest — not a bespoke run().


# Self-registration in strategies.__init__ (deferred to avoid
# circular imports — strat_01 imports from strategies.base).

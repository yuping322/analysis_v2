"""共识修正因子 — 分析师一致预期修正幅度

共 4 个因子，均继承 FactorBase，category="sentiment"：

    consensus_eps_revision_5d      近5日EPS一致预期修正幅度
    consensus_eps_revision_20d     近20日EPS一致预期修正幅度
    consensus_coverage_change_20d  覆盖机构数变化
    consensus_dispersion_change_20d 分析师分歧度变化

数据来源：data_download/consensus_snapshot.py 生成的每日快照 Parquet
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import ClassVar

import duckdb
import numpy as np
import pandas as pd

from ..core.config import CONSENSUS_SNAPSHOT_DIR
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)


def _load_consensus_snapshot(date: str) -> pd.DataFrame:
    """用 DuckDB 读取指定日期的分析师预期快照

    格式: data_cache/consensus_snapshots/date=YYYY-MM-DD/analyst_forecast.parquet

    返回 DataFrame: symbol, eps_mean, eps_min, eps_max, num_analysts
    快照不存在时返回空 DataFrame。
    """
    snap_dir = Path(CONSENSUS_SNAPSHOT_DIR)
    date_partition = f"date={date}"
    snap_path = snap_dir / date_partition / "analyst_forecast.parquet"

    if not snap_path.exists():
        return pd.DataFrame()

    try:
        con = duckdb.connect()
        result = con.execute(
            "SELECT symbol, eps_mean, eps_min, eps_max, num_analysts "
            f"FROM read_parquet('{snap_path}')"
        ).fetchdf()
        con.close()
        return result
    except Exception as e:
        logger.debug("Failed to read snapshot %s: %s", snap_path, e)
        return pd.DataFrame()


def _find_nearest_snapshot_date(target_date: str, max_lookback_days: int = 5) -> str | None:
    """向前查找最近（含 target_date）的快照日期"""
    from datetime import datetime, timedelta

    target = datetime.strptime(target_date, "%Y-%m-%d")
    snap_dir = Path(CONSENSUS_SNAPSHOT_DIR)
    for offset in range(max_lookback_days + 1):
        check = target - timedelta(days=offset)
        ds = check.strftime("%Y-%m-%d")
        if (snap_dir / f"date={ds}" / "analyst_forecast.parquet").exists():
            return ds
    return None


def _find_past_snapshot_date(base_date: str, lookback_days: int) -> str | None:
    """查找过去 lookback_days 附近存在的快照日期"""
    from datetime import datetime, timedelta

    target = datetime.strptime(base_date, "%Y-%m-%d") - timedelta(days=lookback_days)
    # 在 target -2 ~ +2 范围内找
    snap_dir = Path(CONSENSUS_SNAPSHOT_DIR)
    for offset in range(-2, 3):
        check = target + timedelta(days=offset)
        ds = check.strftime("%Y-%m-%d")
        if (snap_dir / f"date={ds}" / "analyst_forecast.parquet").exists():
            return ds
    return _find_nearest_snapshot_date(target.strftime("%Y-%m-%d"), max_lookback_days=5)


class ConsensusRevisionFactor(FactorBase):
    """共识修正因子基类 — 从历史快照计算分析师预期变化"""

    name: str = ""
    category: str = "sentiment"
    error_policy: ClassVar[str] = "tolerant"

    def __init__(
        self,
        name: str,
        lookback_days: int,
        metric: str,
    ):
        super().__init__()
        self.name = name
        self._lookback = lookback_days
        self._metric = metric

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        """计算单股票的共识修正因子值"""
        # 委托给 compute_batch 来实现
        result = self.compute_batch([symbol], end_date=end_date, **kwargs)
        if symbol in result.columns:
            return result[symbol]
        return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """批量计算共识修正因子

        1. 读取当期快照和过去快照
        2. 计算各类指标的变化
        3. 返回 DataFrame（index=date, columns=symbols）
        """
        import pandas as pd

        if not end_date:
            end_date = pd.Timestamp.today().strftime("%Y-%m-%d")

        # 查找当期快照（注意：当期快照可能还没有；向前找最近）
        now_date = _find_nearest_snapshot_date(end_date)
        if now_date is None:
            logger.debug("No snapshot found near %s", end_date)
            return pd.DataFrame()

        # 查找过去快照
        past_date = _find_past_snapshot_date(now_date, self._lookback)
        if past_date is None:
            logger.debug(
                "No past snapshot %d days before %s", self._lookback, now_date,
            )
            return pd.DataFrame()

        df_now = _load_consensus_snapshot(now_date)
        df_past = _load_consensus_snapshot(past_date)

        if df_now.empty or df_past.empty:
            return pd.DataFrame()

        # 合并
        merged = df_now.merge(
            df_past,
            on="symbol",
            suffixes=("_now", "_past"),
            how="outer",
        )

        # 只保留请求的 symbols
        merged = merged[merged["symbol"].isin(symbols)]

        if self._metric == "eps_revision":
            # (eps_mean_t - eps_mean_{t-past}) / |eps_mean_{t-past}|
            numerator = merged["eps_mean_now"] - merged["eps_mean_past"]
            denominator = merged["eps_mean_past"].abs()
            # 除零保护
            values = numerator / denominator.replace(0, np.nan)

        elif self._metric == "coverage_change":
            # num_analysts_t - num_analysts_{t-past}
            values = merged["num_analysts_now"] - merged["num_analysts_past"]

        elif self._metric == "dispersion_change":
            # dispersion_t - dispersion_{t-past}
            # dispersion = (eps_max - eps_min) / |eps_mean|
            disp_now = (
                (merged["eps_max_now"] - merged["eps_min_now"])
                / merged["eps_mean_now"].abs().replace(0, np.nan)
            )
            disp_past = (
                (merged["eps_max_past"] - merged["eps_min_past"])
                / merged["eps_mean_past"].abs().replace(0, np.nan)
            )
            values = disp_now - disp_past

        else:
            logger.warning("Unknown metric: %s", self._metric)
            return pd.DataFrame()

        result = pd.DataFrame(
            {row["symbol"]: values.iloc[i] for i, (_, row) in enumerate(merged.iterrows())},
            index=[pd.Timestamp(now_date)],
        )
        # 填充缺失 symbols（不在快照中的）为 NaN
        for sym in symbols:
            if sym not in result.columns:
                result[sym] = np.nan
        return result[symbols]

    def __repr__(self) -> str:
        return (
            f"ConsensusRevisionFactor(name={self.name}, "
            f"lookback={self._lookback}, metric={self._metric})"
        )


# ── 注册 4 个因子 ───────────────────────────────────────────────────

@FactorRegistry.register("consensus_eps_revision_5d")
class ConsensusEpsRevision5d(ConsensusRevisionFactor):
    name = "consensus_eps_revision_5d"
    category = "sentiment"
    description = "近5日EPS一致预期修正幅度"
    detail = (
        "数据来源：分析师一致预期快照 (consensus_snapshots)\n"
        "构造方法：(eps_mean_t - eps_mean_{t-5}) / |eps_mean_{t-5}|\n"
        "经济含义：分析师在最近5日内对EPS预期的上调/下调幅度\n"
        "使用场景：财报季前后识别共识转变"
    )

    def __init__(self):
        super().__init__(name="consensus_eps_revision_5d", lookback_days=5, metric="eps_revision")


@FactorRegistry.register("consensus_eps_revision_20d")
class ConsensusEpsRevision20d(ConsensusRevisionFactor):
    name = "consensus_eps_revision_20d"
    category = "sentiment"
    description = "近20日EPS一致预期修正幅度"

    def __init__(self):
        super().__init__(
            name="consensus_eps_revision_20d", lookback_days=20, metric="eps_revision",
        )


@FactorRegistry.register("consensus_coverage_change_20d")
class ConsensusCoverageChange20d(ConsensusRevisionFactor):
    name = "consensus_coverage_change_20d"
    category = "sentiment"
    description = "近20日覆盖机构数变化"
    detail = (
        "数据来源：分析师一致预期快照 (consensus_snapshots)\n"
        "构造方法：num_analysts_t - num_analysts_{t-20}\n"
        "经济含义：分析师关注度的增加/减少\n"
        "说明：正值表示有新的分析师开始覆盖该股票"
    )

    def __init__(self):
        super().__init__(
            name="consensus_coverage_change_20d",
            lookback_days=20,
            metric="coverage_change",
        )


@FactorRegistry.register("consensus_dispersion_change_20d")
class ConsensusDispersionChange20d(ConsensusRevisionFactor):
    name = "consensus_dispersion_change_20d"
    category = "sentiment"
    description = "近20日分析师分歧度变化"
    detail = (
        "数据来源：分析师一致预期快照 (consensus_snapshots)\n"
        "构造方法：(eps_max-eps_min)/|eps_mean| 的变化量\n"
        "经济含义：分析师分歧的缩小（负值）或扩大（正值）\n"
        "说明：负值 = 分歧缩小 = 共识增强，是积极信号"
    )

    def __init__(self):
        super().__init__(
            name="consensus_dispersion_change_20d",
            lookback_days=20,
            metric="dispersion_change",
        )

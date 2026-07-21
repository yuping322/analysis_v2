"""共识修正因子 — 分析师一致预期修正幅度

共 4 个因子，均继承 FactorBase，category="sentiment"：

    consensus_eps_revision_5d      近5日EPS一致预期修正幅度
    consensus_eps_revision_20d     近20日EPS一致预期修正幅度
    consensus_coverage_change_20d  覆盖机构数变化
    consensus_dispersion_change_20d 分析师分歧度变化

数据来源：data_download/consensus_snapshot.py 生成的每日快照 Parquet
单文件读取（date=YYYY-MM-DD/analyst_forecast.parquet），不走分区遍历。

注：consensus_snapshots 暂未接入 FactorCache.load_meta_panel，
    文件存在性检查通过一次性 _prime_snapshot_index() 索引缓存，
    避免每次 compute_batch 都 .exists() 探盘。后续接入 FactorCache 后可删。
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd

from ..core.config import CONSENSUS_SNAPSHOT_DIR
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)


def _load_consensus_snapshot(date: str) -> pd.DataFrame:
    """读取指定日期的分析师预期快照。

    格式: data_cache/consensus_snapshots/date=YYYY-MM-DD/analyst_forecast.parquet

    返回 DataFrame: symbol, eps_mean, eps_min, eps_max, num_analysts
    快照不存在时返回空 DataFrame。
    注：单文件读取（非分区遍历），用 pd.read_parquet 而非 DuckDB。
    """
    snap_dir = Path(CONSENSUS_SNAPSHOT_DIR)
    snap_path = snap_dir / f"date={date}" / _SNAPSHOT_FILENAME

    if date not in _list_snapshot_dates(snap_dir):
        return pd.DataFrame()

    try:
        return pd.read_parquet(
            snap_path,
            columns=["symbol", "eps_mean", "eps_min", "eps_max", "num_analysts"],
        )
    except Exception as e:
        logger.debug("Failed to read snapshot %s: %s", snap_path, e)
        return pd.DataFrame()


_SNAPSHOT_FILENAME = "analyst_forecast.parquet"


def _list_snapshot_dates(snap_dir: Path | None = None) -> set[str]:
    """返回快照根目录下已存在快照的日期集合。

    注意：仅扫描顶层 date=YYYY-MM-DD 目录，不深入子目录；
    每次现算以尊重 monkeypatch（测试用 tmp_path 替换 CONSENSUS_SNAPSHOT_DIR）。
    调用方命中日期后再 pd.read_parquet 读单文件（不走分区遍历）。
    """
    if snap_dir is None:
        snap_dir = Path(CONSENSUS_SNAPSHOT_DIR)
    if not snap_dir.exists():
        return set()
    index: set[str] = set()
    for child in snap_dir.iterdir():
        if child.is_dir() and child.name.startswith("date="):
            ds = child.name[len("date=") :]
            if (child / _SNAPSHOT_FILENAME).exists():
                index.add(ds)
    return index


def _find_snapshot_date(
    target_date: str,
    direction: str = "backward",
    window_days: int = 5,
) -> str | None:
    """在窗口内查找已存在的快照日期。

    Args:
        target_date: 锚点日期 YYYY-MM-DD
        direction: ``"backward"``（向前回溯）或 ``"forward"``（向后看）
        window_days: 搜索窗口天数
    """
    target = datetime.strptime(target_date, "%Y-%m-%d")
    index = _list_snapshot_dates()
    step = 1 if direction == "forward" else -1
    for offset in range(window_days + 1):
        check = target + timedelta(days=offset * step)
        ds = check.strftime("%Y-%m-%d")
        if ds in index:
            return ds
    return None


def _find_nearest_snapshot_date(
    target_date: str, max_lookback_days: int = 5
) -> str | None:
    """向前查找最近（含 target_date）的快照日期（向后兼容包装）"""
    return _find_snapshot_date(
        target_date, direction="backward", window_days=max_lookback_days
    )


def _find_past_snapshot_date(base_date: str, lookback_days: int) -> str | None:
    """查找过去 lookback_days 附近存在的快照日期（向后兼容包装）

    先在 [lookback-2, lookback+2] 范围内精确匹配；找不到再向前回溯 5 天。
    """
    target = (
        datetime.strptime(base_date, "%Y-%m-%d") - timedelta(days=lookback_days)
    ).strftime("%Y-%m-%d")
    # 先 ±2 天精确匹配
    found = _find_snapshot_date(target, direction="backward", window_days=2)
    if found is not None:
        return found
    return _find_snapshot_date(target, direction="backward", window_days=5)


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
                "No past snapshot %d days before %s",
                self._lookback,
                now_date,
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
            disp_now = (merged["eps_max_now"] - merged["eps_min_now"]) / merged[
                "eps_mean_now"
            ].abs().replace(0, np.nan)
            disp_past = (merged["eps_max_past"] - merged["eps_min_past"]) / merged[
                "eps_mean_past"
            ].abs().replace(0, np.nan)
            values = disp_now - disp_past

        else:
            logger.warning("Unknown metric: %s", self._metric)
            return pd.DataFrame()

        result = pd.DataFrame(
            {
                row["symbol"]: values.iloc[i]
                for i, (_, row) in enumerate(merged.iterrows())
            },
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
        super().__init__(
            name="consensus_eps_revision_5d", lookback_days=5, metric="eps_revision"
        )


@FactorRegistry.register("consensus_eps_revision_20d")
class ConsensusEpsRevision20d(ConsensusRevisionFactor):
    name = "consensus_eps_revision_20d"
    category = "sentiment"
    description = "近20日EPS一致预期修正幅度"

    def __init__(self):
        super().__init__(
            name="consensus_eps_revision_20d",
            lookback_days=20,
            metric="eps_revision",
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

"""
v4 联合择时策略 — CombinedStrategy

加载 v2（周级因子打分）和 v3（天级 ML 打分），
双阈值过滤后选出共识最高的股票。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.ml.v2.live.predictor import (
    apply_tradable_filters as _v2_apply_tradable_filters,
)
from analysis_v2.ml.v2.live.predictor import (
    find_file_by_date as _v2_find_file_by_date,
)
from analysis_v2.ml.v2.live.predictor import (
    find_latest_file as _v2_find_latest_file,
)
from analysis_v2.ml.v2.live.predictor import (
    load_factors as _v2_load_factors,
)

# ── 从 v2 复用：周级因子打分 ─────────────────────────────────────────────
from analysis_v2.ml.v2.live.predictor import (
    load_family_config as _v2_load_family_config,
)
from analysis_v2.ml.v2.live.predictor import (
    score_dataframe as _v2_score_dataframe,
)
from analysis_v2.ml.v3.live.predictor import (
    apply_hard_rules as _v3_apply_hard_rules,
)

# ── 从 v3 复用：天级 ML 打分 ─────────────────────────────────────────────
from analysis_v2.ml.v3.live.predictor import (
    load_latest_model as _v3_load_latest_model,
)
from analysis_v2.ml.v3.live.predictor import (
    load_today_factors as _v3_load_today_factors,
)
from analysis_v2.ml.v3.live.predictor import (
    score_today as _v3_score_today,
)
from analysis_v2.ml.v4.config import DEFAULT_V4_CONFIG, V4Config

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════════
#  工具函数
# ═════════════════════════════════════════════════════════════════════════


def _normalize_instrument(df: pd.DataFrame) -> pd.DataFrame:
    """统一列名为 instrument（v2 用 stock_id, v3 用 instrument）。"""
    if "instrument" not in df.columns and "stock_id" in df.columns:
        df = df.rename(columns={"stock_id": "instrument"})
    return df


# ═════════════════════════════════════════════════════════════════════════
#  主策略类
# ═════════════════════════════════════════════════════════════════════════


class CombinedStrategy:
    """v2(周级) + v3(天级) 联合择时策略。

    用法::

        strategy = CombinedStrategy()
        result = strategy.run()
        print(result)
    """

    def __init__(self, config: V4Config | None = None):
        self.config = config or DEFAULT_V4_CONFIG
        self._family_map: dict | None = None
        self._family_beta: dict | None = None

    # ── v2 周级打分 ──────────────────────────────────────────────────────

    def _get_weekly_file(self, weekly_date: str | None = None) -> Path:
        """获取周度因子文件路径。"""
        if weekly_date:
            return _v2_find_file_by_date(weekly_date)
        return _v2_find_latest_file()

    def score_weekly(self, weekly_file: Path) -> pd.DataFrame:
        """计算 v2 周级打分，返回 instrument + v2_prediction + v2_pct_rank。

        Parameters
        ----------
        weekly_file : Path
            周度因子 CSV 路径 (factors_YYYYMMDD_all.csv)。

        Returns
        -------
        pd.DataFrame
            columns: [instrument, v2_prediction, v2_pct_rank]
        """
        if self._family_map is None or self._family_beta is None:
            self._family_map, self._family_beta = _v2_load_family_config()

        df = _v2_load_factors(weekly_file)
        df = df.dropna(subset=["eps_ttm", "circulating_market_cap"])
        df["prediction"] = _v2_score_dataframe(df, self._family_map, self._family_beta)
        tradable_df = _v2_apply_tradable_filters(df)

        result = pd.DataFrame(
            {"instrument": tradable_df["stock_id"], "v2_prediction": tradable_df["prediction"]}
        )
        result["v2_pct_rank"] = result["v2_prediction"].rank(pct=True)
        return result

    # ── v3 天级打分 ──────────────────────────────────────────────────────

    def _get_v3_model(self) -> tuple:
        """加载 v3 模型（带缓存）。"""
        return _v3_load_latest_model(model_dir=Path(self.config.v3_models_dir))

    def _get_v3_daily_file(self, daily_date: str | None = None) -> tuple[pd.DataFrame, str]:
        """加载天度因子数据。"""
        return _v3_load_today_factors(daily_date)

    def score_daily(
        self,
        df: pd.DataFrame,
        model: Any,
        factor_cols: list[str],
        neg_factors: list[str],
    ) -> pd.DataFrame:
        """计算 v3 天级 ML 打分，返回 instrument + ml_score + score_pct。

        Parameters
        ----------
        df : pd.DataFrame
            当日因子数据（含 instrument 和因子列）。
        model : Any
            已训练的 ML 模型。
        factor_cols : list[str]
            模型使用的因子列名。
        neg_factors : list[str]
            负向因子列表。

        Returns
        -------
        pd.DataFrame
            columns: [instrument, ml_score, score_pct]
        """
        tradable_df = _v3_apply_hard_rules(df)
        score_df = _v3_score_today(tradable_df, model, factor_cols, neg_factors)
        return score_df

    # ── 合并 ─────────────────────────────────────────────────────────────

    def combine(self, v2_df: pd.DataFrame, v3_df: pd.DataFrame) -> pd.DataFrame:
        """双阈值过滤 + 组合打分 + 选股。

        步骤:
          1. 按 instrument 内连接
          2. 过滤: v2_pct_rank >= v2_percentile AND score_pct >= v3_percentile
          3. combined_score = min(v2_pct_rank, score_pct)
          4. 取 top_k 作为最终持仓
          5. 赋权重

        Parameters
        ----------
        v2_df : pd.DataFrame
            score_weekly() 的输出。
        v3_df : pd.DataFrame
            score_daily() 的输出。

        Returns
        -------
        pd.DataFrame
            columns: [instrument, v2_prediction, v2_pct_rank, ml_score, score_pct,
                      combined_score, weight, 以及来自 v2_df 的扩展列]
        """
        v2_df = _normalize_instrument(v2_df)
        v3_df = _normalize_instrument(v3_df)

        merged = v2_df.merge(v3_df, on="instrument", how="inner")
        if len(merged) == 0:
            logger.warning("v2 与 v3 无交集股票, 返回空结果")
            return pd.DataFrame()

        # 双阈值过滤
        mask = (merged["v2_pct_rank"] >= self.config.v2_percentile) & (
            merged["score_pct"] >= self.config.v3_percentile
        )
        candidates = merged[mask].copy()
        logger.info(
            "双过滤: %d → %d 支 (v2≥%.2f + v3≥%.2f)",
            len(merged),
            len(candidates),
            self.config.v2_percentile,
            self.config.v3_percentile,
        )

        if len(candidates) == 0:
            logger.warning("双过滤后无候选股票!")
            return pd.DataFrame()

        # 组合共识分: 取两者中较低值, 要求"强烈共识"
        candidates["combined_score"] = candidates[["v2_pct_rank", "score_pct"]].min(axis=1)

        # 取 top_k
        top_n = min(self.config.top_k, len(candidates))
        if top_n <= 0:
            return pd.DataFrame()
        selected = candidates.nlargest(top_n, "combined_score").copy()
        selected["rank"] = range(1, len(selected) + 1)

        # 赋权重
        if self.config.weighting == "score_weighted":
            total = selected["combined_score"].sum()
            selected["weight"] = selected["combined_score"] / total if total > 0 else 1.0 / len(selected)
        else:
            selected["weight"] = 1.0 / len(selected)

        logger.info("最终选股: %d 支 (权重方案=%s)", len(selected), self.config.weighting)
        return selected

    # ── 完整流水线 ───────────────────────────────────────────────────────

    def run(
        self,
        weekly_date: str | None = None,
        daily_date: str | None = None,
    ) -> tuple[pd.DataFrame, str]:
        """加载 v2 + v3 → 合并 → 返回选股结果。

        Parameters
        ----------
        weekly_date : str, optional
            周度因子日期 YYYYMMDD, 默认最新。
        daily_date : str, optional
            天度因子日期 YYYYMMDD, 默认最新。

        Returns
        -------
        tuple[pd.DataFrame, str]
            (选股结果, 实际使用的天级数据日期 YYYYMMDD)
        """
        # 1. v2 周级打分
        weekly_file = self._get_weekly_file(weekly_date)
        logger.info("v2 周级因子: %s", weekly_file.name)
        v2_df = self.score_weekly(weekly_file)
        logger.info("v2 通过可交易过滤: %d 支", len(v2_df))

        # 2. v3 天级打分
        model, meta = self._get_v3_model()
        daily_df, daily_date_str = self._get_v3_daily_file(daily_date)
        logger.info("v3 天级因子加载完成 (日期=%s, 股票数=%d)", daily_date_str, len(daily_df))
        v3_df = self.score_daily(
            daily_df, model, meta["factor_cols"], meta["neg_factors"]
        )
        logger.info("v3 通过硬规则过滤: %d 支", len(v3_df))

        # 3. 合并
        result = self.combine(v2_df, v3_df)
        return result, daily_date_str

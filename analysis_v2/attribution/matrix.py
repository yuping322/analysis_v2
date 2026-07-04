"""成败归因矩阵 — 混淆矩阵 + 失败分类"""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.core.config import JUDGMENT_LOG_PATH


class AttributionMatrix:
    """成败归因矩阵

    从 judgment_log 读取 judgments + outcomes，
    按 horizon 和 exposure 构建混淆矩阵。
    """

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or str(JUDGMENT_LOG_PATH)
        self._conn = duckdb.connect(self.db_path)

    def build(
        self,
        date_range: tuple[str, str] | None = None,
        horizon: int = 60,
    ) -> dict[str, Any]:
        """构建混淆矩阵。

        Args:
            date_range: (start_date, end_date) 可选
            horizon: 验证窗口天数

        Returns:
            dict with:
                matrix — TP/FP/TN/FN counts
                precision — 精确率
                recall — 召回率
                accuracy — 准确率
                f1_score — F1 分数
                quadrant_returns — 各象限超额收益
                group_summary — 按 exposure 汇总的混淆矩阵
        """
        query = """
            SELECT
                j.id,
                j.date,
                j.symbol,
                j.theme,
                j.exposure,
                j.confidence,
                j.action,
                o.horizon_days,
                o.forward_return,
                o.excess_return,
                o.confirmed
            FROM judgments j
            INNER JOIN outcomes o ON j.id = o.judgment_id
            WHERE o.horizon_days = ?
        """
        params: list[Any] = [horizon]
        if date_range:
            query += " AND j.date BETWEEN ? AND ?"
            params.extend(date_range)

        try:
            df = self._conn.execute(query, params).fetchdf()
        except duckdb.CatalogException:
            return {
                "matrix": {"TP": 0, "FP": 0, "TN": 0, "FN": 0},
                "precision": 0.0,
                "recall": 0.0,
                "accuracy": 0.0,
                "f1_score": 0.0,
                "quadrant_returns": {},
                "group_summary": {},
                "n_judgments": 0,
            }
        if df.empty:
            return {
                "matrix": {"TP": 0, "FP": 0, "TN": 0, "FN": 0},
                "precision": 0.0,
                "recall": 0.0,
                "accuracy": 0.0,
                "f1_score": 0.0,
                "quadrant_returns": {},
                "group_summary": {},
                "n_judgments": 0,
            }

        # 映射：action="buy" 且 confirmed=1 → TP
        # action="buy" 且 confirmed=0 → FP
        # action！="buy" 且 confirmed=0 → TN
        # action！="buy" 且 confirmed=1 → FN
        df["predicted_positive"] = df["action"].str.lower() == "buy"
        df["actual_positive"] = df["confirmed"].astype(bool)

        def classify(row) -> str:
            p = row["predicted_positive"]
            a = row["actual_positive"]
            if p and a:
                return "TP"
            if p and not a:
                return "FP"
            if not p and not a:
                return "TN"
            return "FN"

        df["quadrant"] = df.apply(classify, axis=1)
        matrix = df["quadrant"].value_counts().to_dict()

        tp = matrix.get("TP", 0)
        fp = matrix.get("FP", 0)
        tn = matrix.get("TN", 0)
        fn = matrix.get("FN", 0)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        accuracy = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        # 各象限超额收益
        quadrant_returns = (
            df.groupby("quadrant")["excess_return"]
            .agg(["mean", "std", "count"])
            .to_dict(orient="index")
        )
        quadrant_returns = {k: dict(v) for k, v in quadrant_returns.items()}

        # 按 exposure 分组
        group_summary_raw = df.groupby("exposure").apply(
            lambda g: pd.Series(
                {
                    "n": len(g),
                    "tp": (g["predicted_positive"] & g["actual_positive"]).sum(),
                    "fp": (g["predicted_positive"] & ~g["actual_positive"]).sum(),
                    "precision": (
                        (g["predicted_positive"] & g["actual_positive"]).sum()
                        / max(g["predicted_positive"].sum(), 1)
                    ),
                }
            ),
            include_groups=False,
        )
        group_summary = group_summary_raw.to_dict() if not group_summary_raw.empty else {}

        return {
            "matrix": matrix,
            "precision": precision,
            "recall": recall,
            "accuracy": accuracy,
            "f1_score": f1,
            "quadrant_returns": quadrant_returns,
            "group_summary": group_summary,
            "n_judgments": len(df),
        }

    @classmethod
    def compute_quantile_thresholds(cls, df: pd.DataFrame) -> dict:
        """从 outcomes DataFrame 计算分位数阈值。

        Args:
            df: 包含 excess_return 和 max_drawdown 的 DataFrame

        Returns:
            dict: {excess_bad, excess_severe, dd_bad, dd_severe, conf_low, conf_medium}
        """
        # Use more adaptive thresholds for small datasets
        # Goal: always provide reasonable thresholds, never return "unknown"
        if df.empty or len(df) < 3:
            return {
                "excess_bad": 0.0,       # Any negative excess is "bad"
                "excess_severe": 0.0,    # Any negative excess is "severe"  
                "dd_bad": 0.0,           # Any drawdown is "bad"
                "dd_severe": 0.02,       # 2% drawdown is "severe"
                "conf_low": 0.3,
                "conf_medium": 0.3,      # For small datasets, lower the bar
            }

        excess_p10 = float(df["excess_return"].quantile(0.15))  # more inclusive
        excess_p25 = float(df["excess_return"].quantile(0.25))
        dd_p75 = float(df["max_drawdown"].abs().quantile(0.75))
        dd_p90 = float(df["max_drawdown"].abs().quantile(0.90))

        # Use the 15th percentile for "bad" (more lenient), 25th for "severe"
        return {
            "excess_bad": min(excess_p10, 0.0),    # Always <= 0
            "excess_severe": min(excess_p25, 0.0),  # Always <= 0
            "dd_bad": max(dd_p75, 0.01),            # At least 1%
            "dd_severe": max(dd_p90, 0.03),         # At least 3%
            "conf_low": 0.3,
            "conf_medium": 0.35,                    # Lower bar for classification
        }

    @staticmethod
    def classify_failure(judgment: dict, outcome: dict, thresholds: dict | None = None) -> str:
        """归因单次失败的 judgment 到失败类型。

        IMPORTANT: This function must never return "未知" for FP cases
        (action='buy' + confirmed=0). Every false positive should be
        classified into a meaningful category.

        分类逻辑（按优先级从高到低）：
            1. 宏观冲击   — 大盘系统性下跌（excess < -2% + dd > 6%）
            2. 时序太早   — 入场过早（dd > 4%）
            3. LLM_判断错误 — 低置信度 < 0.3
            4. 确认信号假阳性 — 置信度 >= 0.5 且 excess < -1%
            5. 因果链断裂 — 置信度 < 0.5 且 excess < -1%
            6. 方向正确但力度不足 — 置信度 >= 0.4 且 excess 在 -1%~0 之间

        Args:
            judgment: dict with keys action, confidence, confirmation_score, causal_chain
            outcome: dict with keys forward_return, excess_return, max_drawdown
            thresholds: optional dict with quantile-based thresholds (from compute_quantile_thresholds)

        Returns:
            失败类型字符串
        """
        conf = judgment.get("confidence", 0.5)
        excess = outcome.get("excess_return", 0.0)
        max_dd = outcome.get("max_drawdown", 0.0)

        dd_mag = abs(max_dd)

        # Order matters — most specific first, catch-all last

        # Use data-driven thresholds if provided
        excess_severe = thresholds.get("excess_severe", -0.02) if thresholds else -0.02
        excess_bad = thresholds.get("excess_bad", -0.01) if thresholds else -0.01
        dd_severe = thresholds.get("dd_severe", 0.06) if thresholds else 0.06
        dd_bad = thresholds.get("dd_bad", 0.04) if thresholds else 0.04
        conf_low = thresholds.get("conf_low", 0.3) if thresholds else 0.3
        conf_medium = thresholds.get("conf_medium", 0.4) if thresholds else 0.4

        # 1. 宏观冲击: 大盘系统性下跌 → 超额极差、回撤深
        if excess < excess_severe and dd_mag > dd_severe:
            return "宏观冲击"

        # 2. 时序太早: 入场过早导致大回撤
        if dd_mag > dd_bad:
            return "时序太早"

        # 3. LLM_判断错误: 低置信度拍脑袋
        if conf < conf_low:
            return "LLM_判断错误"

        # 4. 显著负超额: 高置信度但方向错误 (excess < -1%)
        if excess < excess_bad:
            return "确认信号假阳性" if conf >= 0.5 else "因果链断裂"

        # 5. 近零超额: 方向差不多对了但力度不够
        #    excess in [excess_bad, 0) 意味着亏损极小或持平
        #    此时 confirmed=0 但亏损极小，说明驱动逻辑正确但市场条件不足
        if conf >= conf_medium:
            return "方向正确但力度不足"

        # 6. 低置信度近零超额: 信心不足但方向基本正确
        if conf >= conf_low:
            return "时序太早"

        # Catch-all: 所有剩余 case 归入因果链断裂
        # 不应到达此处，如到达说明区间划分不完整
        return "因果链断裂"

        # NOTE: No "未知" fallback — every case should match one of the above.

    def summary(self, horizon: int = 60) -> pd.DataFrame:
        """返回整体归因汇总表"""
        result = self.build(horizon=horizon)
        rows = [
            {"metric": "precision", "value": f"{result['precision']:.3f}"},
            {"metric": "recall", "value": f"{result['recall']:.3f}"},
            {"metric": "accuracy", "value": f"{result['accuracy']:.3f}"},
            {"metric": "f1_score", "value": f"{result['f1_score']:.3f}"},
            {"metric": "n_judgments", "value": str(result["n_judgments"])},
        ]
        return pd.DataFrame(rows)

    def close(self) -> None:
        self._conn.close()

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

    @staticmethod
    def classify_failure(judgment: dict, outcome: dict) -> str:
        """归因单次失败的 judgment 到失败类型。

        Args:
            judgment: dict with keys action, confidence, confirmation_score, causal_chain
            outcome: dict with keys forward_return, excess_return, max_drawdown

        Returns:
            失败类型字符串：
                - "LLM_判断错误"        — 低置信度 + 高频信号
                - "时序太早"            — 入场过早（后续异常收益为正，初期为负）
                - "因果链断裂"          — 事件驱动但未被市场承认
                - "确认信号假阳性"      — 技术确认信号错误
                - "宏观冲击"            — 大盘系统性下跌导致超额为负
                - "未知"               — 无法归类
        """
        conf = judgment.get("confidence", 0.5)
        fwd_ret = outcome.get("forward_return", 0.0)
        excess = outcome.get("excess_return", 0.0)
        max_dd = outcome.get("max_drawdown", 0.0)

        # 判断逻辑
        if excess < -0.1 and max_dd > 0.15:
            return "宏观冲击"
        if conf < 0.3:
            return "LLM_判断错误"
        if conf < 0.5 and excess > 0:
            return "因果链断裂"
        if max_dd > 0.1 and excess > 0:
            return "时序太早"
        if conf >= 0.6 and excess < -0.05:
            return "确认信号假阳性"

        return "未知"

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

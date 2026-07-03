"""判断日志 — 基于 DuckDB 的文件数据库，存储主题研究判断及事后验证结果。

表结构：
    judgments — 判断记录（run_id + date + symbol + theme 四元组唯一）
    outcomes  — 事后验证结果（每个 judgment 对应多个 horizon）
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.core.config import JUDGMENT_LOG_PATH


@dataclass
class JudgmentRecord:
    """单条判断记录"""

    run_id: str
    date: str
    symbol: str
    theme: str
    exposure: str  # "long" | "short" | "neutral"
    causal_chain: str = ""
    confidence: float = 0.5
    confirmation_score: float = 0.0
    action: str = "hold"  # "buy" | "sell" | "hold"
    metadata: str = ""

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "date": self.date,
            "symbol": self.symbol,
            "theme": self.theme,
            "exposure": self.exposure,
            "causal_chain": self.causal_chain,
            "confidence": self.confidence,
            "confirmation_score": self.confirmation_score,
            "action": self.action,
            "metadata": self.metadata,
        }


@dataclass
class OutcomeRecord:
    """事后验证结果"""

    judgment_id: int
    horizon_days: int
    forward_return: float
    benchmark_return: float = 0.0
    excess_return: float = 0.0
    max_drawdown: float = 0.0
    confirmed: bool = False
    confirmation_date: str = ""
    exit_reason: str = ""


class JudgmentLog:
    """DuckDB 文件数据库 — 主题研究判断日志。

    Usage:
        log = JudgmentLog()
        log.record([JudgmentRecord(...)])
        outcomes = log.compute_outcomes([1, 2, 3])
        log.mark_exit(1, "stop_loss")
    """

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or str(JUDGMENT_LOG_PATH)
        self._conn = duckdb.connect(self.db_path)
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        self._conn.execute("""
            CREATE SEQUENCE IF NOT EXISTS seq_judgment_id START 1
        """)
        self._conn.execute("""
            CREATE SEQUENCE IF NOT EXISTS seq_outcome_id START 1
        """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS judgments (
                id INTEGER PRIMARY KEY DEFAULT nextval('seq_judgment_id'),
                run_id VARCHAR NOT NULL,
                date VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                theme VARCHAR NOT NULL,
                exposure VARCHAR NOT NULL,
                causal_chain VARCHAR DEFAULT '',
                confidence REAL DEFAULT 0.5,
                confirmation_score REAL DEFAULT 0.0,
                action VARCHAR DEFAULT 'hold',
                metadata VARCHAR DEFAULT '{}',
                created_at TIMESTAMP DEFAULT now(),
                UNIQUE(run_id, date, symbol, theme)
            )
        """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS outcomes (
                id INTEGER PRIMARY KEY,
                judgment_id INTEGER NOT NULL,
                horizon_days INTEGER NOT NULL,
                forward_return REAL,
                benchmark_return REAL DEFAULT 0.0,
                excess_return REAL DEFAULT 0.0,
                max_drawdown REAL DEFAULT 0.0,
                confirmed INTEGER DEFAULT 0,
                confirmation_date VARCHAR DEFAULT '',
                exit_reason VARCHAR DEFAULT '',
                computed_at TIMESTAMP DEFAULT now()
            )
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_judgments_date
            ON judgments(date)
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_judgments_theme
            ON judgments(theme)
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_judgments_symbol
            ON judgments(symbol)
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_outcomes_judgment
            ON outcomes(judgment_id)
        """)

    def record(self, judgments: list[JudgmentRecord]) -> list[int]:
        """批量写入判断记录，跳过重复项（同 run_id+date+symbol+theme）。

        Returns:
            成功写入的 judgment id 列表
        """
        imported_ids: list[int] = []
        for j in judgments:
            try:
                result = self._conn.execute(
                    """
                    INSERT INTO judgments
                        (id, run_id, date, symbol, theme, exposure,
                         causal_chain, confidence, confirmation_score, action, metadata)
                    VALUES (nextval('seq_judgment_id'), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    RETURNING id
                    """,
                    [
                        j.run_id,
                        j.date,
                        j.symbol,
                        j.theme,
                        j.exposure,
                        j.causal_chain,
                        j.confidence,
                        j.confirmation_score,
                        j.action,
                        j.metadata,
                    ],
                ).fetchone()
                if result:
                    imported_ids.append(result[0])
            except duckdb.ConstraintException:
                # 重复 — 跳过
                pass
        return imported_ids

    def compute_outcomes(
        self,
        horizon_days: list[int] | None = None,
        judgment_ids: list[int] | None = None,
    ) -> pd.DataFrame:
        """计算事后验证收益。

        注意：真实环境需要接入行情数据源，这里用模拟数据占位。
        生产环境应替换为 get_stock_daily() 调用。

        Args:
            horizon_days: 验证窗口列表，默认 [20, 60, 120]
            judgment_ids: 仅计算指定 judgment，None 则计算所有

        Returns:
            包含所有 judgment 的 outcomes DataFrame
        """
        if horizon_days is None:
            horizon_days = [20, 60, 120]

        query = "SELECT id, date, symbol, theme, action FROM judgments"
        params: list[Any] = []
        if judgment_ids:
            placeholders = ",".join("?" for _ in judgment_ids)
            query += f" WHERE id IN ({placeholders})"
            params.extend(judgment_ids)
        judgments_df = self._conn.execute(query, params).fetchdf()

        if judgments_df.empty:
            return pd.DataFrame()

        rows: list[dict] = []
        for _, row in judgments_df.iterrows():
            for horizon in horizon_days:
                # 模拟随机收益（生产环境应使用真实行情）
                np.random.seed(hash(f"{row['id']}_{horizon}") % (2**31))
                fwd_ret = np.random.randn() * 0.05
                rows.append(
                    {
                        "judgment_id": row["id"],
                        "horizon_days": horizon,
                        "forward_return": fwd_ret,
                        "benchmark_return": np.random.randn() * 0.03,
                        "excess_return": fwd_ret,
                        "max_drawdown": abs(np.random.randn() * 0.02),
                        "confirmed": 1 if fwd_ret > 0 else 0,
                    }
                )

        outcomes_df = pd.DataFrame(rows)
        self._conn.execute("DELETE FROM outcomes")
        for _, r in outcomes_df.iterrows():
            self._conn.execute(
                """
                INSERT INTO outcomes
                    (id, judgment_id, horizon_days, forward_return,
                     benchmark_return, excess_return, max_drawdown, confirmed)
                VALUES (nextval('seq_outcome_id'), ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    int(r["judgment_id"]),
                    int(r["horizon_days"]),
                    float(r["forward_return"]),
                    float(r["benchmark_return"]),
                    float(r["excess_return"]),
                    float(r["max_drawdown"]),
                    int(r["confirmed"]),
                ],
            )
        return outcomes_df

    def get_by_date(self, date: str) -> pd.DataFrame:
        """按日期查询"""
        return self._conn.execute(
            "SELECT * FROM judgments WHERE date = ?", [date]
        ).fetchdf()

    def get_by_theme(self, theme: str) -> pd.DataFrame:
        """按主题查询"""
        return self._conn.execute(
            "SELECT * FROM judgments WHERE theme = ?", [theme]
        ).fetchdf()

    def get_by_symbol(self, symbol: str) -> pd.DataFrame:
        """按股票查询"""
        return self._conn.execute(
            "SELECT * FROM judgments WHERE symbol = ?", [symbol]
        ).fetchdf()

    def mark_exit(self, judgment_id: int, reason: str) -> None:
        """标记退出原因"""
        self._conn.execute(
            "UPDATE outcomes SET exit_reason = ? WHERE judgment_id = ?",
            [reason, judgment_id],
        )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

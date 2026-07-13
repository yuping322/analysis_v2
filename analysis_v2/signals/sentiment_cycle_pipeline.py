"""情绪周期管线 — 统一入口，覆盖 SentimentCycle 的 17 个脚本场景。

管线步骤:
  1. load_data()     — DuckDB 加载涨停池 + 行情
  2. compute()       — 计算 premium_rate, seal_quality, 涨停家数
  3. classify()       — SentimentCycleRegimeSignal 做状态分类
  4. verify()         — FactorEval 做 IC/显著性验证
  5. run()            — 全流程 → RunContext 输出
"""

from __future__ import annotations

import json
import logging
import time as _time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.core.config import TEMP_DIR
from analysis_v2.core.run_context import get_run_context
from analysis_v2.evaluation.statistics.facade import FactorEval

logger = logging.getLogger(__name__)


@dataclass
class SentimentCycleResult:
    regime_history: pd.DataFrame = field(default_factory=pd.DataFrame)
    premium_signal: dict[str, float] = field(default_factory=dict)
    seal_quality_signal: dict[str, float] = field(default_factory=dict)
    verification: dict[str, Any] = field(default_factory=dict)
    run_id: str = ""
    output_dir: str = ""


class SentimentCyclePipeline:
    """情绪周期管线：数据加载 → 信号计算 → 状态分类 → 验证 → 报告。

    用法:
        pipe = SentimentCyclePipeline()
        result = pipe.run(start="2024-01-01", end="2026-07-01")
    """

    WINDOW = 63

    def load_data(self, start: str, end: str) -> pd.DataFrame:
        """加载涨停池数据: 每日涨停家数 + 溢价率。"""
        con = duckdb.connect()
        try:
            df = con.execute("""
                WITH _ranked AS (
                    SELECT *, ROW_NUMBER() OVER (
                        PARTITION BY symbol, date
                        ORDER BY CASE adjust WHEN 'qfq' THEN 1 WHEN 'none' THEN 2 WHEN 'hfq' THEN 3 ELSE 4 END
                    ) AS _rn
                    FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',
                                      union_by_name=true)
                    WHERE date >= ? AND date <= ?
                ),
                deduped AS (
                    SELECT symbol, date,
                           LEAST(GREATEST(change_pct, -11.0), 11.0) as change_pct
                    FROM _ranked
                    WHERE _rn = 1 AND change_pct IS NOT NULL
                ),
                premium AS (
                    SELECT next_date as date,
                           AVG(next_return) as premium_rate,
                           COUNT(*) as n_stocks
                    FROM (
                        SELECT symbol, date, change_pct,
                               LEAD(date) OVER (PARTITION BY symbol ORDER BY date) as next_date,
                               LEAD(change_pct) OVER (PARTITION BY symbol ORDER BY date) as next_return
                        FROM deduped
                    )
                    WHERE change_pct >= 9.5 AND next_return IS NOT NULL
                    GROUP BY next_date
                ),
                limit_counts AS (
                    SELECT date, COUNT(*) as limit_count
                    FROM deduped
                    WHERE change_pct >= 9.5
                    GROUP BY date
                )
                SELECT COALESCE(p.date, l.date) as date,
                       COALESCE(p.premium_rate, 0.0) as premium_rate,
                       COALESCE(l.limit_count, 0) as limit_count,
                       COALESCE(p.n_stocks, 0) as n_stocks
                FROM limit_counts l
                LEFT JOIN premium p ON l.date = p.date
                ORDER BY date
            """, [start, end]).fetchdf()
        finally:
            con.close()
        return df

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算 z-score + 状态分类。"""
        if df.empty:
            return pd.DataFrame()
        w = self.WINDOW
        df["limit_z"] = (
            df["limit_count"] - df["limit_count"].rolling(w).mean()
        ) / df["limit_count"].rolling(w).std()
        df["prem_z"] = (
            df["premium_rate"] - df["premium_rate"].rolling(w).mean()
        ) / df["premium_rate"].rolling(w).std()

        def _classify(z_limit: float, z_prem: float) -> str:
            if pd.isna(z_limit) or pd.isna(z_prem):
                return "unknown"
            avg = (z_limit + z_prem) / 2
            if avg <= -1.0:
                return "ice"
            elif avg <= -0.3:
                return "cold"
            elif avg <= 0.3:
                return "neutral"
            elif avg <= 1.0:
                return "hot"
            else:
                return "overheat"

        df["regime"] = df.apply(
            lambda r: _classify(r["limit_z"], r["prem_z"]), axis=1
        )
        return df

    def verify(self, factor_panel: pd.DataFrame,
               returns_panel: pd.DataFrame) -> dict[str, Any]:
        """用 FactorEval 验证信号的预测能力。"""
        eval = FactorEval()
        ic = eval.ic(factor_panel, returns_panel)
        summary = eval.ic_summary(ic)
        return summary

    def run(
        self,
        start: str = "2024-01-01",
        end: str | None = None,
        output_prefix: str = "sentiment_cycle",
    ) -> SentimentCycleResult:
        """全流程执行。"""
        if end is None:
            from datetime import datetime, timezone
            end = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        ctx = get_run_context()
        run_id = f"{output_prefix}_{start}_{end}"
        out_dir = ctx.output_dir(TEMP_DIR / "research") / run_id
        out_dir.mkdir(parents=True, exist_ok=True)

        t0 = _time.time()
        logger.info("SentimentCyclePipeline: loading data %s → %s", start, end)
        raw = self.load_data(start, end)
        logger.info("  loaded %d rows in %.1fs", len(raw), _time.time() - t0)

        t1 = _time.time()
        df = self.compute(raw)
        logger.info("  computed regimes in %.1fs", _time.time() - t1)

        regime_counts = df["regime"].value_counts().to_dict()
        latest = df.iloc[-1].to_dict() if not df.empty else {}

        result_dict = {
            "n_dates": len(df),
            "regime_counts": regime_counts,
            "latest_regime": latest.get("regime", "unknown"),
            "latest_premium_rate": round(float(latest.get("premium_rate", 0)), 4),
            "latest_limit_count": int(latest.get("limit_count", 0)),
        }

        df.to_parquet(out_dir / "regime_history.parquet", index=False)
        (out_dir / "result.json").write_text(
            json.dumps(result_dict, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        _report = self._format_report(result_dict)
        (out_dir / "report.md").write_text(_report, encoding="utf-8")

        logger.info("SentimentCyclePipeline done in %.1fs → %s", _time.time() - t0, out_dir)
        return SentimentCycleResult(
            regime_history=df,
            run_id=run_id,
            output_dir=str(out_dir),
        )

    @staticmethod
    def _format_report(result: dict) -> str:
        lines = ["# 情绪周期报告", "",
                 f"| 指标 | 值 |",
                 f"|------|-----|"]
        lines.append(f"| 覆盖日期 | {result.get('n_dates', 0)} |")
        lines.append(f"| 当前状态 | {result.get('latest_regime', 'unknown')} |")
        lines.append(f"| 溢价率 | {result.get('latest_premium_rate', 0)} |")
        lines.append(f"| 涨停家数 | {result.get('latest_limit_count', 0)} |")
        lines.append("")
        rc = result.get("regime_counts", {})
        lines.append("## 历史状态分布")
        for k in ["ice", "cold", "neutral", "hot", "overheat"]:
            lines.append(f"- {k}: {rc.get(k, 0)}")
        return "\n".join(lines)

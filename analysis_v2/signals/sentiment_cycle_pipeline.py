"""情绪周期管线 — 统一入口，覆盖 SentimentCycle 的 17 个脚本场景。

管线步骤:
  1. load_data()     — FactorCache 加载行情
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
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from analysis_v2.core import FactorCache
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

    def __init__(self, cache: FactorCache | None = None) -> None:
        self._cache = cache or FactorCache()

    def load_data(self, start: str, end: str) -> pd.DataFrame:
        """加载涨停池数据: 每日涨停家数 + 溢价率。"""
        panels = self._cache.load_market_panel(
            start,
            end,
            columns=["change_pct"],
            min_symbols=0,
        )
        change_panel = panels.get("change_pct")
        if change_panel is None or change_panel.empty:
            return pd.DataFrame(
                columns=["date", "premium_rate", "limit_count", "n_stocks"]
            )

        change = change_panel.apply(pd.to_numeric, errors="coerce").clip(-11.0, 11.0)
        change.index = pd.to_datetime(change.index)
        observations = (
            change.sort_index()
            .rename_axis(index="date", columns="symbol")
            .reset_index()
            .melt(id_vars="date", var_name="symbol", value_name="change_pct")
            .dropna(subset=["change_pct"])
            .sort_values(["symbol", "date"])
        )
        by_symbol = observations.groupby("symbol", sort=False)
        observations["next_date"] = by_symbol["date"].shift(-1)
        observations["next_return"] = by_symbol["change_pct"].shift(-1)

        limit_rows = observations[observations["change_pct"] >= 9.5]
        limit_counts = limit_rows.groupby("date").size().rename("limit_count")
        premium = (
            limit_rows.dropna(subset=["next_date", "next_return"])
            .groupby("next_date")["next_return"]
            .agg(premium_rate="mean", n_stocks="size")
        )
        premium.index.name = "date"

        result = (
            limit_counts.to_frame()
            .join(premium, how="left")
            .fillna({"premium_rate": 0.0, "n_stocks": 0})
        )
        result["limit_count"] = result["limit_count"].astype(int)
        result["n_stocks"] = result["n_stocks"].astype(int)
        return result.reset_index().sort_values("date").reset_index(drop=True)

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算 z-score + 状态分类。"""
        if df.empty:
            return pd.DataFrame()
        w = self.WINDOW
        df["limit_z"] = (df["limit_count"] - df["limit_count"].rolling(w).mean()) / df[
            "limit_count"
        ].rolling(w).std()
        df["prem_z"] = (df["premium_rate"] - df["premium_rate"].rolling(w).mean()) / df[
            "premium_rate"
        ].rolling(w).std()

        def _classify(z_limit: float, z_prem: float) -> str:
            if pd.isna(z_limit) or pd.isna(z_prem):
                return "unknown"
            avg = (z_limit + z_prem) / 2
            if avg <= -1.0:
                return "ice"
            if avg <= -0.3:
                return "cold"
            if avg <= 0.3:
                return "neutral"
            if avg <= 1.0:
                return "hot"
            return "overheat"

        df["regime"] = df.apply(lambda r: _classify(r["limit_z"], r["prem_z"]), axis=1)
        return df

    def verify(
        self, factor_panel: pd.DataFrame, returns_panel: pd.DataFrame
    ) -> dict[str, Any]:
        """用 FactorEval 验证信号的预测能力。"""
        evaluator = FactorEval()
        ic = evaluator.ic(factor_panel, returns_panel)
        return evaluator.ic_summary(ic)

    def run(
        self,
        start: str = "2024-01-01",
        end: str | None = None,
        output_prefix: str = "sentiment_cycle",
    ) -> SentimentCycleResult:
        """全流程执行。"""
        if end is None:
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

        logger.info(
            "SentimentCyclePipeline done in %.1fs → %s", _time.time() - t0, out_dir
        )
        return SentimentCycleResult(
            regime_history=df,
            run_id=run_id,
            output_dir=str(out_dir),
        )

    @staticmethod
    def _format_report(result: dict) -> str:
        lines = ["# 情绪周期报告", "", "| 指标 | 值 |", "|------|-----|"]
        lines.append(f"| 覆盖日期 | {result.get('n_dates', 0)} |")
        lines.append(f"| 当前状态 | {result.get('latest_regime', 'unknown')} |")
        lines.append(f"| 溢价率 | {result.get('latest_premium_rate', 0)} |")
        lines.append(f"| 涨停家数 | {result.get('latest_limit_count', 0)} |")
        lines.append("")
        rc = result.get("regime_counts", {})
        lines.append("## 历史状态分布")
        lines.extend(
            f"- {key}: {rc.get(key, 0)}"
            for key in ["ice", "cold", "neutral", "hot", "overheat"]
        )
        return "\n".join(lines)

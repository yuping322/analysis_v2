"""主题验证回测 — 参数排列组合系统

对 judgment_date × signal_threshold × horizon 做网格搜索,
记录每组参数的 Precision/Recall/F1，生成对比报告。

Usage:
    from analysis_v2.attribution.backtest import ThemeBacktestRunner

    runner = ThemeBacktestRunner()
    results_df = runner.run_grid()
    runner.compare()
    runner.visualize(str(TEMP_THEME_DIR / "backtest.png"))

缓存：
    所有结果写入 data_cache/theme/theme_backtest.duckdb
    CLI 使用 `--refresh` 强制重算
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from analysis_v2.attribution.judgment_log import JudgmentLog, JudgmentRecord
from analysis_v2.attribution.matrix import AttributionMatrix
from analysis_v2.core.config import THEME_CACHE_DIR
from analysis_v2.core.theme_config import ThemeRegistry

logger = logging.getLogger(__name__)

BACKTEST_DB = THEME_CACHE_DIR / "theme_backtest.duckdb"
from analysis_v2.core.config import MARKET_DATA_DIR as _MARKET_DATA_DIR

STOCK_DAILY_GLOB = str(_MARKET_DATA_DIR / "daily" / "stock_daily" / "**" / "*.parquet")


# ── 参数网格定义 ──────────────────────────────────────────────────
DEFAULT_PARAM_GRID: dict[str, list[Any]] = {
    "judgment_date": ["2023-06-01", "2024-01-01", "2024-06-01", "2025-01-01"],
    "signal_threshold": [1.0, 1.5, 2.0],
    "horizon": [20, 60, 120],
    "limit": [200],
}


@dataclass
class BacktestRun:
    """单次参数组合的运行结果"""

    params: dict[str, Any]
    n_judgments: int = 0
    n_outcomes: int = 0
    precision: float = 0.0
    recall: float = 0.0
    accuracy: float = 0.0
    f1_score: float = 0.0
    n_tp: int = 0
    n_fp: int = 0
    n_tn: int = 0
    n_fn: int = 0
    failure_types: dict[str, int] = field(default_factory=dict)
    started_at: str = ""
    finished_at: str = ""
    duration_s: float = 0.0
    avg_excess_return: float = 0.0
    avg_fwd_return: float = 0.0


# ── 符号转换辅助 ──────────────────────────────────────────────────
def to_xshe(sym: str) -> str:
    if sym.endswith(".SZ"):
        return sym[:-3] + ".XSHE"
    if sym.endswith(".SH"):
        return sym[:-3] + ".XSHG"
    return sym


def from_xshe(sym: str) -> str:
    if sym.endswith(".XSHE"):
        return sym[:-5] + ".sz"
    if sym.endswith(".XSHG"):
        return sym[:-5] + ".sh"
    return sym.lower()


# ══════════════════════════════════════════════════════════════════
# ThemeBacktestRunner
# ══════════════════════════════════════════════════════════════════
class ThemeBacktestRunner:
    """主题验证参数回测 — 网格搜索 + 对比分析。

    用法:
        runner = ThemeBacktestRunner()
        df = runner.run_grid(param_overrides={...})
        summary = runner.compare()
        report_path = runner.generate_report()
    """

    def __init__(self, db_path: str | None = None, judgment_db: str | None = None):
        self.db_path = db_path or str(BACKTEST_DB)
        self.judgment_db = judgment_db
        self._conn = duckdb.connect(self.db_path)
        self._ensure_tables()

    def _ensure_tables(self):
        """创建 backtest_runs 表和索引"""
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS backtest_runs (
                run_id VARCHAR PRIMARY KEY,
                params_json VARCHAR NOT NULL,
                n_judgments INTEGER DEFAULT 0,
                n_outcomes INTEGER DEFAULT 0,
                precision REAL DEFAULT 0.0,
                recall REAL DEFAULT 0.0,
                accuracy REAL DEFAULT 0.0,
                f1_score REAL DEFAULT 0.0,
                n_tp INTEGER DEFAULT 0,
                n_fp INTEGER DEFAULT 0,
                n_tn INTEGER DEFAULT 0,
                n_fn INTEGER DEFAULT 0,
                failure_types_json VARCHAR DEFAULT '{}',
                avg_excess_return REAL DEFAULT 0.0,
                avg_fwd_return REAL DEFAULT 0.0,
                started_at TIMESTAMP,
                finished_at TIMESTAMP,
                duration_s REAL DEFAULT 0.0
            )
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_backtest_precision
            ON backtest_runs(precision DESC)
        """)

    def _generate_grid(
        self, overrides: dict[str, list[Any]] | None = None
    ) -> list[dict]:
        """生成参数组合列表（笛卡尔积）"""
        grid = dict(DEFAULT_PARAM_GRID)
        if overrides:
            grid.update(overrides)
        import itertools

        keys = list(grid.keys())
        combos = list(itertools.product(*[grid[k] for k in keys]))
        return [dict(zip(keys, combo, strict=False)) for combo in combos]

    def _run_single(self, params: dict) -> BacktestRun:
        """运行单组参数组合。

        流程:
            1. 清空 judgments + outcomes (使用 judgment_log)
            2. 读取因子数据
            3. 生成信号 → 写入 judgments
            4. 计算 outcomes
            5. 构建混淆矩阵 → 记录结果
        """
        # to_xshe lives in this module (see top of file) — keep attribution
        # layer free of any cli_commands dependency.

        start = datetime.now()
        run = BacktestRun(params=params)

        judgment_date = str(params["judgment_date"])
        signal_threshold = float(params["signal_threshold"])
        horizon = int(params["horizon"])
        limit = int(params.get("limit", 200))

        # 1. 清空旧数据
        jdb = JudgmentLog(self.judgment_db)
        try:
            jdb._conn.execute("DELETE FROM outcomes")
            jdb._conn.execute("DELETE FROM judgments")
        except Exception:
            pass

        # 2. 读取因子数据
        r = ThemeRegistry()
        factor_df = duckdb.sql(f"""
            SELECT date, symbol, yoy_eps, yoy_or_q, yoy_np_q, ROA1, ROA2,
                   market_leverage, ocfp, net_asset_growth_rate, yoy_roe
            FROM read_parquet('data_cache/factors/2025/{judgment_date}/factors_financial.parquet')
            LIMIT {limit}
        """).fetchdf()

        if factor_df.empty:
            logger.warning("No factor data for %s", judgment_date)
            return run

        # 3. 生成信号
        factor_df["signal"] = "hold"
        eps_median = factor_df["yoy_eps"].median()
        factor_df.loc[
            factor_df["yoy_eps"] > eps_median * signal_threshold, "signal"
        ] = "buy"
        factor_df.loc[
            factor_df["yoy_eps"] < -abs(eps_median * signal_threshold), "signal"
        ] = "sell"

        buy_signals = factor_df[factor_df["signal"] == "buy"]
        judgments = []
        for _, row in buy_signals.iterrows():
            sym = to_xshe(row["symbol"].upper())
            themes = r.resolve_theme(sym)
            if not themes:
                continue
            for theme in themes[:2]:
                conf = min(0.9, max(0.3, abs(float(row.get("yoy_eps", 0) or 0))))
                judgments.append(
                    JudgmentRecord(
                        run_id=f"backtest_{judgment_date}_{signal_threshold}_{horizon}",
                        date=judgment_date,
                        symbol=sym,
                        theme=theme,
                        exposure="long",
                        causal_chain=f"yoy_eps={row['yoy_eps']:.3f}",
                        confidence=conf,
                        action="buy",
                    )
                )

        if not judgments:
            logger.warning("No judgments generated for %s", params)
            return run

        inserted = jdb.record(judgments)
        run.n_judgments = len(inserted)

        # 4. 计算 outcomes
        outcomes_df = jdb.compute_outcomes(
            horizon_days=[horizon],
            market_data_glob=STOCK_DAILY_GLOB,
        )
        run.n_outcomes = len(outcomes_df)

        # 5. 构建混淆矩阵
        mat = AttributionMatrix(jdb.db_path)
        result = mat.build(horizon=horizon)
        run.precision = float(result.get("precision", 0))
        run.recall = float(result.get("recall", 0))
        run.accuracy = float(result.get("accuracy", 0))
        run.f1_score = float(result.get("f1_score", 0))

        m = result.get("matrix", {})
        run.n_tp = m.get("TP", 0)
        run.n_fp = m.get("FP", 0)
        run.n_tn = m.get("TN", 0)
        run.n_fn = m.get("FN", 0)

        # 收益均值
        if not outcomes_df.empty:
            run.avg_excess_return = float(outcomes_df["excess_return"].mean())
            run.avg_fwd_return = float(outcomes_df["forward_return"].mean())

        # 6. 失败归因
        try:
            fail_df = jdb.query_df(
                """
                SELECT j.*, o.forward_return, o.excess_return, o.max_drawdown, o.confirmed
                FROM judgments j INNER JOIN outcomes o ON j.id = o.judgment_id
                WHERE o.horizon_days = ? AND o.confirmed = 0 AND j.action = 'buy'
            """,
                [horizon],
            )
            if not fail_df.empty:
                for _, row in fail_df.iterrows():
                    j_dict = {
                        "confidence": row.get("confidence", 0.5),
                        "confirmation_score": row.get("confirmation_score", 0.0),
                        "causal_chain": row.get("causal_chain", ""),
                        "action": row.get("action", "hold"),
                    }
                    o_dict = {
                        "excess_return": row.get("excess_return", 0.0),
                        "max_drawdown": row.get("max_drawdown", 0.0),
                    }
                    thresholds = AttributionMatrix.compute_quantile_thresholds(fail_df)
                    ftype = AttributionMatrix.classify_failure(
                        j_dict, o_dict, thresholds
                    )
                    run.failure_types[ftype] = run.failure_types.get(ftype, 0) + 1
        except Exception:
            pass

        end = datetime.now()
        run.started_at = start.isoformat()
        run.finished_at = end.isoformat()
        run.duration_s = (end - start).total_seconds()
        return run

    def _save_run(self, run: BacktestRun) -> None:
        """将单次运行结果写入 backtest_runs 表。"""
        run_id = (
            f"bt_{run.params['judgment_date']}_"
            f"t{run.params['signal_threshold']}_"
            f"h{run.params['horizon']}"
        )
        try:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO backtest_runs
                (run_id, params_json, n_judgments, n_outcomes,
                 precision, recall, accuracy, f1_score,
                 n_tp, n_fp, n_tn, n_fn,
                 failure_types_json, avg_excess_return, avg_fwd_return,
                 started_at, finished_at, duration_s)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                [
                    run_id,
                    json.dumps(run.params, ensure_ascii=False),
                    run.n_judgments,
                    run.n_outcomes,
                    run.precision,
                    run.recall,
                    run.accuracy,
                    run.f1_score,
                    run.n_tp,
                    run.n_fp,
                    run.n_tn,
                    run.n_fn,
                    json.dumps(run.failure_types, ensure_ascii=False),
                    run.avg_excess_return,
                    run.avg_fwd_return,
                    run.started_at,
                    run.finished_at,
                    run.duration_s,
                ],
            )
        except Exception as e:
            logger.error("Failed to save run %s: %s", run_id, e)

    def run_single(self, params: dict) -> BacktestRun:
        """运行单组参数组合并保存结果。"""
        run = self._run_single(params)
        self._save_run(run)
        return run

    def run_grid(
        self, param_overrides: dict[str, list[Any]] | None = None, max_combos: int = 0
    ) -> pd.DataFrame:
        """遍历全部参数组合并返回结果 DataFrame。

        Args:
            param_overrides: 覆盖默认参数网格
            max_combos: 最大组合数 (0=全部)

        Returns:
            DataFrame with columns: run_id, judgment_date, signal_threshold,
            horizon, precision, recall, f1_score, n_judgments, ...
        """
        combos = self._generate_grid(param_overrides)
        if max_combos > 0:
            combos = combos[:max_combos]

        results: list[BacktestRun] = []
        total = len(combos)
        for i, params in enumerate(combos, 1):
            logger.info("Backtest combo %d/%d: %s", i, total, params)
            run = self._run_single(params)
            self._save_run(run)
            results.append(run)

        return self.load_results()

    def load_results(self) -> pd.DataFrame:
        """从 DuckDB 读取所有回测结果。"""
        return self._conn.execute("""
            SELECT run_id, params_json,
                   n_judgments, n_outcomes,
                   precision, recall, accuracy, f1_score,
                   n_tp, n_fp, n_tn, n_fn,
                   avg_excess_return, avg_fwd_return,
                   duration_s
            FROM backtest_runs
            ORDER BY f1_score DESC
        """).fetchdf()

    def compare(self, baseline_params: dict | None = None) -> pd.DataFrame:
        """对比各参数组合的 Precision/Recall/F1。

        Returns:
            DataFrame with comparison metrics, ranked by F1.
        """
        df = self.load_results()
        if df.empty:
            logger.warning("No backtest results to compare")
            return df

        # Parse params_json into columns
        _rows = []
        for _, row in df.iterrows():
            params = json.loads(row["params_json"])
            _rows.append(
                {
                    "judgment_date": params.get("judgment_date", ""),
                    "signal_threshold": params.get("signal_threshold", 0),
                    "horizon": params.get("horizon", 0),
                    "n_judgments": row["n_judgments"],
                    "precision": row["precision"],
                    "recall": row["recall"],
                    "f1_score": row["f1_score"],
                    "n_tp": row["n_tp"],
                    "n_fp": row["n_fp"],
                    "avg_excess": row["avg_excess_return"],
                    "duration_s": row["duration_s"],
                }
            )

        result = pd.DataFrame(_rows)
        if not result.empty:
            result = result.sort_values("f1_score", ascending=False).reset_index(
                drop=True
            )
        return result

    def generate_report(self) -> str:
        """生成参数对比 Markdown 报告。

        Returns:
            Markdown 报告文件路径
        """
        df = self.compare()
        output_dir = THEME_CACHE_DIR
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / f"backtest_report_{datetime.now():%Y%m%d_%H%M%S}.md"

        lines: list[str] = []
        lines.append("# 主题验证参数回测报告\n")
        lines.append(f"**生成时间**: {datetime.now():%Y-%m-%d %H:%M}\n")

        # 参数空间
        lines.append("## 参数空间\n\n")
        lines.append("| 参数 | 取值 |\n|-------|------|\n")
        for k, vals in DEFAULT_PARAM_GRID.items():
            lines.append(f"| {k} | {', '.join(str(v) for v in vals)} |\n")
        lines.append("\n")

        # 最优参数
        if not df.empty:
            lines.append("## 最优参数 (Top 5)\n\n")
            top5 = df.head(5)
            lines.append(top5.to_markdown(index=False, floatfmt=".3f"))
            lines.append("\n\n")

            # 按日期分组
            lines.append("## 按 judgment_date 分组\n\n")
            date_groups = (
                df.groupby("judgment_date")["f1_score"]
                .agg(["mean", "max", "count"])
                .round(3)
            )
            lines.append(date_groups.to_markdown())
            lines.append("\n\n")

            # 按 threshold 分组
            lines.append("## 按 signal_threshold 分组\n\n")
            th_groups = (
                df.groupby("signal_threshold")["f1_score"]
                .agg(["mean", "max", "count"])
                .round(3)
            )
            lines.append(th_groups.to_markdown())
            lines.append("\n\n")

            # 按 horizon 分组
            lines.append("## 按 horizon 分组\n\n")
            h_groups = (
                df.groupby("horizon")["f1_score"].agg(["mean", "max", "count"]).round(3)
            )
            lines.append(h_groups.to_markdown())
            lines.append("\n\n")

            # 关键发现
            lines.append("## 关键发现\n\n")
            best = df.iloc[0]
            lines.append(
                f"- **最优参数**: judgment_date={best['judgment_date']}, "
                f"signal_threshold={best['signal_threshold']}, "
                f"horizon={best['horizon']}\n"
            )
            lines.append(
                f"- **最优 F1**: {best['f1_score']:.3f} "
                f"(Precision={best['precision']:.3f}, Recall={best['recall']:.3f})\n"
            )
            lines.append(f"- **总判断数**: {int(df['n_judgments'].sum())}\n")

            # 按日期分析趋势
            date_ranking = (
                df.groupby("judgment_date")["f1_score"]
                .mean()
                .sort_values(ascending=False)
            )
            if len(date_ranking) > 1:
                best_date = date_ranking.index[0]
                lines.append(
                    f"- **最佳 judgment_date**: {best_date} "
                    f"(avg F1={date_ranking.iloc[0]:.3f})\n"
                )

            # 最佳阈值
            th_ranking = df.groupby("signal_threshold")["f1_score"].mean()
            if len(th_ranking) > 1:
                best_th = th_ranking.index[0]
                lines.append(
                    f"- **最佳 signal_threshold**: {best_th} "
                    f"(avg F1={th_ranking.iloc[0]:.3f})\n"
                )

            lines.append(f"- 共运行 {len(df)} 个参数组合\n")

        report_content = "\n".join(lines)
        report_path.write_text(report_content, encoding="utf-8")
        logger.info("Backtest report saved to %s", report_path)
        return str(report_path)

    def visualize(self, output_path: str | Path | None = None) -> str:
        """生成参数对比热力图（matplotlib）。

        Returns:
            图表文件路径
        """
        df = self.compare()
        if df.empty:
            return ""

        output_path = output_path or str(THEME_CACHE_DIR / "backtest_heatmap.png")

        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            fig.suptitle("Theme Verify — Parameter Grid Search Results", fontsize=14)

            # 1. F1 by judgment_date × signal_threshold
            ax = axes[0, 0]
            if "judgment_date" in df.columns and "signal_threshold" in df.columns:
                pivot = df.pivot_table(
                    index="judgment_date",
                    columns="signal_threshold",
                    values="f1_score",
                    aggfunc="mean",
                )
                im = ax.imshow(pivot.values, cmap="YlOrRd", aspect="auto")
                ax.set_xticks(range(len(pivot.columns)))
                ax.set_xticklabels(pivot.columns)
                ax.set_yticks(range(len(pivot.index)))
                ax.set_yticklabels(pivot.index)
                ax.set_title("F1 by Date × Threshold")
                plt.colorbar(im, ax=ax)

            # 2. Precision by horizon × threshold
            ax = axes[0, 1]
            if "horizon" in df.columns and "signal_threshold" in df.columns:
                pivot = df.pivot_table(
                    index="horizon",
                    columns="signal_threshold",
                    values="precision",
                    aggfunc="mean",
                )
                im = ax.imshow(pivot.values, cmap="Blues", aspect="auto")
                ax.set_xticks(range(len(pivot.columns)))
                ax.set_xticklabels(pivot.columns)
                ax.set_yticks(range(len(pivot.index)))
                ax.set_yticklabels(pivot.index)
                ax.set_title("Precision by Horizon × Threshold")
                plt.colorbar(im, ax=ax)

            # 3. Bar chart: F1 for all combos
            ax = axes[1, 0]
            if not df.empty:
                df_sorted = df.sort_values("f1_score", ascending=False).head(10)
                labels = [
                    f"{r['judgment_date'][:10]}\nt={r['signal_threshold']}\nh={r['horizon']}"
                    for _, r in df_sorted.iterrows()
                ]
                bars = ax.barh(range(len(df_sorted)), df_sorted["f1_score"].values)
                ax.set_yticks(range(len(labels)))
                ax.set_yticklabels(labels, fontsize=8)
                ax.set_xlabel("F1 Score")
                ax.set_title("Top 10 Parameter Combos by F1")
                # Annotate bars
                for bar, score in zip(bars, df_sorted["f1_score"].values, strict=False):
                    ax.text(
                        bar.get_width() + 0.01,
                        bar.get_y() + bar.get_height() / 2,
                        f"{score:.3f}",
                        va="center",
                        fontsize=8,
                    )

            # 4. Summary metrics
            ax = axes[1, 1]
            ax.axis("off")
            best = df.iloc[0] if not df.empty else {}
            summary_text = (
                f"Summary\n"
                f"Total combos: {len(df)}\n"
                f"Best F1: {best.get('f1_score', 0):.3f}\n"
                f"Best Precision: {df['precision'].max():.3f}\n"
                f"Best Recall: {df['recall'].max():.3f}\n"
                f"Avg F1: {df['f1_score'].mean():.3f}\n"
                f"Avg Precision: {df['precision'].mean():.3f}\n"
                f"Avg Recall: {df['recall'].mean():.3f}\n"
            )
            ax.text(
                0.1,
                0.9,
                summary_text,
                transform=ax.transAxes,
                fontsize=12,
                verticalalignment="top",
                fontfamily="monospace",
                bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.5},
            )

            plt.tight_layout()
            fig.savefig(str(output_path), dpi=120, bbox_inches="tight")
            plt.close(fig)
            logger.info("Backtest heatmap saved to %s", output_path)
        except Exception as e:
            logger.warning("Failed to generate visualization: %s", e)
            return ""

        return str(output_path)

    def close(self):
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

"""
dim_report.py — 市场评估报告生成

统一报表层。两个入口：
  - report_one_shot(out_dir): 全量一次性评估 → report.md + result.json + manifest.json
  - report_daily_view(dim_alpha): 每日维度快照 → dict（用于看板推送）

不重写已有的验证代码，只是把 dim_significance / dim_framework / market_state
串起来加上标准化的输出格式。
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def report_one_shot(
    out_dir: Path,
    dim_alpha: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    全量一次性市场评估报告。

    输入：
      - dim_alpha: 维度日收益 DataFrame（来自 dim_metrics.compute_dim_daily_alpha）
        如果为 None，自动从 INPUT_DIR 读取 merged_daily_alpha.csv

    产出（写入 out_dir）：
      - report.md: 人类可读报告
      - result.json: 结构化指标
      - manifest.json: 运行元数据

    内部调用的模块：
      - dim_significance.run_all / t_test_1samp（全期显著性）
      - dim_framework.validate（PCA、正交性）
      - regime.market_state.run_full_validation（市场状态分类）
    """
    from statsmodels.stats.multitest import multipletests

    from ..regime.market_state import StateConfig, run_full_validation
    from . import INPUT_DIR, create_output_dir, verify_run_output
    from .dim_framework import validate as fw_validate
    from .dim_significance import rolling_significance, t_test_1samp

    if out_dir is None:
        out_dir = create_output_dir("market_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    results: dict[str, Any] = {}

    logger.info("=" * 60)
    logger.info("Market Assessment — One-Shot Report")
    logger.info("  Output: %s", out_dir)
    logger.info("=" * 60)

    # ── 1. 维度显著性 ──
    t0 = time.time()
    logger.info("\n[1/4] Dimension Significance...")
    if dim_alpha is None:
        alpha_file = INPUT_DIR / "merged_daily_alpha.csv"
        if alpha_file.exists():
            dim_alpha = pd.read_csv(alpha_file, parse_dates=["date"]).set_index("date")
        else:
            logger.error("No dim_alpha input and merged_daily_alpha.csv not found")
            return {"error": "no input data"}

    sig_rows = []
    for d in dim_alpha.columns:
        s = dim_alpha[d].dropna()
        if len(s) < 10:
            continue
        t_res = t_test_1samp(s)
        r_res = rolling_significance(s)
        sig_rows.append({"dim": d, **t_res, **r_res})

    sig_df = pd.DataFrame(sig_rows).dropna(subset=["p"])
    if not sig_df.empty:
        _, fdr_q, _, _ = multipletests(sig_df["p"], method="fdr_bh")
        sig_df["fdr_q"] = fdr_q
        sig_df["fdr_sig"] = fdr_q < 0.05
        sig_df["nom_sig"] = sig_df["p"] < 0.05

    sig_df.to_csv(out_dir / "significance_summary.csv", index=False)
    results["significance"] = {
        r["dim"]: {
            "mean_bp": round(r["mean"] * 10000, 2),
            "t": round(r["t"], 3),
            "fdr_sig": bool(r.get("fdr_sig", False)),
        }
        for _, r in sig_df.iterrows()
    }
    logger.info("  done in %.1fs", time.time() - t0)

    # ── 2. 框架验证（PCA + 正交性） ──
    t0 = time.time()
    logger.info("\n[2/4] Framework Validation...")
    try:
        fw_result = fw_validate()
        results["framework"] = {
            k: v
            for k, v in fw_result.items()
            if not isinstance(v, dict) or "error" not in v
        }
        logger.info("  done in %.1fs", time.time() - t0)
    except Exception as e:
        logger.warning("  framework validation skipped: %s", e)
        results["framework"] = {"error": str(e)}

    # ── 3. 市场状态分类 ──
    t0 = time.time()
    logger.info("\n[3/4] Market State Classification...")
    try:
        ms_result = run_full_validation(StateConfig(min_state_days=1))
        # 提取关键指标
        oos = ms_result.get("oos", {})
        results["market_state"] = {
            "annual_switches": oos.get("oos/annual_switches"),
            "avg_duration_days": oos.get("oos/avg_duration_days"),
            "smb_spread_bp": oos.get("oos/smb_alpha_spread_bp"),
            "smb_spread_pass": oos.get("oos/smb_spread_pass"),
            "timed_sharpe": ms_result.get("economic", {}).get("timed_sharpe"),
            "static_sharpe": ms_result.get("economic", {}).get("static_sharpe"),
        }
        logger.info("  done in %.1fs", time.time() - t0)
    except Exception as e:
        logger.warning("  market_state skipped: %s", e)
        results["market_state"] = {"error": str(e)}

    # ── 4. 滚动维度监控 ──
    t0 = time.time()
    logger.info("\n[4/4] Rolling Dim Metrics...")
    from .dim_metrics import dim_daily_view, rolling_dim_scores

    roll = rolling_dim_scores(dim_alpha)
    daily = dim_daily_view(dim_alpha)
    results["rolling_metrics"] = {
        "n_dates": len(dim_alpha),
        "n_dims": len(dim_alpha.columns),
        "last_date": str(dim_alpha.index[-1].date()) if len(dim_alpha) > 0 else None,
        "tables_available": list(roll.keys()),
    }
    results["daily_view"] = daily
    logger.info("  done in %.1fs", time.time() - t0)

    # ── 生成 Markdown 报告 ──
    md = _build_markdown(results, sig_df)
    with open(out_dir / "report.md", "w") as f:
        f.write(md)

    # ── 结构化输出 ──
    with open(out_dir / "result.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    # ── manifest ──
    manifest = {
        "command": "report_one_shot",
        "params": {"out_dir": str(out_dir)},
        "elapsed_seconds": round(time.time() - t_start, 1),
        "timestamp": datetime.now().isoformat(),
        "run_id": uuid.uuid4().hex[:8],
        "exit_code": 0,
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t_start
    logger.info("=" * 60)
    logger.info("Report complete in %.1fs", elapsed)
    logger.info("  report.md  → %s", out_dir / "report.md")
    logger.info("  result.json → %s", out_dir / "result.json")
    logger.info("=" * 60)

    results["_output_check"] = verify_run_output(out_dir)
    results["elapsed_seconds"] = elapsed
    return results


def report_daily_view(dim_alpha: pd.DataFrame) -> dict[str, Any]:
    """
    每日维度快照（用于看板/监控推送）。

    参数 dim_alpha 必须是最新的维度日收益 DataFrame（至少 60 天历史）。

    Returns:
        dict 可直接序列化为 JSON，包含当前市场状态和维度快照。
    """
    from .dim_metrics import dim_daily_view

    return dim_daily_view(dim_alpha)


def _build_markdown(
    results: dict[str, Any],
    sig_df: pd.DataFrame,
) -> str:
    """构建 Markdown 报告文本。"""
    lines = [
        "# 市场维度评估报告",
        f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 运行 ID: {results.get('elapsed_seconds', 'N/A')}",
        "",
    ]

    # 显著性摘要
    lines.extend(
        [
            "## 维度显著性",
            "",
            "| 维度 | 均值(bp) | t值 | FDR显著 | 滚动显著 |",
            "|------|:--------:|:---:|:-------:|:--------:|",
        ]
    )
    for _, r in sig_df.iterrows():
        lines.append(
            f"| {r['dim']} | {r['mean'] * 10000:+.2f} | {r['t']:+.3f} | "
            f"{'✅' if r.get('fdr_sig') else '❌'} | "
            f"{r.get('nom_windows', 0)}/{r.get('total_windows', 0)} |"
        )

    # 市场状态
    ms = results.get("market_state", {})
    if ms and "error" not in ms:
        lines.extend(
            [
                "",
                "## 市场状态验证",
                "",
                f"- **年均切换**: {ms.get('annual_switches', 'N/A'):.1f} 次",
                f"- **平均持续**: {ms.get('avg_duration_days', 'N/A'):.0f} 天",
                f"- **SMB 分离度**: {ms.get('smb_spread_bp', 'N/A'):.1f} bp",
                f"- **择时夏普 vs 静态夏普**: {ms.get('timed_sharpe', 'N/A')} vs {ms.get('static_sharpe', 'N/A')}",
            ]
        )

    # 每日快照
    dv = results.get("daily_view", {})
    if dv and dv.get("dims"):
        lines.extend(
            [
                "",
                "## 当前维度快照",
                "",
                f"- **日期**: {dv.get('date', 'N/A')}",
                f"- **市场状态**: {dv.get('market_regime', 'unknown')}",
                "",
                "| 维度 | 收益(bp) | 百分位 | 趋势(bp) | 状态 |",
                "|------|:--------:|:------:|:--------:|:----:|",
            ]
        )
        for d, info in dv.get("dims", {}).items():
            lines.append(
                f"| {d} | {info.get('value_bp', 0):+.2f} | "
                f"{info.get('percentile_60d', 0.5):.0%} | "
                f"{info.get('trend_5d', 0):+.2f} | "
                f"{info.get('regime', 'N/A')} |"
            )

    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    import tempfile

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        stream=sys.stdout,
    )

    from . import INPUT_DIR

    alpha_file = INPUT_DIR / "merged_daily_alpha.csv"
    if alpha_file.exists():
        alpha = pd.read_csv(alpha_file, parse_dates=["date"]).set_index("date")
        with tempfile.TemporaryDirectory() as tmp:
            r = report_one_shot(Path(tmp), dim_alpha=alpha)
            print(f"Report complete: {r.get('elapsed_seconds', '?')}s")
    else:
        print("No input data")

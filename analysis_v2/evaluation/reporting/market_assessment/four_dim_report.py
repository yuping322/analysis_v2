"""
four_dim_report.py — 端到端市场评估报告

流水线:
  factor_loader.load_dimensions()
    → dim_metrics.compute_dim_daily_alpha()
    → dim_metrics.compute_significance()
    → report 输出 (report.md + result.json + manifest.json)

支持预设维度集:
  - "4d":  四维度核心 (Defense, Alpha, SMB, Theme)
  - "8d":  八维度精简
  - "15d": 十五维度全量
  - 任意自定义维度列表

与 dim_report.py 的关系:
  dim_report.py 从预处理好的 merged_daily_alpha.csv 生成报告 (旧流水线)。
  four_dim_report.py 直接从 Parquet 因子缓存启动计算 (新流水线)。
  两者输出格式兼容，但 four_dim_report 是端到端。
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


def assess_market(
    preset: str | list[str] = "4d",
    start_date: str = "2026-05-01",
    end_date: str = "2026-07-01",
    out_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    完整流水线: 加载因子 → 合成维度日收益 → 显著性检验 → 报告输出。

    Args:
        preset: 预设名称 ("4d", "8d", "15d") 或自定义维度名列表
        start_date, end_date: 日期范围
        out_dir: 输出目录，None 则自动创建
        verbose: 是否打印进度

    Returns:
        dict with keys: dim_alpha, significance, availability, report_md, etc.
    """
    from . import create_output_dir, verify_run_output
    from .dim_metrics import compute_dim_daily_alpha, compute_significance
    from .factor_loader import (
        get_data_quality_report,
        load_dimensions,
        summarize_availability,
    )

    if isinstance(preset, str):
        from .factor_loader import get_preset

        dims = get_preset(preset)
        preset_name = preset
    else:
        dims = list(preset)
        preset_name = "custom"

    if out_dir is None:
        out_dir = create_output_dir("market_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    results: dict[str, Any] = {}

    if verbose:
        logger.info("=" * 60)
        logger.info("4-Dimension Market Assessment")
        logger.info("  Preset: %s (%d dims)", preset_name, len(dims))
        logger.info("  Period: %s → %s", start_date, end_date)
        logger.info("  Output: %s", out_dir)
        logger.info("=" * 60)

    # ── Step 1: 因子可用性总结 ──
    t0 = time.time()
    if verbose:
        logger.info("\n[Step 1/4] Factor Availability...")
    availability = summarize_availability(
        dims,
        start_date=start_date,
        end_date=end_date,
    )
    results["availability"] = {}
    for dim, info in availability.items():
        if verbose:
            matched = info["matched_factors"]
            missing = info["missing_factors"]
            wanted = info["wanted"]
            n_matched = info["matched"]
            if wanted == 0:
                logger.info("  %s: N/A（%d factors defined）", dim, wanted)
            else:
                logger.info("  %s: %d/%d factors matched", dim, n_matched, wanted)
            if missing:
                logger.info("    Missing: %s", missing[:6])
                if len(missing) > 6:
                    logger.info("      ... and %d more", len(missing) - 6)
        results["availability"][dim] = {
            "matched": info["matched"],
            "wanted": info["wanted"],
            "missing_factors": info["missing_factors"],
        }
        if info["wanted"] == 0:
            results["availability"][dim]["note"] = "no factors defined"
    if verbose:
        logger.info("  done in %.1fs", time.time() - t0)

    # ── Step 2: 加载因子面板 ──
    t0 = time.time()
    if verbose:
        logger.info("\n[Step 2/4] Loading Factor Panels...")
    dim_factors = load_dimensions(
        dims,
        start_date=start_date,
        end_date=end_date,
    )
    if verbose:
        for dim, panels in dim_factors.items():
            logger.info("  %s: %d factor panels loaded", dim, len(panels))
        logger.info("  done in %.1fs", time.time() - t0)

    # ── Data quality tracking ──
    dq = get_data_quality_report()
    if dq:
        results["data_quality"] = {
            "n_total_dates": dq.get("n_total_dates", 0),
            "n_total_factors": dq.get("n_total_factors", 0),
            "n_symbols_cross_section": dq.get("n_symbols_cross_section", 0),
            "high_nan_factors": dq.get("high_nan_factors", []),
            "n_high_nan": len(dq.get("high_nan_factors", [])),
        }
        logger.info(
            "  Data quality: %d dates, %d factors, %d symbols, %d high-NaN factors",
            dq.get("n_total_dates", 0),
            dq.get("n_total_factors", 0),
            dq.get("n_symbols_cross_section", 0),
            len(dq.get("high_nan_factors", [])),
        )
        if dq.get("high_nan_factors"):
            logger.info("    High-NaN factors (>50%%): %s", dq["high_nan_factors"][:8])

    # ── Step 2.5: 加载每日收益率 + 前向填充缺失日期 ──
    from .factor_loader import forward_fill_factor_panels, load_daily_returns

    ret_panel_raw = load_daily_returns(
        start_date=start_date,
        end_date=end_date,
    )
    if ret_panel_raw is not None and not ret_panel_raw.empty:
        # Align factor panel dates with return dates
        ret_dates = pd.DatetimeIndex(sorted(ret_panel_raw.index))
        logger.info(
            "  Return dates after quality filter: %d (range: %s → %s)",
            len(ret_dates),
            ret_dates[0].date() if len(ret_dates) > 0 else "?",
            ret_dates[-1].date() if len(ret_dates) > 0 else "?",
        )

        # Forward-fill factor panels to cover all valid return dates
        dim_factors = forward_fill_factor_panels(
            dim_factors,
            ret_dates,
            max_gap_days=10,
        )
        # No shift: compute_factor_long_short_return handles next-day look-up
        ret_panel = ret_panel_raw
    else:
        ret_panel = None
    if ret_panel is not None:
        logger.info(
            "  Daily returns (next-day look-up for long-short): %d dates",
            len(ret_panel),
        )
    else:
        logger.info(
            "  No daily returns available, using z-score spread (cross-sectional effect size)"
        )
    if verbose:
        logger.info("\n[Step 3/4] Computing Dimension Daily Alpha...")
    dim_alpha = compute_dim_daily_alpha(dim_factors, ret_panel=ret_panel)
    if dim_alpha.empty:
        logger.error("No dimension returns computed — check factor availability")
        results["error"] = "empty dim_alpha"
        return results

    if verbose:
        metric_unit = (
            "%/d (long-short)" if ret_panel is not None else "sigma (z-score spread)"
        )
        logger.info(
            "  Dim panel: %d dates × %d dims  [metric: %s]",
            *dim_alpha.shape,
            metric_unit,
        )
        for d in dim_alpha.columns:
            mean_sigma = dim_alpha[d].mean()
            logger.info("    %-12s  mean=%+.4f%%/d", d, mean_sigma)
        logger.info("  done in %.1fs", time.time() - t0)

    results["dim_alpha_shape"] = list(dim_alpha.shape)
    results["dim_alpha_mean_pct"] = {
        d: round(float(dim_alpha[d].mean()), 4) for d in dim_alpha.columns
    }

    # ── Step 5: 显著性检验 ──
    t0 = time.time()
    if verbose:
        logger.info("\n[Step 4/4] Significance Testing...")
    sig_df = compute_significance(dim_alpha)
    if not sig_df.empty:
        sig_path = out_dir / "significance_summary.csv"
        sig_df.to_csv(sig_path, index=False)
        if verbose:
            for _, r in sig_df.iterrows():
                sig_mark = "✅" if r.get("fdr_sig") else "❌"
                logger.info(
                    "  %-12s  mean=%+.4f%%/天  t=%+.3f  %s",
                    r["dim"],
                    r["mean"],
                    r["t"],
                    sig_mark,
                )
        results["significance"] = {
            r["dim"]: {
                "mean_pct": round(float(r["mean"]), 4),
                "t": round(float(r["t"]), 3),
                "p": round(float(r["p"]), 4),
                "fdr_sig": bool(r.get("fdr_sig", False)),
                "nom_sig": bool(r.get("nom_sig", False)),
            }
            for _, r in sig_df.iterrows()
        }
    if verbose:
        logger.info("  done in %.1fs", time.time() - t0)

    # ── 生成报告 ──
    report_md = _build_markdown_report(
        results,
        dim_alpha,
        sig_df,
        preset_name,
        start_date,
        end_date,
    )
    report_path = out_dir / "report.md"
    report_path.write_text(report_md)

    # ── 保存维度收益 CSV ──
    dim_alpha.to_csv(out_dir / "dim_daily_alpha.csv")
    if "dim_alpha" in dim_alpha.columns:
        dim_alpha.T.to_csv(out_dir / "dim_scales_latest.csv")

    # ── result.json ──
    with open(out_dir / "result.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    # ── manifest.json ──
    manifest = {
        "command": "assess_market",
        "params": {
            "preset": preset_name,
            "start_date": start_date,
            "end_date": end_date,
            "out_dir": str(out_dir),
        },
        "elapsed_seconds": round(time.time() - t_start, 1),
        "timestamp": datetime.now().isoformat(),
        "run_id": uuid.uuid4().hex[:8],
        "exit_code": 0,
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t_start
    if verbose:
        logger.info("\n" + "=" * 60)
        logger.info("Assessment complete in %.1fs", elapsed)
        logger.info("  report.md  → %s", report_path)
        logger.info("  result.json → %s", out_dir / "result.json")
        logger.info("=" * 60)

    results["_output_check"] = verify_run_output(out_dir)
    results["elapsed_seconds"] = elapsed
    results["output_dir"] = str(out_dir)
    return results


def _build_markdown_report(
    results: dict,
    dim_alpha: pd.DataFrame,
    sig_df: pd.DataFrame,
    preset_name: str,
    start_date: str,
    end_date: str,
) -> str:
    """构建 Markdown 报告。"""
    lines = [
        f"# {'四维度' if preset_name == '4d' else preset_name.upper()} 市场评估报告",
        f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 分析区间: {start_date} → {end_date}",
        f"> 维度集: {preset_name}",
        "",
    ]

    # 1. 维度收益快照
    lines.extend(
        [
            "## 1. 核心维度收益 (全期均值)",
            "",
            "| 维度 | 均值(%/天) | t值 | p值 | FDR显著 | 因子可用 |",
            "|------|:----------:|:---:|:---:|:-------:|:-------:|",
        ]
    )
    for _, r in sig_df.iterrows():
        av = results.get("availability", {}).get(r["dim"], {})
        avail_str = f"{av.get('matched', '?')}/{av.get('wanted', '?')}"
        lines.append(
            f"| {r['dim']} | {r['mean']:+.4f} | {r['t']:+.3f} | "
            f"{r['p']:.4f} | {'✅' if r.get('fdr_sig') else '❌'} | {avail_str} |"
        )

    # 2. 因子可用性
    lines.extend(
        [
            "",
            "## 2. 因子可用性",
            "",
            "| 维度 | 可用/需求 | 缺失因子 |",
            "|------|:---------:|----------|",
        ]
    )
    for dim, info in results.get("availability", {}).items():
        missing = info.get("missing_factors", [])
        wanted = info.get("wanted", 0)
        matched = info.get("matched", 0)
        if wanted == 0:
            avail_str = "N/A（无因子定义）"
        else:
            avail_str = f"{matched}/{wanted}"
        missing_str = ", ".join(missing[:5])
        if len(missing) > 5:
            missing_str += f"... (共 {len(missing)} 个)"
        lines.append(f"| {dim} | {avail_str} | {missing_str or '—'} |")

    # 2b. 因子覆盖质量
    n_dates = len(dim_alpha)

    # Populate data quality section
    dq = results.get("data_quality", {})
    dq_n_dates = dq.get("n_total_dates", "?")
    dq_n_factors = dq.get("n_total_factors", "?")
    dq_n_symbols = dq.get("n_symbols_cross_section", "?")
    dq_n_high_nan = dq.get("n_high_nan", "?")
    dq_high_nan_list = dq.get("high_nan_factors", [])
    dq_high_nan_str = ", ".join(dq_high_nan_list[:8])
    if len(dq_high_nan_list) > 8:
        dq_high_nan_str += f" ... (共{len(dq_high_nan_list)}个)"

    lines.extend(
        [
            "",
            "## 2a. 数据质量",
            "",
            "| 指标 | 值 |",
            "|------|:--:|",
            f"| 因子面板总日期数 | `{dq_n_dates}` |",
            f"| 因子面板总数 | `{dq_n_factors}` |",
            f"| 截面股票数 | `{dq_n_symbols}` |",
            f"| 高NaN因子数(>50%%) | `{dq_n_high_nan}` |",
            f"| 高NaN因子列表 | `{dq_high_nan_str}` |",
            "",
            "## 2b. 因子覆盖质量",
            "",
            f"总交易日数: {n_dates}",
            "",
            "| 维度 | 有效天数 | 覆盖度 | 最新可用因子数 |",
            "|------|:-------:|:-----:|:------------:|",
        ]
    )
    for d in dim_alpha.columns:
        valid_dates = int(dim_alpha[d].notna().sum())
        coverage = valid_dates / max(n_dates, 1) * 100 if n_dates > 0 else 0
        lines.append(f"| {d} | {valid_dates}/{n_dates} | {coverage:.0f}% | — |")

    # 3. 每日维度收益时间序列 (最近 n_show 天)
    n_show = min(len(dim_alpha), 20)
    lines.extend(
        [
            "",
            f"## 3. 最近{n_show}日维度收益",
            "",
            "| 日期 | " + " | ".join(dim_alpha.columns) + " |",
            "| " + "|".join([":---"] * (len(dim_alpha.columns) + 1)) + " |",
        ]
    )
    tail = dim_alpha.tail(n_show)
    for dt in tail.index:
        vals = [
            f"{tail.loc[dt, c]:+.4f}" if not pd.isna(tail.loc[dt, c]) else "   --   "
            for c in dim_alpha.columns
        ]
        lines.append("| " + dt.strftime("%m-%d") + " | " + " | ".join(vals) + " |")

    # 4. 趋势
    if len(dim_alpha) >= 5:
        lines.extend(
            [
                "",
                "## 4. 趋势方向 (近5d均值变动)",
                "",
            ]
        )
        recent_5 = dim_alpha.tail(5).mean()
        prior_5 = dim_alpha.tail(10).head(5).mean()
        trend = recent_5 - prior_5
        for d in dim_alpha.columns:
            direction = "↑" if trend[d] > 0 else ("↓" if trend[d] < 0 else "→")
            lines.append(f"- **{d}**: {direction} {trend[d]:+.4f}%/天 (近5d vs 前5d)")

    # latest unconditionally for downstream usage
    latest = dim_alpha.iloc[-1] if len(dim_alpha) > 0 else pd.Series()

    # 5. 市场状态快照 (最近一天)
    percentiles = pd.Series(0.5, index=dim_alpha.columns)
    if len(dim_alpha) >= 3:
        latest = dim_alpha.iloc[-1]
        hist = dim_alpha.tail(60) if len(dim_alpha) >= 60 else dim_alpha
        percentiles = hist.rank(pct=True).iloc[-1]

        lines.extend(
            [
                "",
                "## 5. 当前市场快照",
                "",
                f"- **最近日期**: {dim_alpha.index[-1].date()}",
                "",
                "| 维度 | 当日收益(%/天) | 60日百分位 | 状态 |",
                "|------|:-----------:|:---------:|:----:|",
            ]
        )
        for d in dim_alpha.columns:
            val_z = latest[d]
            pct = percentiles[d]
            if val_z > 1.5 and pct > 0.75:
                status = "强势 🔥"
            elif val_z < -1.5 and pct < 0.25:
                status = "弱势 ❄️"
            else:
                status = "中性"
            lines.append(f"| {d} | {val_z:+.4f} | {pct:.0%} | {status} |")

    # 6. 市场状态判断
    smb_val = latest.get("SMB", 0) if "SMB" in dim_alpha.columns else 0
    def_val = latest.get("Defense", 0) if "Defense" in dim_alpha.columns else 0
    theme_val = latest.get("Theme", 0) if "Theme" in dim_alpha.columns else 0
    alpha_val = latest.get("Alpha", 0) if "Alpha" in dim_alpha.columns else 0

    lines.extend(
        [
            "",
            "## 6. 市场状态判断",
            "",
        ]
    )

    # Determine dimension dominance
    dims_ranked = sorted(
        dim_alpha.columns,
        key=lambda d: float(latest.get(d, 0)),
        reverse=True,
    )
    top_dim = dims_ranked[0] if dims_ranked else None
    second_dim = dims_ranked[1] if len(dims_ranked) > 1 else None
    top_val = float(latest.get(top_dim, 0)) if top_dim else 0
    second_val = float(latest.get(second_dim, 0)) if second_dim else 0
    spread = top_val - second_val

    # Get percentile info
    dims_pct = {d: float(percentiles[d]) for d in dim_alpha.columns}

    # Judgment logic using both value AND percentile
    if spread > 1.0 and top_dim:
        lines.append(
            f"- **单维主导**: {top_dim} 领先 (Δ={spread:+.2f}%/天 vs {second_dim})"
        )
        if top_dim == "Alpha" and dims_pct.get("Alpha", 0.5) > 0.7:
            lines.append("  → **进攻行情**: 趋势动量占优，仓位积极")
        elif top_dim == "Defense" and dims_pct.get("Defense", 0.5) > 0.65:
            lines.append("  → **防御行情**: 资金寻求低波/高质资产")
        elif top_dim == "SMB" and dims_pct.get("SMB", 0.5) > 0.65:
            lines.append("  → **小盘行情**: 小盘因子显著为正")
        elif top_dim == "Theme" and dims_pct.get("Theme", 0.5) > 0.65:
            lines.append("  → **题材行情**: 短线情绪活跃")
    elif all(dims_pct.get(d, 0.5) > 0.6 for d in dim_alpha.columns):
        lines.append("- **全面强势**: 所有维度均处于高位 (>60% percentile)")
    elif all(dims_pct.get(d, 0.5) < 0.4 for d in dim_alpha.columns):
        lines.append("- **全面承压**: 所有维度均走弱 (<40% percentile)")
    elif def_val > 1.0 and alpha_val < 0.5:
        lines.append(
            f"- **防御切换**: 资金从进攻转向防御 (Defense>{def_val:.2f}, Alpha<{alpha_val:.2f})"
        )
    elif def_val > 0.5 and smb_val < 0.5:
        lines.append("- **大盘防御**: 大盘低波占优，小盘承压")
    elif theme_val > 1.5:
        lines.append("- **题材偏好**: 短线情绪活跃，题材因子为正")
    else:
        lines.append("- **震荡格局**: 各维度无明显倾向")

    lines.extend(
        [
            "",
            "---",
            "> 报告版本: v1 | 流水线: factor_loader → dim_metrics → four_dim_report",
        ]
    )

    return "\n".join(lines)


def main(
    preset: str = "4d",
    start_date: str = "2026-05-01",
    end_date: str = "2026-07-01",
) -> dict:
    """CLI 入口。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    return assess_market(preset=preset, start_date=start_date, end_date=end_date)


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    preset = args[0] if args else "4d"
    main(preset=preset)

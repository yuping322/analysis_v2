"""
_pipeline.py — 标准化市场评估流水线

职责：
  1. 预设解析（含 active 动态检测）
  2. 调用 reporting/market_assessment/ 的核心运算
  3. 统一输出到 data_cache/evaluation/market_analysis/
  4. 返回结构化结果 dict
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# ── 导入 reporting 层核心运算 ──
# 这些函数是实际的计算引擎，由 reporting/market_assessment/ 负责维护。
# evaluation/market_assessment/ 仅做标准化封装。


def get_resolved_preset(preset_name: str) -> list[str]:
    """解析预设名称为维度列表（含 active 动态检测）。"""
    from ._presets import get_active_dims, get_preset

    if preset_name == "active":
        return get_active_dims()
    return get_preset(preset_name)


def run_assessment(
    dims: list[str],
    preset_name: str = "custom",
    start_date: str = "2026-05-01",
    end_date: str = "2026-07-01",
    out_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    标准化流水线入口。

    接到已解析的维度列表，执行完整评估流水线：
      summarize_availability → load_dimensions → load_daily_returns
      → forward_fill_factor_panels → compute_dim_daily_alpha
      → compute_significance → _build_markdown_report

    Args:
        dims: 维度名称列表（已解析）
        preset_name: 预设名称（仅用于报告）
        start_date, end_date: 日期范围
        out_dir: 输出目录
        verbose: 是否打印日志

    Returns:
        dict with all pipeline results
    """
    from analysis_v2.evaluation.reporting.market_assessment import (
        create_output_dir,
        verify_run_output,
    )
    from analysis_v2.evaluation.reporting.market_assessment.dim_metrics import (
        compute_dim_daily_alpha,
        compute_significance,
    )
    from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
        forward_fill_factor_panels,
        get_data_quality_report,
        load_daily_returns,
        load_dimensions,
        summarize_availability,
    )

    if out_dir is None:
        out_dir = create_output_dir("market_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    results: dict[str, Any] = {
        "preset": preset_name,
        "start_date": start_date,
        "end_date": end_date,
        "n_dimensions": len(dims),
    }

    if verbose:
        n_dims_str = f"{len(dims)}"
        logger.info("═" * 60)
        logger.info("  标准化市场评估 | Standardized Market Assessment")
        logger.info("  预设: %s (%s 维度)", preset_name, n_dims_str)
        logger.info("  区间: %s → %s", start_date, end_date)
        logger.info("  输出: %s", out_dir)
        logger.info("═" * 60)

    # ── Step 1: 因子可用性 ──
    t0 = time.time()
    if verbose:
        logger.info("\n[Step 1/5] 因子可用性检查...")
    availability = summarize_availability(
        dims,
        start_date=start_date,
        end_date=end_date,
    )
    results["availability"] = {}
    for dim, info in availability.items():
        matched = info.get("matched", 0)
        wanted = info.get("wanted", 0)
        missing = info.get("missing_factors", [])
        results["availability"][dim] = {
            "matched": matched,
            "wanted": wanted,
            "missing_factors": missing,
        }
        if verbose:
            missing_str = f", {len(missing)} missing" if missing else ""
            logger.info("  %-18s %d/%d factors%s", dim, matched, wanted, missing_str)
    if verbose:
        logger.info("  done in %.1fs", time.time() - t0)

    # ── Step 2: 加载因子面板 ──
    t0 = time.time()
    if verbose:
        logger.info("\n[Step 2/5] 加载因子面板...")
    dim_factors = load_dimensions(
        dims,
        start_date=start_date,
        end_date=end_date,
    )
    if verbose:
        n_panels = sum(len(p) for p in dim_factors.values())
        logger.info("  共 %d 个因子面板 (%d 维度)", n_panels, len(dim_factors))

    # Track data quality
    dq = get_data_quality_report()
    if dq:
        results["data_quality"] = {
            "n_total_dates": dq.get("n_total_dates", 0),
            "n_total_factors": dq.get("n_total_factors", 0),
            "n_symbols_cross_section": dq.get("n_symbols_cross_section", 0),
            "high_nan_factors": dq.get("high_nan_factors", []),
            "n_high_nan": len(dq.get("high_nan_factors", [])),
        }
        if verbose:
            logger.info(
                "  质量: %d天 × %d股票, %d/%d高NaN因子",
                dq.get("n_total_dates", 0),
                dq.get("n_symbols_cross_section", 0),
                len(dq.get("high_nan_factors", [])),
                dq.get("n_total_factors", 0),
            )

    # ── Step 2.5: 加载收益率 + 前向填充 ──
    ret_panel_raw = load_daily_returns(
        start_date=start_date,
        end_date=end_date,
    )
    if isinstance(ret_panel_raw, pd.DataFrame) and not ret_panel_raw.empty:
        ret_dates = pd.DatetimeIndex(sorted(ret_panel_raw.index))
        logger.info(
            "  收益率数据: %d 个交易日 (%s → %s)",
            len(ret_dates),
            ret_dates[0].date(),
            ret_dates[-1].date(),
        )

        # 前向填充因子面板以覆盖完整收益率序列
        dim_factors = forward_fill_factor_panels(
            dim_factors,
            ret_dates,
            max_gap_days=5,
        )
        ret_panel = ret_panel_raw
    else:
        ret_panel = None
        logger.warning("  无收益率数据，回退到 z-score 价差")

    if verbose:
        logger.info("  done in %.1fs", time.time() - t0)

    # ── Step 3: 维度日收益 ──
    t0 = time.time()
    if verbose:
        logger.info("\n[Step 3/5] 计算维度日收益...")
    dim_alpha = compute_dim_daily_alpha(dim_factors, ret_panel=ret_panel)
    if dim_alpha.empty:
        logger.error("维度日收益为空——检查因子可用性")
        results["error"] = "empty dim_alpha"
        results["output_dir"] = str(out_dir)
        results["elapsed_seconds"] = time.time() - t_start
        return results

    metric_unit = "%/d (long-short)" if ret_panel is not None else "sigma (z-score)"
    if verbose:
        logger.info("  维度面板: %d天 × %d维度 [%s]", *dim_alpha.shape, metric_unit)
        for d in dim_alpha.columns:
            logger.info("    %-18s mean=%+.4f%%/d", d, dim_alpha[d].mean())

    results["dim_alpha_shape"] = list(dim_alpha.shape)
    results["dim_alpha_mean_pct"] = {
        d: round(float(dim_alpha[d].mean()), 4) for d in dim_alpha.columns
    }

    # 保存维度收益 CSV
    dim_alpha.to_csv(out_dir / "dim_daily_alpha.csv")

    if verbose:
        logger.info("  done in %.1fs", time.time() - t0)

    # ── Step 4: 显著性检验 ──
    t0 = time.time()
    if verbose:
        logger.info("\n[Step 4/5] 显著性检验...")
    sig_df = compute_significance(dim_alpha)
    if not sig_df.empty:
        sig_path = out_dir / "significance_summary.csv"
        sig_df.to_csv(sig_path, index=False)
        results["significance"] = {
            r["dim"]: {
                "mean_pct": round(float(r["mean"]), 4),
                "t": round(float(r["t"]), 3),
                "p": round(float(r["p"]), 4),
                "fdr_sig": bool(r.get("fdr_sig", False)),
                "nom_sig": bool(r.get("nom_sig", False)),
                "n_windows_nom": int(r.get("nom_windows", 0)),
                "n_total_windows": int(r.get("total_windows", 0)),
            }
            for _, r in sig_df.iterrows()
        }

        if verbose:
            n_fdr = sum(1 for v in results["significance"].values() if v["fdr_sig"])
            n_nom = sum(1 for v in results["significance"].values() if v["nom_sig"])
            logger.info(
                "  FDR显著: %d/%d | Nominal显著: %d/%d",
                n_fdr,
                len(sig_df),
                n_nom,
                len(sig_df),
            )
            for d, v in results["significance"].items():
                sig_mark = "✅" if v["fdr_sig"] else ("●" if v["nom_sig"] else " ")
                logger.info(
                    "    %-18s mean=%+.4f%%/d t=%+.3f  %s",
                    d,
                    v["mean_pct"],
                    v["t"],
                    sig_mark,
                )

    if verbose:
        logger.info("  done in %.1fs", time.time() - t0)

    # ── Step 4b: 市场状态分析 ──
    t0 = time.time()
    if verbose:
        logger.info("\n[Step 4b/5] 市场状态快照...")
    market_state = _analyze_market_state(dim_alpha, results.get("significance", {}))
    results["market_state"] = market_state
    if verbose:
        logger.info("  %s", market_state.get("summary", ""))

    # ── Step 5: 生成报告 ──
    if verbose:
        logger.info("\n[Step 5/5] 生成输出文件...")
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

    # result.json
    import json

    res_out = {k: v for k, v in results.items() if k != "_raw"}
    res_out["output_dir"] = str(out_dir)
    res_out["elapsed_seconds"] = round(time.time() - t_start, 1)
    with open(out_dir / "result.json", "w") as f:
        json.dump(res_out, f, indent=2, ensure_ascii=False, default=str)

    # manifest.json
    import uuid
    from datetime import datetime

    manifest = {
        "command": "market_assessment",
        "params": {
            "preset": preset_name,
            "n_dims": len(dims),
            "start_date": start_date,
            "end_date": end_date,
        },
        "elapsed_seconds": round(time.time() - t_start, 1),
        "timestamp": datetime.now().isoformat(),
        "run_id": uuid.uuid4().hex[:8],
        "exit_code": 0,
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    results["_output_check"] = verify_run_output(out_dir)
    results["output_dir"] = str(out_dir)
    results["elapsed_seconds"] = time.time() - t_start

    if verbose:
        logger.info("\n" + "═" * 60)
        logger.info("  评估完成! %.1fs", results["elapsed_seconds"])
        logger.info("  report.md  → %s", report_path)
        logger.info("  result.json → %s", out_dir / "result.json")
        logger.info("═" * 60)

    return results


def _analyze_market_state(
    dim_alpha: pd.DataFrame,
    significance: dict[str, dict],
) -> dict[str, Any]:
    """分析当前市场状态。"""
    if dim_alpha.empty or len(dim_alpha) < 5:
        return {"state": "unknown", "summary": "数据不足"}

    latest = dim_alpha.iloc[-1]
    recent_5 = dim_alpha.tail(5).mean()
    prior_5 = dim_alpha.tail(10).head(5).mean()
    trend_5 = recent_5 - prior_5

    # 百分位分析
    lookback = min(60, len(dim_alpha))
    hist = dim_alpha.tail(lookback)
    percentiles = hist.rank(pct=True).iloc[-1] if len(hist) > 0 else pd.Series()

    # 各维度状态
    dims_state = {}
    for d in dim_alpha.columns:
        val = float(latest.get(d, 0))
        pct = float(percentiles.get(d, 0.5)) if len(percentiles) > 0 else 0.5
        tr = float(trend_5.get(d, 0))

        if val > 1.5 * float(dim_alpha[d].std()) and pct > 0.75:
            label = "强势"
        elif val < -1.5 * float(dim_alpha[d].std()) and pct < 0.25:
            label = "弱势"
        else:
            label = "中性"

        dims_state[d] = {
            "current": round(val, 4),
            "percentile_60d": round(pct, 3),
            "trend_5d": round(tr, 4),
            "state": label,
        }

    # 综合判断
    def_val = dims_state.get("Defense", {}).get("current", 0)
    alpha_val = dims_state.get("Alpha", {}).get("current", 0)
    smb_val = dims_state.get("SMB", {}).get("current", 0)
    theme_val = dims_state.get("Theme", {}).get("current", 0)
    # 25-champions 新增 3 维度的 current (高值=好语义, 进 invert)
    #  _macro_link: 黄金/SHIBOR 下行 → 信号为正 → 宏观宽松对 A 股有利
    #   _rev_short : 反转动能为正 → 动量失效
    #   _beta_risk : 低 beta 占优 → 防御轮转
    macro_link_val = dims_state.get("MacroLink", {}).get("current", 0)
    rev_short_val = dims_state.get("ReversalShort", {}).get("current", 0)
    beta_risk_val = dims_state.get("BetaRisk", {}).get("current", 0)

    # 25-champions: 3 个新状态分支优先判定 (宏观/反转/BAB 信号强时直接归类)
    # 阈值 1.5σ 与原有 4D 分支保持一致
    if macro_link_val < -1.5 and alpha_val < -0.5:
        # MacroLink < -1.5 = 黄金/SHIBOR 强势上行 → 宏观紧缩传导
        summary = "宏观避险主导：黄金/SHIBOR 上行 → A 股 risk_off"
        state = "macro_risk_off"
    elif macro_link_val > 1.5 and alpha_val > 0.5:
        # MacroLink > 1.5 = 黄金/SHIBOR 下行 → 宏观宽松
        summary = "宏观宽松主导：黄金/SHIBOR 下行 → A 股 risk_on"
        state = "macro_risk_on"
    elif rev_short_val > 1.5 and alpha_val < -0.5:
        # 反转动能显著为正 + 动量为负 → 短期反转占优
        summary = "反转主导：动量失效、短期反转占优"
        state = "reversal_dominant"
    elif beta_risk_val > 1.5 and smb_val < -0.5:
        # 低 beta 占优 + 小盘弱 = 大盘防御轮转 (BAB 信息)
        summary = "低 beta 防御轮转：BAB 占优、小盘退潮"
        state = "low_beta_rotation"
    elif def_val > 1.5 and alpha_val < -0.5:
        summary = "防御模式：资金从进攻转向防御"
        state = "risk_off"
    elif alpha_val > 1.5 and def_val < -0.5:
        summary = "进攻模式：趋势动量占优"
        state = "risk_on_momentum"
    elif smb_val > 1.5 and def_val > 0.5:
        summary = "小盘活跃：小盘因子显著为正"
        state = "small_cap_active"
    elif smb_val < -1.5 and theme_val > 1.0:
        summary = "资金集中大市值题材，小盘承压"
        state = "large_cap_theme"
    elif def_val < -1.0 and smb_val < -1.0:
        summary = "全面承压：防御和小盘同步下跌"
        state = "broad_decline"
    elif all(
        dims_state.get(d, {}).get("percentile_60d", 0.5) > 0.65
        for d in dim_alpha.columns
    ):
        summary = "全面强势：所有维度均处于高位"
        state = "broad_strength"
    elif all(
        dims_state.get(d, {}).get("percentile_60d", 0.5) < 0.35
        for d in dim_alpha.columns
    ):
        summary = "全面弱势：所有维度均处于低位"
        state = "broad_weakness"
    else:
        # Dominant dimension
        ranked = sorted(
            dim_alpha.columns, key=lambda d: float(latest.get(d, 0)), reverse=True
        )
        top = ranked[0] if ranked else ""
        top_val = float(latest.get(top, 0))
        second_val = float(latest.get(ranked[1], 0)) if len(ranked) > 1 else 0
        spread = top_val - second_val
        if spread > 0.5:
            summary = f"{top} 领跑 (领先 {spread:+.2f}%/d)"
        else:
            summary = "震荡格局：各维度无明显倾向"
        state = "mixed"

    return {
        "state": state,
        "summary": summary,
        "latest_date": str(dim_alpha.index[-1].date()),
        "dimensions": dims_state,
        "trend_5d": {d: round(float(trend_5.get(d, 0)), 4) for d in dim_alpha.columns},
    }


def _build_markdown_report(
    results: dict,
    dim_alpha: pd.DataFrame,
    sig_df: pd.DataFrame,
    preset_name: str,
    start_date: str,
    end_date: str,
) -> str:
    """构建 Markdown 报告。"""
    ms = results.get("market_state", {})

    lines = [
        f"# {'四维度' if preset_name == '4d' else '标准化'} 市场评估报告",
        f"> 生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 分析区间: {start_date} → {end_date}",
        f"> 维度集: {preset_name} ({results.get('n_dimensions', '?')} 维度)",
        "",
        "## 1. 核心维度收益（全期均值，long-short portfolio return %/d）",
        "",
        "| 维度 | 均值(%/d) | t值 | p值 | FDR显著 | Nominal显著 | 因子可用 |",
        "|------|:--------:|:---:|:---:|:-------:|:----------:|:-------:|",
    ]

    for _, r in sig_df.iterrows():
        av = results.get("availability", {}).get(r["dim"], {})
        avail_str = f"{av.get('matched', '?')}/{av.get('wanted', '?')}"
        fdr = "✅" if r.get("fdr_sig") else ""
        nom = "●" if r.get("nom_sig") else ""
        lines.append(
            f"| {r['dim']} | {r['mean']:+.4f} | {r['t']:+.3f} | "
            f"{r['p']:.4f} | {fdr} | {nom} | {avail_str} |"
        )

    # 维度可用性
    lines.extend(
        [
            "",
            "## 2. 因子可用性",
            "",
            "| 维度 | 可用/需求 | 缺失因子 |",
            "|------|:---------:|----------|",
        ]
    )
    for dim, info in sorted(results.get("availability", {}).items()):
        missing = info.get("missing_factors", [])
        missing_str = ", ".join(missing[:5])
        if len(missing) > 5:
            missing_str += f"... (共{len(missing)}个)"
        lines.append(
            f"| {dim} | {info['matched']}/{info['wanted']} | {missing_str or '—'} |"
        )

    # 数据质量
    dq = results.get("data_quality", {})
    lines.extend(
        [
            "",
            "## 3. 数据质量",
            "",
            "| 指标 | 值 |",
            "|------|:--:|",
            f"| 因子面板总日期数 | {dq.get('n_total_dates', '?')} |",
            f"| 因子面板总数 | {dq.get('n_total_factors', '?')} |",
            f"| 截面股票数 | {dq.get('n_symbols_cross_section', '?')} |",
            f"| 高NaN因子数(>50%%) | {dq.get('n_high_nan', '?')} |",
            f"| 总交易日数 | {len(dim_alpha)} |",
        ]
    )

    # 各维度覆盖度
    lines.extend(
        [
            "",
            "| 维度 | 有效天数 | 覆盖度 | 均值(%/d) | 趋势(5d) |",
            "|------|:-------:|:-----:|:---------:|:--------:|",
        ]
    )
    for d in dim_alpha.columns:
        valid_dates = int(dim_alpha[d].notna().sum())
        coverage = valid_dates / max(len(dim_alpha), 1) * 100
        mean_val = dim_alpha[d].mean()
        trend_val = ms.get("trend_5d", {}).get(d, 0)
        trend_str = f"{'↑' if trend_val > 0 else ('↓' if trend_val < 0 else '→')}{trend_val:+.3f}"
        lines.append(
            f"| {d} | {valid_dates}/{len(dim_alpha)} | {coverage:.0f}% | "
            f"{mean_val:+.4f} | {trend_str} |"
        )

    # 近期日收益
    n_show = min(len(dim_alpha), 20)
    lines.extend(
        [
            "",
            f"## 4. 最近{n_show}日维度收益 (%/d)",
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

    # 趋势方向
    trend = ms.get("trend_5d", {})
    lines.extend(["", "## 5. 趋势方向 (近5d vs 前5d)", ""])
    for d in dim_alpha.columns:
        tr = trend.get(d, 0)
        direction = "↑" if tr > 0 else ("↓" if tr < 0 else "→")
        lines.append(f"- **{d}**: {direction} {tr:+.4f}%/d")

    # 市场状态
    ms_summary = ms.get("summary", "数据不足")
    dims_state = ms.get("dimensions", {})
    lines.extend(
        [
            "",
            "## 6. 当前市场状态",
            "",
            f"- **最近日期**: {ms.get('latest_date', '?')}",
            f"- **状态**: {ms.get('state', '?')}",
            f"- **判断**: {ms_summary}",
            "",
            "| 维度 | 当日(%/d) | 60日百分位 | 趋势(5d) | 状态 |",
            "|------|:--------:|:---------:|:--------:|:----:|",
        ]
    )
    for d in dim_alpha.columns:
        ds = dims_state.get(d, {})
        val = ds.get("current", 0)
        pct = ds.get("percentile_60d", 0.5)
        tr = ds.get("trend_5d", 0)
        st = ds.get("state", "?")
        if st == "强势":
            icon = "🔥"
        elif st == "弱势":
            icon = "❄️"
        else:
            icon = "—"
        lines.append(f"| {d} | {val:+.4f} | {pct:.0%} | {tr:+.4f} | {st} {icon} |")

    lines.extend(
        [
            "",
            "---",
            f"> 报告版本: v1 | 引擎: {preset_name} | 流水线: factor_loader → dim_metrics → market_assessment",
        ]
    )

    return "\n".join(lines)


__all__ = ["get_resolved_preset", "run_assessment"]

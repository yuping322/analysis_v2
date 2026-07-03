"""
多时间窗口市场评估报告

从已完成的 full-range 评估产出中读取维度日收益数据，
对 1天 / 3天 / 1周 / 1月 四个窗口分别做统计评估。

用法:
    uv run python3 scripts/multi_window_assessment.py

输出:
    data_cache/evaluation/market_analysis/multi_window_report_{timestamp}.md
"""

from __future__ import annotations

import json
import logging
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("multi_window")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.evaluation.reporting.market_assessment import STABLE_EVALUATION_DIR


def find_latest_assessment() -> tuple[Path, pd.DataFrame, dict, pd.DataFrame]:
    """找到最新有完整产出文件的评估目录"""
    parent = STABLE_EVALUATION_DIR / "market_analysis"
    if not parent.exists():
        raise FileNotFoundError(f"No market_analysis dir at {parent}")
    
    dirs = sorted(parent.iterdir(), reverse=True)
    for d in dirs:
        if not d.is_dir():
            continue
        alpha_csv = d / "dim_daily_alpha.csv"
        sig_csv = d / "significance_summary.csv"
        result_json = d / "result.json"
        if alpha_csv.exists() and sig_csv.exists():
            alpha = pd.read_csv(alpha_csv, parse_dates=["date"], index_col="date")
            alpha = alpha.dropna(how="all")
            sig = pd.read_csv(sig_csv)
            result = {}
            if result_json.exists():
                result = json.loads(result_json.read_text())
            logger.info("Found latest assessment: %s (%d dates)", d.name, len(alpha))
            return d, alpha, result, sig
    
    raise FileNotFoundError("No assessment with dim_daily_alpha.csv found")


def compute_window_stats(alpha: pd.DataFrame, start: str, end: str, label: str) -> dict:
    """对单个时间窗口计算统计量"""
    mask = (alpha.index >= start) & (alpha.index <= end)
    window = alpha.loc[mask].copy()
    
    if window.empty:
        return {"label": label, "n_days": 0, "error": "no data"}
    
    stats_dict: dict = {"label": label, "n_days": len(window), "start": start, "end": end}
    
    for dim in alpha.columns:
        col = window[dim].dropna()
        if len(col) < 3:
            stats_dict[dim] = {
                "mean": float(col.mean()) if len(col) > 0 else np.nan,
                "n": len(col),
                "t": np.nan,
                "p": np.nan,
            }
            continue
        
        t_stat, p_val = stats.ttest_1samp(col, 0)
        stats_dict[dim] = {
            "mean": float(round(float(col.mean()), 4)),
            "n": int(len(col)),
            "t": float(round(float(t_stat), 3)),
            "p": float(round(float(p_val), 4)),
        }
    
    return stats_dict


def format_num(val, fmt: str = "+.4f") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    return f"{val:{fmt}}"


def infer_market_state(ws: dict) -> str:
    smb_mean = ws.get("SMB", {}).get("mean", 0) or 0
    alpha_mean = ws.get("Alpha", {}).get("mean", 0) or 0
    def_mean = ws.get("Defense", {}).get("mean", 0) or 0
    theme_mean = ws.get("Theme", {}).get("mean", 0) or 0
    
    if alpha_mean > 1.0 and smb_mean < -0.5:
        return "📈 大市值动量"
    if alpha_mean > 0.8 and theme_mean > 0.5:
        return "🔥 题材+动量共振"
    if smb_mean > 0.5 and alpha_mean > 0.5:
        return "📊 小盘活跃"
    if def_mean > 0.3 and smb_mean < -0.3:
        return "🛡️ 大盘防御"
    if smb_mean < -1.0:
        return "⚠️ 小盘显著承压"
    if def_mean > 0.5:
        return "🛡️ 防御偏强"
    return "⚖️ 震荡轮动"


def build_multi_window_report(
    alpha: pd.DataFrame,
    result: dict,
    sig_df: pd.DataFrame,
    windows: list[dict],
    in_dir: Path,
) -> str:
    lines = [
        "# 多时间窗口市场评估报告",
        f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"> 数据来源: {in_dir.name}",
        f"> 分析维度: 四维度 (Defense, Alpha, SMB, Theme)",
        "",
    ]
    
    alpha_v = alpha.dropna(how="all")
    
    # 0. 数据总览
    lines += [
        "## 0. 数据总览",
        "",
        f"- 全期交易日数: {len(alpha_v)} (含因子数据的日期)",
        f"- 数据范围: {alpha_v.index[0].date()} → {alpha_v.index[-1].date()}",
        f"- 覆盖维度: {', '.join(alpha.columns)}",
        "",
    ]
    
    # 1. 全期摘要 (复述 already computed significance)
    lines += [
        "## 1. 全期维度收益 (06-01 → 07-01, 17有效日)",
        "",
        "| 维度 | 均值(%/天) | 标准差 | t值 | p值 | 名义显著 | 正收益日占比 |",
        "|------|:----------:|:-----:|:---:|:---:|:-------:|:----------:|",
    ]
    for _, r in sig_df.iterrows():
        col = alpha[r["dim"]].dropna()
        pct_pos = (col > 0).sum() / len(col)
        sig_mark = "✅" if r.get("nom_sig") else ""
        lines.append(
            f"| {r['dim']} | {r['mean']:+.4f} | {r.get('std', 0):.4f} | "
            f"{r['t']:+.3f} | {r['p']:.4f} | {sig_mark} | {pct_pos:.0%} |"
        )
    
    # 2. 多时间窗口对比
    lines += [
        "",
        "## 2. 多时间窗口对比",
        "",
        "| 窗口 | 交易日数 | Defense | Alpha | SMB | Theme | 市场状态 |",
        "|------|:-------:|:------:|:----:|:---:|:----:|:--------:|",
    ]
    
    all_win = []
    for w in windows:
        ws = compute_window_stats(alpha, w["start"], w["end"], w["label"])
        all_win.append(ws)
        
        if ws.get("n_days", 0) == 0:
            lines.append(f"| {w['label']} | 0 | — | — | — | — | 数据不足 |")
            continue
        
        dims_line = " | ".join(
            format_num(ws.get(d, {}).get("mean")) for d in ["Defense", "Alpha", "SMB", "Theme"]
        )
        state = infer_market_state(ws)
        lines.append(f"| {w['label']} | {ws['n_days']} | {dims_line} | {state} |")
    
    # 2b. 显著性
    lines += [
        "",
        "### 2b. 窗口内 t-test 显著性 (H₀: μ=0)",
        "",
    ]
    for ws in all_win:
        if ws.get("n_days", 0) < 5:
            lines.append(f"- **{ws['label']}** ({ws['n_days']}d): 样本不足, 不做 t-test")
            continue
        sig_items = []
        for dim in ["Defense", "Alpha", "SMB", "Theme"]:
            ds = ws.get(dim, {})
            p = ds.get("p")
            if p is not None and not (isinstance(p, float) and np.isnan(p)):
                if p < 0.05:
                    sig_items.append(f"**{dim}** (p={p:.4f}*)")
                elif p < 0.10:
                    sig_items.append(f"*{dim}* (p={p:.4f})")
        marker = "; ".join(sig_items) if sig_items else "无显著因子"
        lines.append(f"- **{ws['label']}**: {marker}")
    
    # 3. 近期趋势分解
    lines += [
        "",
        "## 3. 近期趋势分解",
        "",
        "| 维度 | 最近1日(07-01) | 3日均值 | 1周均值 | 1月均值 | 全期均值 | 趋势方向 |",
        "|------|:------------:|:-------:|:-------:|:-------:|:-------:|:--------:|",
    ]
    
    if len(alpha_v) >= 20:
        mtd = alpha_v.tail(20)
        wtd = alpha_v.tail(7)
        d3 = alpha_v.tail(3)
    elif len(alpha_v) >= 7:
        mtd = alpha_v
        wtd = alpha_v.tail(7)
        d3 = alpha_v.tail(3)
    else:
        mtd = wtd = d3 = alpha_v
    
    for dim in alpha.columns:
        l1 = alpha_v[dim].iloc[-1]
        d3m = d3[dim].dropna().mean()
        wm = wtd[dim].dropna().mean()
        mm = mtd[dim].dropna().mean()
        fm = alpha_v[dim].dropna().mean()
        
        vals = [v for v in [d3m, wm, mm, fm] if not (isinstance(v, float) and np.isnan(v))]
        if len(vals) >= 3:
            if vals[0] > vals[-1] * 1.15:
                trend = "↑ 加速上行"
            elif vals[0] < vals[-1] * 0.85:
                trend = "↓ 趋势减弱"
            else:
                trend = "→ 基本持平"
        else:
            trend = "—"
        
        lines.append(
            f"| {dim} | {format_num(l1)} | {format_num(d3m)} | "
            f"{format_num(wm)} | {format_num(mm)} | {format_num(fm)} | {trend} |"
        )
    
    # 4. 市场状态综合判断
    lines += [
        "",
        "## 4. 市场状态综合判断",
        "",
        "基于 1 个月 (17 有效日) 统计显著结果:",
        "",
    ]
    
    smb_row = sig_df[sig_df["dim"] == "SMB"]
    alpha_row = sig_df[sig_df["dim"] == "Alpha"]
    theme_row = sig_df[sig_df["dim"] == "Theme"]
    def_row = sig_df[sig_df["dim"] == "Defense"]
    
    smb_mean = smb_row["mean"].values[0] if len(smb_row) > 0 else 0
    alpha_mean = alpha_row["mean"].values[0] if len(alpha_row) > 0 else 0
    theme_mean = theme_row["mean"].values[0] if len(theme_row) > 0 else 0
    def_mean = def_row["mean"].values[0] if len(def_row) > 0 else 0
    
    smb_sig = bool(smb_row["nom_sig"].values[0]) if len(smb_row) > 0 else False
    alpha_nom = bool(alpha_row["nom_sig"].values[0]) if len(alpha_row) > 0 else False
    
    if smb_sig and smb_mean < -1.0:
        lines.append(f"### 🔴 小盘显著承压 (统计显著)")
        lines.append(f"- SMB 全期均值 {abs(smb_mean):.2f}%/天 (p<0.05)")
        lines.append(f"- 资金持续从中小盘流出, 大市值主导")
        lines.append("")
    
    if alpha_mean > 0.8:
        lines.append(f"### 🟢 动量趋势强劲")
        lines.append(f"- Alpha 全期均值 {alpha_mean:.2f}%/天")
        lines.append(f"- 价格动量因子持续为正, 趋势策略有效")
        lines.append(f"- 最近单日 07-01: {alpha_v['Alpha'].iloc[-1]:.2f}%/天")
        lines.append("")
    
    if theme_mean > 0.4:
        lines.append(f"### 🟡 题材情绪活跃")
        lines.append(f"- Theme 全期均值 {theme_mean:.2f}%/天")
        lines.append("- 短线资金集中在科技/AI等热门题材")
        lines.append("")
    
    if def_mean < 0.3:
        lines.append(f"### ⚪ 防御属性中性")
        lines.append(f"- Defense 全期均值 {def_mean:.2f}%/天")
        lines.append("- 低波/价值风格不受偏好的市场环境")
        lines.append("")
    
    lines.append("### 综合判断")
    if smb_sig and smb_mean < -0.5 and alpha_mean > 0.8:
        lines.append("**📈 大市值动量主导 — 结构性牛市特征**")
        lines.append("- 大市值科技/蓝筹占优, 中小盘持续失血")
        lines.append("- 趋势动量策略有效, 题材集中在科技赛道")
        lines.append("- 防御属性偏弱, 资金风险偏好较高")
    elif smb_sig and smb_mean < -0.5:
        lines.append("**⚠️ 大小盘分化 — 大市值偏强但进攻不足**")
    elif alpha_mean > 0.8 and theme_mean > 0.5:
        lines.append("**🔥 题材动量共振 — 趋势+题材双轮驱动**")
    else:
        lines.append("**⚖️ 震荡轮动 — 各维度无明显单边倾向**")
    
    # 5. 各窗口详细评估
    lines += [
        "",
        "## 5. 各窗口详细评估",
        "",
    ]
    for ws in all_win:
        label = ws["label"]
        lines += [
            f"### {label}",
            f"- 交易日数: {ws['n_days']}",
            f"- 区间: {ws.get('start', '?')} → {ws.get('end', '?')}",
            "",
        ]
        for dim in ["Defense", "Alpha", "SMB", "Theme"]:
            ds = ws.get(dim, {})
            if not ds:
                lines.append(f"- {dim}: 无数据")
                continue
            mn = ds.get("mean")
            if mn is None or (isinstance(mn, float) and np.isnan(mn)):
                lines.append(f"- {dim}: 无数据")
            else:
                t_str = f", t={format_num(ds.get('t'), '+.3f')}"
                p_str = f", p={format_num(ds.get('p'), '.4f')}"
                lines.append(f"- {dim}: {format_num(mn)}%/天 (n={ds['n']}{t_str}{p_str})")
        lines.append("")
    
    # 6. 原始日收益表 (最近 20 个交易日)
    lines += [
        "## 6. 每日维度收益 (最近 20 个交易日)",
        "",
        "| 日期 | " + " | ".join(alpha.columns) + " |",
        "| " + "|".join([":---"] * (len(alpha.columns) + 1)) + " |",
    ]
    tail = alpha.tail(20)
    for dt in tail.index:
        vals = [
            format_num(tail.loc[dt, c]) if not pd.isna(tail.loc[dt, c]) else " -- "
            for c in alpha.columns
        ]
        lines.append("| " + dt.strftime("%m-%d") + " | " + " | ".join(vals) + " |")
    
    lines += [
        "",
        "---",
        f"> 报告版本: v2 | 数据源: {in_dir.name} | 工具: multi_window_assessment.py",
    ]
    
    return "\n".join(lines)


def main():
    windows = [
        {"label": "最近1天", "start": "2026-07-01", "end": "2026-07-01"},
        {"label": "最近3天", "start": "2026-06-29", "end": "2026-07-01"},
        {"label": "最近1周", "start": "2026-06-26", "end": "2026-07-01"},
        {"label": "最近1月", "start": "2026-06-01", "end": "2026-07-01"},
    ]
    
    in_dir, alpha, result, sig_df = find_latest_assessment()
    logger.info("Loaded: %d dates × %d dims", *alpha.shape)
    
    report_md = build_multi_window_report(alpha, result, sig_df, windows, in_dir)
    
    # Save report alongside the source data
    report_path = in_dir / "multi_window_report.md"
    report_path.write_text(report_md)
    logger.info("Report saved: %s", report_path)
    
    # Save stats CSV
    rows = []
    for w in windows:
        ws = compute_window_stats(alpha, w["start"], w["end"], w["label"])
        row = {"window": w["label"], "days": ws.get("n_days", 0)}
        for dim in ["Defense", "Alpha", "SMB", "Theme"]:
            ds = ws.get(dim, {})
            row[f"{dim}_mean"] = ds.get("mean")
            row[f"{dim}_p"] = ds.get("p")
        rows.append(row)
    
    stats_csv = in_dir / "multi_window_stats.csv"
    pd.DataFrame(rows).to_csv(stats_csv, index=False)
    logger.info("Stats CSV: %s", stats_csv)
    
    print(report_md)
    return report_md


if __name__ == "__main__":
    main()

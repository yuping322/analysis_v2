"""合并版 full-scan HTML 渲染入口（一次合成单个 HTML）。

合并 results_p1.csv (全量) + results_p1_top.csv (in_top 标记) +
gate_results.csv + champions_dedup.csv +
trend_half_split.csv + factor list JSON (category/intro/detail) 成单个
full_eval.html，包含所有列：Factor / Category / Intro&Detail / IC /
trend(H1/H2 ΔIR) / LS / Group / Gate / Champion / Notes。
同时在 <eval-dir>/full_eval.csv 写出合并后的单一事实表
（下游 cond_ic / audit 脚本依赖）。

输入:
  --eval-dir <run_dir>      full-scan run 目录 (含 results_p1.csv)
  --factor-list <path>      可选 factor list JSON；未传则自动调用
                            `analysis-v2 factor list --json`
  --out <path>              可选输出路径；默认 <eval-dir>/full_eval.html
  --trend-csv <path>        可选 trend_half_split.csv；
                            默认 <eval-dir>/trend_half_split.csv

用法:
  uv run python3 scripts/debug/_full_eval_render_html.py \\
      --eval-dir data_cache/temp/evaluation/evaluation_full-scan_20260723_212205_798248
"""

from __future__ import annotations

import argparse
import html as _html
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore


# ── 辅助函数 ────────────────────────────────────────────────────


def fmt(v, ndigits: int = 4) -> str:
    if v is None:
        return "—"
    try:
        if pd.isna(v):
            return "—"
    except (TypeError, ValueError):
        pass
    if isinstance(v, (int,)) or (np is not None and isinstance(v, np.integer)):
        return str(v)
    if isinstance(v, (float,)) or (np is not None and isinstance(v, np.floating)):
        return f"{v:.{ndigits}f}"
    return str(v)


def fmt_int(v) -> str:
    if v is None:
        return "—"
    try:
        if pd.isna(v):
            return "—"
    except (TypeError, ValueError):
        pass
    if isinstance(v, (int,)) or (np is not None and isinstance(v, np.integer)):
        return str(v)
    try:
        return str(int(v))
    except (TypeError, ValueError):
        return "—"


def esc(s) -> str:
    if s is None:
        return ""
    try:
        if pd.isna(s):
            return ""
    except (TypeError, ValueError):
        pass
    return _html.escape(str(s), quote=True)


def fetch_factor_list_json(out_path: Path) -> Path:
    """调用 analysis-v2 factor list --json，stdout 写到 out_path。"""
    print("Running `analysis-v2 factor list --json` (stderr warnings ignored)...")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        proc = subprocess.run(
            ["analysis-v2", "factor", "list", "--json"],
            stdout=f,
            stderr=subprocess.PIPE,
            check=True,
            text=True,
        )
    print(f"  → {out_path} ({len(proc.stderr)} bytes stderr warnings suppressed)")
    return out_path


def load_factor_list(path: Path) -> pd.DataFrame:
    """读取 factor list JSON → DataFrame(factor, category, category_intro,
    factor_intro, factor_detail)。
    """
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for item in data:
        rows.append(
            {
                "factor": item.get("factor"),
                "category": item.get("category") or "",
                "category_intro": item.get("category_intro") or "",
                "factor_intro": item.get("factor_intro") or "",
                "factor_detail": item.get("factor_detail") or "",
            }
        )
    return pd.DataFrame(rows)


def _normalize_results_p1(df: pd.DataFrame) -> pd.DataFrame:
    """把 results_p1.csv 列名规范成 render_html 期望的列名。

    results_p1.csv 的列:
        factor, n_dates, n_stocks, ic_mean, ic_std, ic_ir, p1_ic_ir,
        ic_pos_ratio, ic_pvalue, ic_decay, spread_return, annualized_spread,
        spread_t_stat, max_drawdown, turnover, score, _chunk_id, coverage_proxy
    render_html 期望的列:
        factor, ic_mean, ic_ir, ic_t_stat, ic_p_value, n_dates_ic, coverage,
        n_symbol, spread_return, annualized_spread, spread_t_stat,
        max_drawdown, turnover
    """
    if "n_symbols" not in df.columns and "n_stocks" in df.columns:
        df["n_symbols"] = df["n_stocks"]
    if "ic_t_stat" not in df.columns and "ic_ir" in df.columns:
        # P1 ic_ir = mean/std (真 IR, ic_core.ic_ir)。t-stat = IR * sqrt(n_dates)，
        # 与 scipy ttest_1samp 数值等价（同 ddof=1 std）。旧版 results_p1.csv
        # 没有 ic_t_stat 列时在此推导；新版 fast_ic_eval 已直接输出真 t-stat。
        if "n_dates" in df.columns:
            df["ic_t_stat"] = df["ic_ir"] * df["n_dates"].pow(0.5)
        else:
            df["ic_t_stat"] = np.nan
    if "ic_p_value" not in df.columns and "ic_pvalue" in df.columns:
        df["ic_p_value"] = df["ic_pvalue"]
    if "n_dates_ic" not in df.columns and "n_dates" in df.columns:
        df["n_dates_ic"] = df["n_dates"]
    if "coverage" not in df.columns and "coverage_proxy" in df.columns:
        df["coverage"] = df["coverage_proxy"]
    # results_p1 没有真正算分组细节, 留空 (渲染层会标 — )
    return df


def _gate_cell(value: object) -> str:
    """Gate 列 cell: ✓ (pass) / ✗ (fail) / — (未评估).

    Bug 修复 (2026-07-24): bool(float('nan'))==True 在 Python 中是 truthy,
    旧代码 '✓ if row.get("gate_pass") else ✗' 把未评估的因子 (NaN) 误显示为 ✓.
    """
    if pd.isna(value):
        return "<span class='num nan' title='该因子未在 gate_results.csv 中评估 (gate 候选通常基于 IC IR top-30)'>—</span>"
    return "✓" if bool(value) else "✗"


# ── HTML 渲染 ──────────────────────────────────────────────────


def render_html(
    df: pd.DataFrame,
    trend_df: pd.DataFrame | None = None,
    period_str: str = "",
    stats: dict | None = None,
) -> str:
    """合并版 HTML: Factor / Category / Intro&Detail / IC / trend / LS / Grp /
    Gate / Champion / Notes 单表全展示。
    """
    has_trend = trend_df is not None and not trend_df.empty
    if has_trend:
        df = df.merge(trend_df, on="factor", how="left", indicator="_trend_merge")
        # _trend_merge == "both" 表示该因子在 trend_df 命中, "left_only" 表示未在
        # trend top-N 内 (= 旧版"未算"语义). 用 indicator 而不是 empty_h1 NaN
        # 判断, 因为 empty_h1 在 trend CSV 里只在跳过时写入, 正常算出的行 empty_h1
        # 是缺失值 (NaN), 不能与 "不在 trend_df" 区分.
        df["__in_trend"] = df["_trend_merge"] == "both"
        df = df.drop(columns=["_trend_merge"])

    def _trend_cell(row, col: str, fmt_ndig: int = 3) -> str:
        """trend cell + 着色 + 空状态标签。

        empty_hX = 1 → 半段时间窗内因子面板无足够数据 (<30 stock)
        empty_hX = 2 → 因子有足够数据但 IC 算不出 (截面方差=0, 行业 dummy 等)
        empty_hX = 0 / 缺失 → 该因子未在 trend top-N（默认 50）内, 未算 trend

        BUG 修复 (2026-07-24): 旧逻辑用 "ic_h1, ic_h2, delta_ir 全 NaN" 作为
        "该因子不在 trend_df" 的代理判断, 误把季频稀疏因子 (yoy_roe 等
        H1/H2 都 empty=1 → ic_h1/ic_h2/delta_ir 全 NaN) 标成 "未算".
        正确判断: 该因子不在 trend_df 时, empty_h1 列本身是 NaN (left join
        缺失行); 在 trend_df 但 empty=1 时, empty_h1 是数值 1.0.
        """
        if not has_trend:
            return ""
        # __in_trend = 该因子在 trend_df 中 (merge indicator), False 表示未在 top-N
        in_trend = bool(row.get("__in_trend", False)) if has_trend else False
        if not in_trend:
            return "<td class='num na' title='该因子未在 trend top-N 内, 跳过趋势计算'>未算</td>"
        if col.startswith(("ic_h", "ir_h")):
            half = col.rsplit("_", maxsplit=1)[-1]
            empty_key = f"empty_{half}"
            if empty_key in row.index:
                empty_flag = row.get(empty_key)
                if empty_flag == 1:
                    label = "无数据"
                    tip = "该因子在半段时间窗内非 NaN stock < 30, 截面 IC 不可计算"
                    return f"<td class='num empty' title='{tip}'>{label}</td>"
                if empty_flag == 2:
                    label = "截面无方差"
                    tip = "因子 panel 有数据, 但截面方差≈0 (行业 dummy / 值全等), IC 算不出"
                    return f"<td class='num empty' title='{tip}'>{label}</td>"
        if col not in row.index:
            tip = "trend 数据中无该列"
            if col == "delta_ir":
                tip = "H1 或 H2 段无数据, 算不出 ΔIR"
            return f"<td class='num nan' title='{tip}'>—</td>"
        v = row.get(col)
        if v is None or (isinstance(v, float) and pd.isna(v)):
            tip = "该 trend 列无值"
            if col == "delta_ir":
                tip = "H1 或 H2 段无数据, 算不出 ΔIR"
            elif col.startswith("ir_h"):
                half = col.rsplit("_", maxsplit=1)[-1]
                tip = f"{half} 段因子面板无足够数据或截面方差=0, IR 不可计算"
            elif col.startswith("ic_h"):
                half = col.rsplit("_", maxsplit=1)[-1]
                tip = f"{half} 段因子面板无足够数据或截面方差=0, IC 不可计算"
            return f"<td class='num nan' title='{tip}'>—</td>"
        cls = "num"
        if col == "delta_ir":
            try:
                fv = float(v)
                if fv > 0.05:
                    cls = "num trend-up"
                elif fv < -0.05:
                    cls = "num trend-down"
            except Exception:
                pass
        return f"<td class='{cls}'>{fmt(v, fmt_ndig)}</td>"

    def _gate_cov_cell(row) -> str:
        """Gate coverage 列：gate 脚本自己的覆盖度口径（stock/density），
        与 P1 Cov(stock) 列并列展示，不再互相覆盖。"""
        v = row.get("gate_coverage")
        if v is None or pd.isna(v):
            return "<td class='num nan' title='该因子未做 gate 评估'>—</td>"
        kind = row.get("gate_coverage_kind") or "legacy"
        kind_label = {
            "stock": "n_stocks / 全市场股票数",
            "density": "panel 非空率 (1 - NaN 比例)",
            "legacy": "旧版 gate 脚本输出，口径见生成脚本",
        }.get(str(kind), str(kind))
        return (
            f"<td class='num' title='gate coverage 口径: {kind_label}'>{fmt(v, 3)}</td>"
        )

    rows_html = []
    for _, row in df.iterrows():
        # Bug fix (2026-07-25): dropped 必须先于 gate_pass=True，
        # 因为 dropped 因子都通过了 gate (gate_pass=True)，否则会被 pass 分支截获，
        # 永远到不了 dropped 分支 (HTML 实测 13 dropped 全显示为 pass)。
        cls = ""
        if row.get("is_champion"):
            cls = "champion"
        elif row.get("dedup_dropped"):
            cls = "dropped"
        elif pd.notna(row.get("gate_pass")) and bool(row.get("gate_pass")):
            cls = "pass"
        elif pd.notna(row.get("gate_pass")) and not bool(row.get("gate_pass")):
            # gate_pass=False 但非 champion/dropped → 显式标记 fail
            # (e.g. dt_strength: IC IR top1 但 coverage=0.08 < 0.3 阈值)
            cls = "fail"
        elif not bool(row.get("in_top", True)):
            # 未通过 P1 min-dates/min-coverage 过滤的因子：仍展示但不参与
            # Top-N / gate / trend，避免从表中静默消失
            cls = "filtered"
        # gate_pass=NaN (未在 gate_results.csv 中评估, 如 yoy_* 季频因子) → cls=""

        intro = esc(row.get("factor_intro") or "")
        detail = esc(row.get("factor_detail") or "")
        category = esc(row.get("category") or "")
        category_intro = esc(row.get("category_intro") or "")

        cat_intro_html = (
            f" <span class='cat-intro'>({category_intro})</span>"
            if category_intro
            else ""
        )
        if detail:
            detail_cell = (
                f"<details><summary class='intro'>{intro or '查看详情'}</summary>"
                f"<div class='detail'><b>分类:</b> {category}{cat_intro_html}"
                f"<br><b>详情:</b> {detail}</div></details>"
            )
        elif intro:
            detail_cell = f"<span class='intro'>{intro}</span>"
        else:
            detail_cell = ""

        rows_html.append(
            f"<tr class='{cls}'>"
            f"<td>{esc(row['factor'])}</td>"
            f"<td class='cat'>{category}</td>"
            f"<td class='desc'>{detail_cell}</td>"
            f"<td class='num'>{fmt(row.get('ic_mean'))}</td>"
            f"<td class='num'>{fmt(row.get('ic_ir'))}</td>"
            + (
                _trend_cell(row, "ic_h1")
                + _trend_cell(row, "ir_h1")
                + _trend_cell(row, "ic_h2")
                + _trend_cell(row, "ir_h2")
                + _trend_cell(row, "delta_ir")
                if has_trend
                else ""
            )
            + f"<td class='num'>{fmt(row.get('ic_t_stat'))}</td>"
            f"<td class='num'>{fmt(row.get('ic_p_value'), 4)}</td>"
            f"<td class='num'>{fmt_int(row.get('n_dates_ic'))}</td>"
            f"<td class='num' title='stock coverage = n_stocks / 全市场股票数'>{fmt(row.get('coverage'), 3)}</td>"
            f"<td class='num'>{fmt_int(row.get('n_symbols'))}</td>"
            + _gate_cov_cell(row)
            + f"<td class='num'>{fmt(row.get('spread_return'), 6)}</td>"
            f"<td class='num'>{fmt(row.get('annualized_spread'), 3)}</td>"
            f"<td class='num'>{fmt(row.get('spread_t_stat'))}</td>"
            f"<td class='num'>{fmt(row.get('max_drawdown'), 3)}</td>"
            f"<td class='num'>{fmt(row.get('turnover'), 3)}</td>"
            f"<td class='num'>{fmt(row.get('grp_top_mean'), 6)}</td>"
            f"<td class='num'>{fmt(row.get('grp_bottom_mean'), 6)}</td>"
            f"<td class='num'>{fmt(row.get('grp_top_minus_bottom'), 6)}</td>"
            f"<td class='num'>{'✓' if row.get('grp_monotonic') else '—'}</td>"
            f"<td class='num'>{_gate_cell(row.get('gate_pass'))}</td>"
            f"<td class='num'>{'★' if row.get('is_champion') else ''}</td>"
            f"<td>{esc(row.get('error', '') or '')}</td>"
            f"</tr>"
        )

    lead = (
        f"Period: {period_str}"
        if period_str
        else "Period: (未指定) · "
        "每因子跑 IC / quality / long-short / 分组 / 显著性 · "
        "已合并 factor list 元数据（分类 / 介绍 / 详情）"
    )

    # Bug 2026-07-26: legend 中 '<' 未转义会被浏览器解析成标签导致文案截断
    # ("如 coverage < 30%)" 显示为 "如 coverage"); trend 条目只在有 trend
    # 数据时展示, 避免 trend_computed=false 时 legend 与表格脱节.
    trend_legend = ""
    if has_trend:
        trend_legend = (
            "<span class='trend-up'>↑ 后半段 IC-IR 增强</span>\n"
            "  <span class='trend-down'>↓ 后半段 IC-IR 衰减</span>\n"
            "  <span class='empty'>无数据 = 半段时间窗内 panel &lt; 30 stock</span>\n"
            "  <span class='empty'>截面无方差 = 行业 dummy 等值全等, IC 不可计算</span>\n"
        )
    n_filtered = (
        int((~df["in_top"].astype(bool)).sum()) if "in_top" in df.columns else 0
    )
    count_parts = [f"共 {len(df)} 个因子入表 (其中 {n_filtered} 个被 P1 过滤, 灰显)"]
    if stats:
        if stats.get("n_factors_target"):
            count_parts.append(f"target {stats['n_factors_target']}")
        if stats.get("n_factors_dropped"):
            count_parts.append(
                f"未入表 {stats['n_factors_dropped']} 个 (逐因子原因见 dropped_factors.csv)"
            )

    return f"""<!doctype html>
<html lang='zh-CN'>
<head>
<meta charset='utf-8'>
<title>Full Factor Evaluation</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'PingFang SC', sans-serif;
       font-size: 13px; margin: 16px; }}
h1, h2 {{ margin-bottom: 6px; }}
.lead {{ color: #666; margin-bottom: 16px; font-size: 12px; }}
table {{ border-collapse: collapse; width: 100%; }}
th {{ background: #f3f5f7; padding: 6px 10px; text-align: right; cursor: pointer;
      border-bottom: 1px solid #ccc; user-select: none; }}
th:first-child, th.cat, th.desc {{ text-align: left; }}
td {{ padding: 4px 10px; border-bottom: 1px solid #eee; text-align: right;
      font-variant-numeric: tabular-nums; }}
td:first-child {{ text-align: left; font-family: 'SF Mono', monospace; }}
td.cat {{ text-align: left; font-family: 'SF Mono', monospace; font-size: 12px; color: #555; }}
td.desc {{ text-align: left; min-width: 280px; max-width: 520px; }}
td.desc details {{ margin: 0; }}
td.desc summary {{ cursor: pointer; color: #333; outline: none; list-style: disclosure-closed; }}
td.desc summary::-webkit-details-marker {{ display: none; }}
td.desc .detail {{ margin-top: 6px; padding: 8px 10px; background: #fafafa;
                  border-left: 3px solid #c4d4e0; font-size: 12px; color: #444;
                  line-height: 1.5; white-space: pre-wrap; word-break: break-word; }}
td.desc .cat-intro {{ color: #999; font-size: 11px; }}
td.desc .intro {{ color: #333; font-size: 12px; }}
tr:hover {{ background: #fafaff; }}
tr.champion {{ background: #fff7e6; }}
tr.champion:hover {{ background: #fff1d6; }}
tr.pass {{ background: #f0faef; }}
tr.dropped {{ opacity: 0.55; }}
tr.fail {{ background: #fff1f0; }}
tr.fail:hover {{ background: #ffe7e5; }}
tr.filtered {{ opacity: 0.5; }}
tr.filtered:hover {{ opacity: 0.85; }}
td.trend-up {{ color: #389e0d; font-weight: 500; }}
td.trend-down {{ color: #cf1322; font-weight: 500; }}
td.empty {{ color: #999; font-size: 11px; font-style: italic; }}
td.na {{ color: #aaa; font-size: 10px; font-style: italic; }}
.legend .trend-up {{ background: #f6ffed; border: 1px solid #b7eb8f; color: #389e0d; }}
.legend .trend-down {{ background: #fff1f0; border: 1px solid #ffa39e; color: #cf1322; }}
.num.nan {{ color: #aaa; }}
.legend {{ margin: 10px 0; font-size: 12px; color: #555; }}
.legend span {{ display: inline-block; padding: 2px 6px; margin-right: 8px; border-radius: 3px; }}
.legend .champion {{ background: #fff7e6; border: 1px solid #ffd591; }}
.legend .pass {{ background: #f0faef; border: 1px solid #b7eb8f; }}
.legend .dropped {{ background: #f5f5f5; border: 1px solid #d9d9d9; opacity: 0.7; }}
.legend .fail {{ background: #fff1f0; border: 1px solid #ffa39e; }}
.legend .filtered {{ background: #f5f5f5; border: 1px solid #d9d9d9; opacity: 0.7; }}
</style>
</head>
<body>
<h1>Full Factor Evaluation</h1>
<div class='lead'>{lead}</div>
<div class='legend'>
  <span class='champion'>★ Champion</span>
  <span class='pass'>✓ Gate pass</span>
  <span class='dropped'>Dedup dropped</span>
  <span class='fail'>✗ Gate fail (评估了但未通过质量门, 如 coverage &lt; 30%)</span>
  <span class='filtered'>灰显 = 未通过 P1 min-dates/min-coverage 过滤 (不参与 Top-N/gate/trend, 仅展示)</span>
  {trend_legend}<span>{" · ".join(count_parts)}</span>
</div>
<table id='t'>
<thead><tr>
  <th>Factor</th>
  <th class='cat'>Category</th>
  <th class='desc'>Intro & Detail</th>
  <th>IC Mean</th>
  <th>IC IR</th>
  {"<th>IC H1</th><th>IR H1</th><th>IC H2</th><th>IR H2</th><th>Δ IR</th>" if has_trend else ""}
  <th>IC t</th>
  <th>IC p</th>
  <th>n_days</th>
  <th title='stock coverage = n_stocks / 全市场股票数'>Cov(stock)</th>
  <th>n_symbol</th>
  <th title='gate 脚本自己的 coverage 口径 (stock 或 density), 与 Cov(stock) 不同'>Gate Cov</th>
  <th>Spread Ret</th>
  <th>Ann Spread</th>
  <th>Spread t</th>
  <th>Max DD</th>
  <th>Turnover</th>
  <th>Grp Top</th>
  <th>Grp Bot</th>
  <th>Grp T-B</th>
  <th>Mono</th>
  <th>Gate</th>
  <th>Champ</th>
  <th>Notes</th>
</tr></thead>
<tbody>
{"".join(rows_html)}
</tbody></table>
<script>
// Sortable table.
document.querySelectorAll('th').forEach((th, i) => {{
  th.addEventListener('click', () => {{
    const tbody = document.querySelector('tbody');
    const rows = Array.from(tbody.querySelectorAll('tr'));
    const asc = th.dataset.asc !== 'true';
    th.dataset.asc = asc;
    rows.sort((a, b) => {{
      let av = a.children[i].textContent.trim();
      let bv = b.children[i].textContent.trim();
      const an = parseFloat(av);
      const bn = parseFloat(bv);
      let cmp;
      if (!isNaN(an) && !isNaN(bn)) {{ cmp = an - bn; }}
      else {{ cmp = av.localeCompare(bv); }}
      return asc ? cmp : -cmp;
    }});
    rows.forEach(r => tbody.appendChild(r));
  }});
}});
</script>
</body>
</html>
"""


# ── Main 入口 ──────────────────────────────────────────────────


def main() -> int:
    ap = argparse.ArgumentParser(
        description="合并版 full-scan HTML 渲染: 一个 HTML 含所有列 "
        "(Factor / Category / Intro / IC / trend / LS / Grp / Gate / Champ).",
    )
    ap.add_argument(
        "--eval-dir",
        required=True,
        help="full-scan run 目录 (含 results_p1.csv / results_p1_top.csv / "
        "gate_results.csv / champions_dedup.csv / trend_half_split.csv)",
    )
    ap.add_argument(
        "--factor-list",
        default=None,
        help="factor list JSON 路径; 未传则自动调用 `analysis-v2 factor list --json`",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="HTML 输出路径 (默认 = <eval_dir>/full_eval.html)",
    )
    ap.add_argument(
        "--trend-csv",
        default=None,
        help="可选 trend_half_split.csv (默认 <eval_dir>/trend_half_split.csv)",
    )
    ap.add_argument(
        "--use-raw-csv",
        action="store_true",
        help="用 results_p1.csv (含低 n_dates 因子) 而非 results_p1_top.csv "
        "(已过滤 min-dates)",
    )
    ap.add_argument(
        "--period",
        default="",
        help="lead 中显示的 Period 字符串 (例如 '2026-01-05 ~ 2026-07-21')",
    )
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    if not eval_dir.is_dir():
        print(f"Error: eval-dir {eval_dir} not found", file=sys.stderr)
        return 1

    # 1) 加载主表：默认用 results_p1.csv (P1 全量有效因子)，
    # 再从 results_p1_top.csv 合并 in_top 标记（通过 min-dates/min-coverage
    # 过滤、进入 Top-N 候选的因子）。被过滤的因子以 filtered 样式展示，
    # 不再静默从表中消失。--use-raw-csv 保留为 legacy 行为 (仅 top 行)。
    p1_top = eval_dir / "results_p1_top.csv"
    p1_raw = eval_dir / "results_p1.csv"
    if args.use_raw_csv:
        csv_path = p1_top if p1_top.exists() else p1_raw
        if not csv_path.exists():
            print(f"Error: neither {p1_top} nor {p1_raw} found", file=sys.stderr)
            return 1
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} rows from {csv_path.name} (legacy top-only mode)")
        df["in_top"] = True
    else:
        if not p1_raw.exists():
            print(f"Error: {p1_raw} not found", file=sys.stderr)
            return 1
        df = pd.read_csv(p1_raw)
        print(f"Loaded {len(df)} rows from {p1_raw.name} (全量)")
        if p1_top.exists():
            top_factors = set(pd.read_csv(p1_top)["factor"])
            df["in_top"] = df["factor"].isin(top_factors)
            print(
                f"  in_top (min-dates/min-coverage 通过): "
                f"{int(df['in_top'].sum())}/{len(df)}"
            )
        else:
            df["in_top"] = True
    df = _normalize_results_p1(df)

    # 2) 合并 gate_results.csv
    gate_path = eval_dir / "gate_results.csv"
    if gate_path.exists():
        gate = pd.read_csv(gate_path)
        if "gate_pass" in gate.columns:
            # gate 的 coverage 与 P1 coverage_proxy 定义不同（可能是
            # coverage_stock = n_stocks/全市场股票数，或 coverage_density =
            # panel 非空率，取决于生成脚本版本）。统一收进 gate_coverage
            # 单列展示，不再覆盖 P1 的 coverage 列，并记录其口径。
            gate_cov_kind = None
            for cand, kind in (
                ("coverage_stock", "stock"),
                ("coverage_density", "density"),
                ("coverage", "legacy"),
            ):
                if cand in gate.columns:
                    gate = gate.rename(columns={cand: "gate_coverage"})
                    gate_cov_kind = kind
                    break
            merge_cols = ["factor", "gate_pass"]
            for extra in ("gate_coverage", "ic_ir", "t_stat", "p_value"):
                if extra in gate.columns:
                    rename = (
                        {extra: f"gate_{extra}"} if extra != "gate_coverage" else None
                    )
                    if rename:
                        gate = gate.rename(columns=rename)
                    merge_cols.append(f"gate_{extra}" if rename else extra)
            df = df.merge(gate[merge_cols], on="factor", how="left")
            if gate_cov_kind:
                df["gate_coverage_kind"] = gate_cov_kind
            print(
                f"  merged {gate_path.name} → gate_pass ({gate['gate_pass'].sum()} pass)"
                + (f", gate coverage 口径: {gate_cov_kind}" if gate_cov_kind else "")
            )

    # 3) 合并 champions_dedup.csv
    champ_path = eval_dir / "champions_dedup.csv"
    if champ_path.exists():
        champ = pd.read_csv(champ_path)
        if "kept" in champ.columns:
            kept = set(champ["kept"].dropna().tolist())
            df["is_champion"] = df["factor"].isin(kept)
            if "dropped" in champ.columns:
                dropped = set(champ["dropped"].dropna().tolist())
                df["dedup_dropped"] = df["factor"].isin(dropped)
            print(f"  merged {champ_path.name} → kept={len(kept)}")

    # 4) 加载 factor list 元数据
    if args.factor_list:
        fl_path = Path(args.factor_list)
    else:
        fl_path = Path("/tmp/factor_list_for_render.json")
        if not fl_path.exists():
            fetch_factor_list_json(fl_path)
    fl_df = load_factor_list(fl_path)
    print(f"Loaded {len(fl_df)} factor-list entries from {fl_path}")

    # 大小写不敏感 fallback 匹配
    fl_df_lower = fl_df.copy()
    fl_df_lower["factor_lower"] = fl_df_lower["factor"].str.lower()
    df["_factor_lower"] = df["factor"].str.lower()
    fl_keep = fl_df_lower.drop(columns=["factor"]).rename(
        columns={"factor_lower": "factor_lower"}
    )

    merged = df.merge(fl_df, on="factor", how="left", indicator="_fl_exact")
    n_exact = (merged["_fl_exact"] == "both").sum()
    n_missing_exact = (merged["_fl_exact"] == "left_only").sum()
    print(f"  exact match: {n_exact}, missing: {n_missing_exact}")

    if n_missing_exact:
        sub = merged[merged["_fl_exact"] == "left_only"].copy()
        sub = sub.drop(
            columns=["category", "category_intro", "factor_intro", "factor_detail"]
        ).merge(fl_keep, left_on="_factor_lower", right_on="factor_lower", how="left")
        case_hit = sub["category"].notna().sum()
        print(f"  case-insensitive fallback match: {case_hit}")
        merged.loc[merged["_fl_exact"] == "left_only", "category"] = sub[
            "category"
        ].values
        merged.loc[merged["_fl_exact"] == "left_only", "category_intro"] = sub[
            "category_intro"
        ].values
        merged.loc[merged["_fl_exact"] == "left_only", "factor_intro"] = sub[
            "factor_intro"
        ].values
        merged.loc[merged["_fl_exact"] == "left_only", "factor_detail"] = sub[
            "factor_detail"
        ].values

    n_total_missing = merged["category"].isna().sum()
    if n_total_missing:
        print(f"  ⚠ {n_total_missing} factors not found in factor list (空着显示)")

    df = merged.drop(columns=["_fl_exact", "_factor_lower"], errors="ignore")

    # 5) 加载 trend
    trend_df = None
    trend_path = (
        Path(args.trend_csv) if args.trend_csv else (eval_dir / "trend_half_split.csv")
    )
    if trend_path.exists():
        trend_df = pd.read_csv(trend_path)
        print(f"Loaded trend: {len(trend_df)} rows from {trend_path}")
    else:
        print(f"  (no trend CSV at {trend_path}, skipping trend columns)")

    # 5b) 写出 full_eval.csv —— 合并 P1 + gate + champions + trend 的单一事实表，
    # 替代旧版靠 ad-hoc 脚本拼出的 full_eval.csv (ic_t_stat=ic_ir 错列、
    # ls_*/grp_* 占位空列、重复 alias 列)。下游 cond_ic / audit 脚本依赖的
    # 列 (factor, ic_ir, ic_p_value, n_dates, n_dates_ic, coverage) 全部保留。
    csv_df = df
    if trend_df is not None and not trend_df.empty:
        csv_df = csv_df.merge(trend_df, on="factor", how="left")
    full_eval_cols = [
        "factor",
        "in_top",
        "n_dates",
        "n_dates_ic",
        "n_stocks",
        "ic_mean",
        "ic_std",
        "ic_ir",
        "ic_t_stat",
        "ic_pos_ratio",
        "ic_p_value",
        "ic_decay",
        "spread_return",
        "annualized_spread",
        "spread_t_stat",
        "max_drawdown",
        "turnover",
        "score",
        "coverage",
        "grp_n_groups",
        "grp_bottom_mean",
        "grp_top_mean",
        "grp_top_minus_bottom",
        "grp_monotonic",
        "gate_pass",
        "gate_ic_ir",
        "gate_t_stat",
        "gate_p_value",
        "gate_coverage",
        "gate_coverage_kind",
        "is_champion",
        "dedup_dropped",
        "ic_h1",
        "ir_h1",
        "ic_h2",
        "ir_h2",
        "delta_ir",
        "limited_coverage",
        "data_gap_pct",
    ]
    full_eval_cols = [c for c in full_eval_cols if c in csv_df.columns]
    full_eval_path = eval_dir / "full_eval.csv"
    csv_df[full_eval_cols].to_csv(full_eval_path, index=False)
    print(f"CSV → {full_eval_path} ({len(csv_df)} rows, {len(full_eval_cols)} cols)")

    # 6) 渲染并写出
    # Bug 2026-07-26: 从 result.json / dropped_factors.csv 读 target/dropped
    # 统计, 让 HTML 头部说清 1529→N 的去向, 不再只报入表数.
    stats: dict = {}
    result_json = eval_dir / "result.json"
    if result_json.exists():
        try:
            with result_json.open("r", encoding="utf-8") as f:
                rj = json.load(f)
            for k in ("n_factors_target", "n_factors_dropped"):
                if rj.get(k):
                    stats[k] = rj[k]
        except Exception as e:
            print(f"  (warn: read {result_json.name} failed: {e})")
    dropped_csv = eval_dir / "dropped_factors.csv"
    if dropped_csv.exists() and "n_factors_dropped" not in stats:
        stats["n_factors_dropped"] = len(pd.read_csv(dropped_csv))
    out_path = Path(args.out) if args.out else eval_dir / "full_eval.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html = render_html(df, trend_df=trend_df, period_str=args.period, stats=stats)
    out_path.write_text(html, encoding="utf-8")
    print(f"HTML → {out_path} ({len(html) / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

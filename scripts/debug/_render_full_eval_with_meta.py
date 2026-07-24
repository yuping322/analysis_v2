"""从已有的 full_eval.csv + factor_list.json 重新生成 HTML，加入分类/介绍/详情列。

用法：
  uv run python3 scripts/debug/_render_full_eval_with_meta.py \
      --eval-dir data_cache/temp/evaluation/evaluation_full-scan_20260722_164516_df3217/full_eval_all_1405 \
      [--factor-list /tmp/factor_list.json] \
      [--out <输出路径>]

如未指定 --factor-list，会自动调用 `analysis-v2 factor list --json` 拉取。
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
    """对字符串做 HTML 转义（& < > " '）。"""
    if s is None:
        return ""
    try:
        if pd.isna(s):
            return ""
    except (TypeError, ValueError):
        pass
    return _html.escape(str(s), quote=True)


def load_factor_list(path: Path) -> pd.DataFrame:
    """读取 factor list JSON，返回 DataFrame：factor / category / factor_intro / factor_detail."""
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


def render_html(df: pd.DataFrame, trend_df: "pd.DataFrame | None" = None) -> str:
    has_trend = trend_df is not None and not trend_df.empty
    if has_trend:
        df = df.merge(trend_df, on="factor", how="left")

    def _trend_cell(row, col: str, fmt_ndig: int = 3) -> str:
        if not has_trend:
            return "<td class='num'>—</td>"
        if col.startswith(("ic_h", "ir_h")):
            half = col.split("_")[-1]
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
            return "<td class='num'>—</td>"
        v = row.get(col)
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "<td class='num nan'>—</td>"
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

    rows_html = []
    for _, row in df.iterrows():
        cls = ""
        if row.get("is_champion"):
            cls = "champion"
        elif row.get("gate_pass"):
            cls = "pass"
        elif row.get("dedup_dropped"):
            cls = "dropped"

        intro = esc(row.get("factor_intro") or "")
        detail = esc(row.get("factor_detail") or "")
        category = esc(row.get("category") or "")
        category_intro = esc(row.get("category_intro") or "")

        # 详情折叠块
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
            + (_trend_cell(row, "ic_h1") + _trend_cell(row, "ir_h1")
               + _trend_cell(row, "ic_h2") + _trend_cell(row, "ir_h2")
               + _trend_cell(row, "delta_ir") if has_trend else "")
            + f"<td class='num'>{fmt(row.get('ic_t_stat'))}</td>"
            f"<td class='num'>{fmt(row.get('ic_p_value'), 4)}</td>"
            f"<td class='num'>{fmt_int(row.get('n_dates_ic'))}</td>"
            f"<td class='num'>{fmt(row.get('coverage'), 3)}</td>"
            f"<td class='num'>{fmt_int(row.get('n_symbols'))}</td>"
            f"<td class='num'>{fmt(row.get('ls_mean'), 6)}</td>"
            f"<td class='num'>{fmt(row.get('ls_sharpe'), 3)}</td>"
            f"<td class='num'>{fmt_int(row.get('ls_n_days'))}</td>"
            f"<td class='num'>{fmt(row.get('ls_t_stat'))}</td>"
            f"<td class='num'>{fmt(row.get('ls_p_value'), 4)}</td>"
            f"<td class='num'>{fmt(row.get('grp_top_mean'), 6)}</td>"
            f"<td class='num'>{fmt(row.get('grp_bottom_mean'), 6)}</td>"
            f"<td class='num'>{fmt(row.get('grp_top_minus_bottom'), 6)}</td>"
            f"<td class='num'>{'Yes' if row.get('grp_monotonic') else 'No'}</td>"
            f"<td class='num'>{fmt_int(row.get('grp_n_groups'))}</td>"
            f"<td class='num'>{'✓' if row.get('gate_pass') else '✗'}</td>"
            f"<td class='num'>{'★' if row.get('is_champion') else ''}</td>"
            f"<td>{esc(row.get('error', '') or '')}</td>"
            f"</tr>"
        )

    html = f"""<!doctype html>
<html lang='zh-CN'>
<head>
<meta charset='utf-8'>
<title>Full Factor Evaluation (with metadata)</title>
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
td.trend-up {{ color: #389e0d; font-weight: 500; }}
td.trend-down {{ color: #cf1322; font-weight: 500; }}
td.empty {{ color: #999; font-size: 11px; font-style: italic; }}
.legend .trend-up {{ background: #f6ffed; border: 1px solid #b7eb8f; color: #389e0d; }}
.legend .trend-down {{ background: #fff1f0; border: 1px solid #ffa39e; color: #cf1322; }}
.num.nan {{ color: #aaa; }}
.legend {{ margin: 10px 0; font-size: 12px; color: #555; }}
.legend span {{ display: inline-block; padding: 2px 6px; margin-right: 8px; border-radius: 3px; }}
.legend .champion {{ background: #fff7e6; border: 1px solid #ffd591; }}
.legend .pass {{ background: #f0faef; border: 1px solid #b7eb8f; }}
.legend .dropped {{ background: #f5f5f5; border: 1px solid #d9d9d9; opacity: 0.7; }}
</style>
</head>
<body>
<h1>Full Factor Evaluation (with metadata)</h1>
<div class='lead'>Period: 2024-01-01 ~ 2026-07-21 · 每因子跑 IC / quality / long-short / 分组 / 显著性 · 已合并 factor list 元数据（分类 / 介绍 / 详情）</div>
<div class='legend'>
  <span class='champion'>★ Champion</span>
  <span class='pass'>✓ Gate pass</span>
  <span class='dropped'>Dedup dropped</span>
  <span class='trend-up'>↑ 后半段 IC-IR 增强</span>
  <span class='trend-down'>↓ 后半段 IC-IR 衰减</span>
  <span class='empty'>无数据 = 半段时间窗内 panel < 30 stock</span>
  <span class='empty'>截面无方差 = 行业 dummy 等值全等, IC 不可计算</span>
  <span>共 {len(df)} 个因子</span>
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
  <th>n_days_IC</th>
  <th>Coverage</th>
  <th>n_symbol</th>
  <th>LS Mean</th>
  <th>LS Sharpe</th>
  <th>LS days</th>
  <th>LS t</th>
  <th>LS p</th>
  <th>Grp top ret</th>
  <th>Grp bot ret</th>
  <th>top - bot</th>
  <th>Monoton?</th>
  <th>n_groups</th>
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
    return html


def fetch_factor_list_json(out_path: Path) -> Path:
    """调用 analysis-v2 factor list --json，stdout 写到 out_path。"""
    print("Running `analysis-v2 factor list --json` (stderr warnings ignored)...")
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--eval-dir",
        required=True,
        help="包含 full_eval.csv 的目录（如 full_eval_all_1405/）",
    )
    ap.add_argument(
        "--factor-list",
        default=None,
        help="factor list JSON 路径；未传则自动调用 analysis-v2 factor list --json",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="HTML 输出路径（默认 = <eval_dir>/full_eval_with_meta.html）",
    )
    ap.add_argument(
        "--trend-csv",
        default=None,
        help="可选 trend_half_split.csv (cols: factor, ic_h1, ir_h1, ic_h2, "
             "ir_h2, delta_ir, n_h1, n_h2)",
    )
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    csv_path = eval_dir / "full_eval.csv"
    if not csv_path.exists():
        print(f"Error: {csv_path} not found", file=sys.stderr)
        return 1

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows from {csv_path}")

    # 同时合并 gate / champ（与原渲染逻辑保持一致）
    parent = eval_dir.parent
    gate_path = parent / "gate_results.csv"
    if gate_path.exists():
        gate = pd.read_csv(gate_path)
        if "gate_pass" in gate.columns:
            df = df.merge(gate[["factor", "gate_pass"]], on="factor", how="left")
            print(f"  merged gate_results.csv → gate_pass")
    champ_path = parent / "champions_dedup.csv"
    if champ_path.exists():
        champ = pd.read_csv(champ_path)
        if "kept" in champ.columns:
            kept = set(champ["kept"].dropna().tolist())
            df["is_champion"] = df["factor"].isin(kept)
            if "dropped" in champ.columns:
                dropped = set(champ["dropped"].dropna().tolist())
                df["dedup_dropped"] = df["factor"].isin(dropped)
            print(f"  merged champions_dedup.csv → kept={len(kept)}")

    # 拉 factor list 元数据
    if args.factor_list:
        fl_path = Path(args.factor_list)
    else:
        fl_path = Path("/tmp/factor_list_for_render.json")
        if not fl_path.exists():
            fetch_factor_list_json(fl_path)
    fl_df = load_factor_list(fl_path)
    print(f"Loaded {len(fl_df)} factor-list entries from {fl_path}")

    # 大小写不敏感匹配：评估表里很多因子名是全大写（如 AQI），registry 是大写或小写都有
    # 用 lower 为 key 做 fallback，避免 154 个常见因子被误判为 not in list
    fl_df_lower = fl_df.copy()
    fl_df_lower["factor_lower"] = fl_df_lower["factor"].str.lower()
    df["_factor_lower"] = df["factor"].str.lower()
    fl_keep = fl_df_lower.drop(columns=["factor"]).rename(
        columns={"factor_lower": "factor_lower"}
    )
    # 已知精确匹配的优先，剩下的再走 lower fallback
    merged = df.merge(fl_df, on="factor", how="left", indicator="_fl_exact")
    n_exact = (merged["_fl_exact"] == "both").sum()
    n_missing_exact = (merged["_fl_exact"] == "left_only").sum()
    print(f"  exact match: {n_exact}, missing: {n_missing_exact}")

    if n_missing_exact:
        sub = merged[merged["_fl_exact"] == "left_only"].copy()
        sub = sub.drop(
            columns=["category", "category_intro", "factor_intro", "factor_detail"]
        ).merge(fl_keep, left_on="_factor_lower", right_on="factor_lower", how="left")
        # sub 中 category 不空的，作为大小写匹配命中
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

    merged = merged.drop(columns=["_fl_exact", "_factor_lower"])

    trend_df = None
    if args.trend_csv:
        trend_df = pd.read_csv(args.trend_csv)
        print(f"Loaded trend: {len(trend_df)} rows from {args.trend_csv}")

    out_path = Path(args.out) if args.out else eval_dir / "full_eval_with_meta.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html = render_html(merged, trend_df=trend_df)
    out_path.write_text(html, encoding="utf-8")
    print(f"HTML → {out_path} ({len(html) / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Full factor evaluation v5 — 全 532 因子跑完整评估 + 生成 HTML 总览表。

输入：v5 P1 结果 results_p1_top.csv (含 factor / n_dates / coverage_proxy / etc)
+ v5 P2 gate / dedup 结果 (gate_results.csv, champions_dedup.csv)

输出：
  data_cache/temp/evaluation/<run_id>/
    full_eval.csv          — 每个因子一行，含全量指标
    full_eval.html         — 总览表 ( sortable, 可点击列头)
    full_eval.json         — 同 CSV 的 JSON 版本

Usage:
    uv run python3 scripts/debug/_full_eval_v5_run_full.py \\
        --src data_cache/temp/evaluation/evaluation_full-scan_20260722_164516_df3217 \\
        --workers 1
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.statistics.facade import FactorEval

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

START = "2024-01-01"
END = "2026-07-21"


def evaluate_one(
    name: str,
    cache: FactorCache,
    rets: pd.DataFrame,
    evaluator: FactorEval,
    n_groups: int = 5,
) -> dict:
    """对单个因子跑全量评估。返回一行 dict。"""
    rec: dict = {"factor": name}
    try:
        f = cache.get(name, START, END)
    except Exception as e:
        rec["error"] = f"load_fail: {type(e).__name__}: {e}"
        return rec
    if f is None or f.empty:
        rec["error"] = "no_data"
        return rec

    common_d = f.index.intersection(rets.index)
    common_s = f.columns.intersection(rets.columns)
    if len(common_d) < 5 or len(common_s) < 10:
        rec["error"] = f"insufficient_overlap d={len(common_d)} s={len(common_s)}"
        return rec
    f_a = f.loc[common_d, common_s]
    r_a = rets.loc[common_d, common_s]

    try:
        ic_series = evaluator.ic(f_a, r_a)
        ic_summary = evaluator.ic_summary(ic_series)
        rec["n_dates_ic"] = int(ic_series.notna().sum())
        rec["ic_mean"] = float(ic_summary.get("mean_ic", np.nan) or np.nan)
        rec["ic_std"] = float(ic_summary.get("std_ic", np.nan) or np.nan)
        rec["ic_ir"] = float(ic_summary.get("ir", np.nan) or np.nan)
        rec["ic_t_stat"] = float(ic_summary.get("t_stat", np.nan) or np.nan)
        rec["ic_p_value"] = float(ic_summary.get("p_value", np.nan) or np.nan)
        rec["ic_pos_pct"] = float(ic_summary.get("pos_pct", np.nan) or np.nan)
    except Exception as e:
        rec["ic_error"] = f"{type(e).__name__}"

    try:
        q = evaluator.quality(f_a)
        rec["coverage"] = float(q.get("coverage", 0) or 0)
        rec["n_symbols"] = int(q.get("n_symbols", 0) or 0)
        rec["n_dates_panel"] = int(q.get("n_dates", 0) or 0)
        rec["nan_ratio"] = float(q.get("nan_ratio", 0) or 0)
        rec["pct_outlier"] = float(q.get("pct_outlier", 0) or 0)
        rec["factor_mean"] = float(q.get("mean", np.nan) or np.nan)
        rec["factor_std"] = float(q.get("std", np.nan) or np.nan)
        rec["factor_min"] = float(q.get("min", np.nan) or np.nan)
        rec["factor_max"] = float(q.get("max", np.nan) or np.nan)
    except Exception as e:
        rec["quality_error"] = f"{type(e).__name__}"

    try:
        ls = evaluator.long_short(f_a, r_a, n_groups=10)
        ls_clean = ls.dropna()
        if len(ls_clean) >= 5:
            rec["ls_mean"] = float(ls_clean.mean())
            rec["ls_std"] = float(ls_clean.std())
            rec["ls_sharpe"] = float(
                ls_clean.mean() / ls_clean.std() * np.sqrt(252)
                if ls_clean.std() > 0
                else 0.0
            )
            rec["ls_n_days"] = len(ls_clean)
            rec["ls_cum_return"] = float((1 + ls_clean).prod() - 1)
        else:
            rec["ls_n_days"] = 0
    except Exception as e:
        rec["ls_error"] = f"{type(e).__name__}"

    try:
        sig = evaluator.significance(ls)
        if not sig.empty:
            row = sig.iloc[0]
            rec["ls_t_stat"] = float(row.get("t", np.nan) or np.nan)
            rec["ls_p_value"] = float(row.get("p", np.nan) or np.nan)
    except Exception as e:
        rec["sig_error"] = f"{type(e).__name__}"

    try:
        # n_groups 自适应：低覆盖因子降级到 2 组，避免 group_returns 失败
        n_valid_avg = int(np.ceil(rec.get("n_symbols", 0) * rec.get("coverage", 0)))
        ng = 5 if n_valid_avg >= 100 else (3 if n_valid_avg >= 30 else 2)
        gr = evaluator.group_returns(f_a, r_a, n_groups=ng)
        if not gr.empty and "mean" in gr.columns:
            rec["grp_n_groups"] = ng
            rec["grp_monotonic"] = bool(
                gr.get("monotonicity", False).iloc[0]
                if "monotonicity" in gr.columns
                else False
            )
            means = gr["mean"].tolist()
            rec["grp_means"] = json.dumps([round(m, 6) for m in means])
            rec["grp_top_minus_bottom"] = (
                float(means[-1] - means[0]) if len(means) >= 2 else 0.0
            )
            rec["grp_top_mean"] = float(means[-1])
            rec["grp_bottom_mean"] = float(means[0])
            rec["grp_top_sharpe"] = float(gr.iloc[-1].get("sharpe", 0) or 0)
            rec["grp_bottom_sharpe"] = float(gr.iloc[0].get("sharpe", 0) or 0)
        else:
            rec["grp_n_groups"] = ng
            rec["grp_monotonic"] = False
    except Exception as e:
        rec["grp_error"] = f"{type(e).__name__}"

    return rec


def _scan_all_factors() -> list[str]:
    """扫 consolidated_v3 schema 拿到全量因子列表（不受 min_files 限制）。"""
    import glob
    from collections import Counter

    import pyarrow.parquet as pq

    files = sorted(glob.glob("data_cache/factors/consolidated_v3/*/factors_*.parquet"))
    start_pd = pd.Timestamp(START)
    end_pd = pd.Timestamp(END)
    kept: list[str] = []
    for f in files:
        date_str = Path(f).stem.replace("factors_", "")
        try:
            d = pd.Timestamp(date_str)
        except Exception:
            continue
        if start_pd <= d <= end_pd:
            kept.append(f)
    if not kept:
        raise SystemExit(f"No factor files in window {START}~{END}")
    logger.info(f"Scanning schema across {len(kept)} files ({START}~{END})")
    factor_file_count: Counter = Counter()
    for f in kept:
        s = pq.read_schema(f)
        meta = {
            "date",
            "symbol",
            "__fragment_index",
            "__batch_index",
            "__last_in_fragment",
            "__filename",
        }
        cols = [c for c in s.names if c not in meta]
        for c in cols:
            factor_file_count[c] += 1
    return sorted(factor_file_count.keys())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src",
        default=None,
        help="v5 输出目录 (含 results_p1_top.csv, gate_results.csv, champions_dedup.csv). "
        "若不传则必须 --factor-list 或 --all-schema",
    )
    ap.add_argument(
        "--top-n", type=int, default=0, help="只跑 top-N 因子（0 = 跑全部，默认）"
    )
    ap.add_argument(
        "--out",
        default=None,
        help="输出目录（默认 = <src>/full_eval_<ts>/ 或 <cwd>/full_eval_<ts>/）",
    )
    ap.add_argument(
        "--factor-list",
        default=None,
        help="外部因子列表 CSV (列名 factor) — 优先于 --src",
    )
    ap.add_argument(
        "--all-schema",
        action="store_true",
        help="直接扫描 consolidated_v3 schema 全部因子 (~658)，不依赖 v5 P1",
    )
    args = ap.parse_args()

    cache = FactorCache()
    logger.info("Loading market panel...")
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    rets = close.shift(-1) / close - 1
    logger.info(f"  close shape={close.shape}")
    evaluator = FactorEval()

    # ── 决定因子列表 ──
    if args.factor_list:
        factor_df = pd.read_csv(args.factor_list)
        results_p1 = factor_df[["factor"]].copy()
        logger.info(
            f"Loaded {len(results_p1)} factors from --factor-list {args.factor_list}"
        )
    elif args.all_schema:
        results_p1 = pd.DataFrame({"factor": _scan_all_factors()})
        logger.info(f"Loaded {len(results_p1)} factors from schema scan (--all-schema)")
    elif args.src:
        src = Path(args.src)
        if not src.exists():
            print(f"Error: {src} not found", file=sys.stderr)
            return 1
        results_p1 = pd.read_csv(src / "results_p1_top.csv")
        logger.info(f"Loaded {len(results_p1)} factors from {src}/results_p1_top.csv")
    else:
        print("Error: must pass --src, --factor-list, or --all-schema", file=sys.stderr)
        return 1

    n_total = len(results_p1)
    if args.top_n > 0:
        results_p1 = results_p1.head(args.top_n)
        logger.info(f"Restricting to top {args.top_n} factors (of {n_total})")
    logger.info(f"Total factors to evaluate: {len(results_p1)}")

    out_dir = (
        Path(args.out)
        if args.out
        else (
            src / f"full_eval_{int(time.time())}"
            if args.src
            else Path(f"full_eval_{int(time.time())}")
        )
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output → {out_dir}")

    rows: list[dict] = []
    t0 = time.time()
    for i, (_, row) in enumerate(results_p1.iterrows()):
        name = row["factor"]
        try:
            rec = evaluate_one(name, cache, rets, evaluator)
        except Exception as e:
            rec = {"factor": name, "error": f"top_level: {type(e).__name__}: {e}"}
        rows.append(rec)
        if (i + 1) % 5 == 0 or (i + 1) == len(results_p1):
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 1e-6)
            eta = (len(results_p1) - (i + 1)) / max(rate, 1e-6)
            logger.info(
                f"  [{i + 1}/{len(results_p1)}] {name} done, "
                f"elapsed {elapsed:.0f}s, ETA {eta:.0f}s"
            )
        gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "full_eval.csv", index=False)
    # default=str handles np.float64 / np.int64
    records = json.loads(df.to_json(orient="records"))
    (out_dir / "full_eval.json").write_text(
        json.dumps(records, indent=2, default=str), encoding="utf-8"
    )
    logger.info(f"CSV: {out_dir / 'full_eval.csv'}  ({len(df)} rows)")

    if args.src:
        src = Path(args.src)
        gate_path = src / "gate_results.csv"
        if gate_path.exists():
            gate = pd.read_csv(gate_path)
            df = df.merge(gate[["factor", "gate_pass"]], on="factor", how="left")
        champ_path = src / "champions_dedup.csv"
        if champ_path.exists():
            champ = pd.read_csv(champ_path)
            if "kept" in champ.columns:
                kept_factors = set(champ["kept"].dropna().tolist())
                df["is_champion"] = df["factor"].isin(kept_factors)
                dropped_factors = (
                    set(champ["dropped"].dropna().tolist())
                    if "dropped" in champ.columns
                    else set()
                )
                df["dedup_dropped"] = df["factor"].isin(dropped_factors)

    logger.info("Generating HTML...")
    html = render_html(df)
    (out_dir / "full_eval.html").write_text(html, encoding="utf-8")
    logger.info(f"HTML: {out_dir / 'full_eval.html'} ({len(html) / 1024:.0f} KB)")
    return 0


def render_html(df: pd.DataFrame, trend_df: pd.DataFrame | None = None) -> str:
    """Total summary table HTML — sortable, no external deps.

    Args:
        df: full_eval 主表
        trend_df: 可选前/后半段 IC-IR 趋势数据
            cols: factor, ic_h1, ir_h1, ic_h2, ir_h2, delta_ir, n_h1, n_h2
    """
    # trend merge
    if trend_df is not None and not trend_df.empty:
        df = df.merge(trend_df, on="factor", how="left")
    has_trend = trend_df is not None and not trend_df.empty

    def _trend_cell(row, col: str, fmt_ndig: int = 3) -> str:
        """trend cell + 着色 + 空状态标签。

        empty_hX = 1 → 半段时间窗内因子面板无足够数据 (<30 stock)
        empty_hX = 2 → 因子有足够数据但 IC 算不出 (截面方差=0, 行业 dummy 等)
        """
        if not has_trend:
            return "<td class='num'>—</td>"
        # 检查 empty 标签 (只对 ic_hX / ir_hX 列起作用)
        if col.startswith(("ic_h", "ir_h")):
            half = col.rsplit("_", maxsplit=1)[-1]  # 'h1' / 'h2'
            empty_key = f"empty_{half}"
            if empty_key in row.index:
                empty_flag = row.get(empty_key)
                if empty_flag == 1:
                    label = "无数据"
                    tip = "该因子在前/后半段时间窗内非 NaN stock < 30, 截面 IC 不可计算"
                    return f"<td class='num empty' title='{tip}'>{label}</td>"
                if empty_flag == 2:
                    label = "截面无方差"
                    tip = "该因子半段时间窗内虽 panel 有数据, 但每日截面方差≈0 (行业 dummy 或值全等), IC 算不出"
                    return f"<td class='num empty' title='{tip}'>{label}</td>"
        if col not in row.index:
            return "<td class='num'>—</td>"
        v = row.get(col)
        if v is None or (not isinstance(v, str) and pd.isna(v)):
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
        rows_html.append(
            f"<tr class='{cls}'>"
            f"<td>{row['factor']}</td>"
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
            f"<td class='num'>{_safe_int(row.get('n_dates_ic'))}</td>"
            f"<td class='num'>{fmt(row.get('coverage'), 3)}</td>"
            f"<td class='num'>{_safe_int(row.get('n_symbols'))}</td>"
            f"<td class='num'>{fmt(row.get('ls_mean'), 6)}</td>"
            f"<td class='num'>{fmt(row.get('ls_sharpe'), 3)}</td>"
            f"<td class='num'>{_safe_int(row.get('ls_n_days'))}</td>"
            f"<td class='num'>{fmt(row.get('ls_t_stat'))}</td>"
            f"<td class='num'>{fmt(row.get('ls_p_value'), 4)}</td>"
            f"<td class='num'>{fmt(row.get('grp_top_mean'), 6)}</td>"
            f"<td class='num'>{fmt(row.get('grp_bottom_mean'), 6)}</td>"
            f"<td class='num'>{fmt(row.get('grp_top_minus_bottom'), 6)}</td>"
            f"<td class='num'>{'Yes' if row.get('grp_monotonic') else 'No'}</td>"
            f"<td class='num'>{'✓' if row.get('gate_pass') else '✗'}</td>"
            f"<td class='num'>{'★' if row.get('is_champion') else ''}</td>"
            f"<td>{row.get('error', '') or ''}</td>"
            f"</tr>"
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
th:first-child {{ text-align: left; }}
td {{ padding: 4px 10px; border-bottom: 1px solid #eee; text-align: right;
      font-variant-numeric: tabular-nums; }}
td:first-child {{ text-align: left; font-family: 'SF Mono', monospace; }}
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
<h1>Full Factor Evaluation</h1>
<div class='lead'>Period: 2024-01-01 ~ 2026-07-21 · 每因子跑 IC / quality / long-short / 分组 / 显著性</div>
<div class='legend'>
  <span class='champion'>★ Champion</span>
  <span class='pass'>✓ Gate pass</span>
  <span class='dropped'>Dedup dropped</span>
  <span class='trend-up'>↑ 后半段 IC-IR 增强</span>
  <span class='trend-down'>↓ 后半段 IC-IR 衰减</span>
  <span class='empty'>无数据 = 半段时间窗内因子 panel < 30 stock</span>
  <span class='empty'>截面无方差 = 行业 dummy 等值全等, IC 不可计算</span>
  <span>共 {len(df)} 个因子</span>
</div>
<table id='t'>
<thead><tr>
  <th>Factor</th>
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


def fmt(v, ndigits=4) -> str:
    if v is None:
        return "—"
    try:
        if pd.isna(v):
            return "—"
    except Exception:
        pass
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        return f"{v:.{ndigits}f}"
    return str(v)


def _safe_int(v) -> str:
    """int() 容错：NaN / None / 不能转的返回 '—'。"""
    if v is None:
        return "—"
    try:
        if pd.isna(v):
            return "—"
    except Exception:
        pass
    try:
        return str(int(v))
    except Exception:
        return str(v)


if __name__ == "__main__":
    sys.exit(main())

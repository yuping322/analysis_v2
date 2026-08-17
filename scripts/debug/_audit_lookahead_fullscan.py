"""全因子表 Lookahead Bias 审计与分类（方案 §9 入口）.

输入: full_eval.csv (含 factor 列, 1405 行)
输出: data_cache/temp/audit/audit_lookahead_<ts>/{factor_inventory.csv,
        factor_inventory.html, report.md, manifest.json, checkpoints/}

跑法:
    uv run python3 scripts/debug/_audit_lookahead_fullscan.py \
        --src data_cache/temp/evaluation/evaluation_full-scan_20260722_164516_df3217/full_eval_all_1405/full_eval.csv \
        --start 2024-01-01 --end 2026-07-21 \
        --workers 4

按 docs/plans/audit_lookahead_fullscan_20260723.md 8 step 执行。仅分析，不改代码。
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("audit_lookahead")

# ─────────────────── 全局常量 ───────────────────
_DEFAULT_START = "2024-01-01"
_DEFAULT_END = "2026-07-21"
START = _DEFAULT_START
END = _DEFAULT_END

# label 列白名单（class=label）：不参与 IC 评分
LABEL_NAMES = {
    "future_return_1d",
    "future_return_5d",
    "future_return_10d",
    "returns",
    "returns_5d",
    "returns_10d",
    "ret_1d",
    "ret_5d",
    "fwd_return_1d",
    "fwd_return_5d",
    "fwd_return_10d",
    "log_return_1d",
    "log_returns",
}

# 元数据列：直接 class=meta_data
META_NAMES = {
    "symbol",
    "name",
    "ann_date",
    "end_date",
    "report_type",
    "industry",
    "sw_industry",
    "concept",
    "date",
    "trade_date",
    "list_date",
    "delist_date",
    "stock_code",
    "ts_code",
}

# 关键 IC 评估窗口（与原 full_eval 一致，避免乱跑）
MIN_DATES_IC_RELIABLE = 30  # < 30 视为薄样本

# 检测器权重（方案 §3）
W_D1 = 30
W_D2 = 25
W_D3 = 15
W_D4 = 20
W_D5 = 10


# ─────────────────── Step 1+2: 因子分类 ───────────────────


def classify_factor(name: str, meta: dict | None) -> tuple[str, str]:
    """根据因子名字和 registry meta 归 class / subclass。"""
    if name in LABEL_NAMES or name.startswith("label_") or name.startswith("target_"):
        return "label", name.split("_", maxsplit=1)[0] if "_" in name else "label"
    if name in META_NAMES:
        return "meta_data", name
    if (
        name.startswith("dt_")
        or name.startswith("block_deal_")
        or name.startswith("dragon_tiger_")
    ):
        return "event_flow", "dragon_tiger" if name.startswith("dt_") else "block_deal"
    if name.startswith("raw_money_flow_"):
        return "event_flow", "money_flow"
    if re.match(r"^raw_[a-z_]+_lag\d+$", name):
        base = re.match(r"^raw_(.*?)_lag\d+$", name)
        return "raw_price_volume", f"raw_{base.group(1)}_lag" if base else "raw_pv_lag"
    if name in {
        "close",
        "open",
        "high",
        "low",
        "amount",
        "volume",
        "vwap",
        "pe",
        "pb",
        "ps",
        "pcf",
        "market_cap",
        "circulating_cap",
        "capitalization",
        "total_share",
    }:
        return "raw_price_volume", "raw_today"
    if name.startswith("alpha101_"):
        return "derived_alpha", "alpha101"
    if name.startswith("qlib_alpha158_"):
        return "derived_alpha", "qlib_alpha158"
    if name.startswith("talib_"):
        return "derived_alpha", "talib"
    if name.startswith("prod_"):
        return "derived_alpha", "production_pool"
    if name.startswith("emac_") or name in {"mac60", "mac120", "mac20", "mac26"}:
        return "derived_alpha", "emac"
    if name.startswith("cr_") or name in {"cr10", "cr20", "cr60"}:
        return "derived_alpha", "cr"
    if name in {"rsi", "mfi14", "mfi", "obv_slope"} or name.startswith("rsi"):
        return "derived_alpha", "classic_ta"
    if name in {
        "gold_vol",
        "gold_ts_momentum",
        "fx_vol",
        "oil_vol",
        "agriculture_forestry_fishery",
        "cpi_yoy",
        "pmi",
    } or name.startswith(
        ("gold_", "oil_", "fx_", "agriculture_", "cpi_", "pmi_", "gdp_")
    ):
        return "macro_factor", "macro"
    cat = (meta or {}).get("category", "")
    if cat == "defense_event":
        return "event_flow", "defense_event"
    if cat == "alpha101":
        return "derived_alpha", "alpha101"
    if cat in {"valuation", "fundamental"}:
        return "derived_alpha", cat
    return "derived_alpha", "other"


# ─────────────────── Step 3: Detector 1 - 显式 lookahead ───────────────────

_RE_LOOKAHEAD = re.compile(
    r"shift\(\s*-\d|\.lead\(|forward|lead\s*\(|next_day|t\+1|tomorrow"
)


def detector_1(name: str, expr_str: str | None) -> tuple[int, str]:
    """返回 (0/1/2, reason)."""
    if expr_str and _RE_LOOKAHEAD.search(expr_str):
        return 2, f"expr 含 lookahead pattern: {expr_str[:80]}"
    if re.match(r"^(future_|next_|forward_|lead_|fwd_)", name):
        return 1, f"factor 名以未来前缀开头: {name}"
    return 0, ""


# ─────────────────── Step 4: Detector 2 - IC 错位对照 ───────────────────


def detector_2(
    factor_panel: pd.DataFrame,
    rets_t1: pd.DataFrame,
    rets_t0: pd.DataFrame,
    evaluator,
    n_dates_ic: float,
    min_obs: int = 5,
) -> tuple[int, float, float, bool]:
    """
    返回 (d2_score 0/1/2, ic_correct_mean, ic_wrong_mean, sign_flip).

    n_dates_ic < MIN_DATES_IC_RELIABLE → 直接 d2_score=2 (薄样本)。
    """
    if n_dates_ic < MIN_DATES_IC_RELIABLE:
        return 2, float("nan"), float("nan"), False

    common_d = factor_panel.index.intersection(rets_t1.index)
    common_s = factor_panel.columns.intersection(rets_t1.columns)
    if len(common_d) < min_obs or len(common_s) < 10:
        return 2, float("nan"), float("nan"), False  # 数据过少视为可疑

    f_a = factor_panel.loc[common_d, common_s]
    r_a1 = rets_t1.loc[common_d, common_s]
    r_a0 = rets_t0.loc[common_d, common_s]

    try:
        ic_c = evaluator.ic(f_a, r_a1)
        ic_w = evaluator.ic(f_a, r_a0)
    except Exception:
        return 2, float("nan"), float("nan"), False

    ic_c_mean = float(ic_c.dropna().mean()) if ic_c.notna().any() else float("nan")
    ic_w_mean = float(ic_w.dropna().mean()) if ic_w.notna().any() else float("nan")

    if np.isnan(ic_c_mean) or np.isnan(ic_w_mean):
        return 2, ic_c_mean, ic_w_mean, False

    sign_flip = (ic_c_mean > 0) != (ic_w_mean > 0)
    abs_c, abs_w = abs(ic_c_mean), abs(ic_w_mean)

    if abs_w > abs_c * 1.5 and not sign_flip:
        return 2, ic_c_mean, ic_w_mean, sign_flip
    if sign_flip or abs_w > abs_c:
        return 1, ic_c_mean, ic_w_mean, sign_flip
    return 0, ic_c_mean, ic_w_mean, sign_flip


# ─────────────────── Step 5: Detector 3 - lag 家族方向性 ───────────────────


def detector_3_for_family(family_df: pd.DataFrame) -> dict[str, int]:
    """family_df: 含 factor/lag/ic_correct_mean 列，按 lag 排序.
    返回 {factor: d3_score}.
    """
    out: dict[str, int] = {}
    if family_df.empty:
        return out
    lag0_ic = family_df[family_df["lag"] == 0]["ic_correct_mean"].values
    lag1_ic = family_df[family_df["lag"] == 1]["ic_correct_mean"].values
    lag5_ic = family_df[family_df["lag"] == 5]["ic_correct_mean"].values
    overall_mean = family_df["ic_correct_mean"].abs().mean()

    for _, r in family_df.iterrows():
        score = 0
        if len(lag0_ic):
            # lag0 反最弱 OR 反号 → 高分
            if overall_mean > 0:
                lag0_abs = abs(lag0_ic[0])
                if len(lag5_ic) and (lag0_abs < abs(lag5_ic[0]) * 0.7):
                    score = 2
            if len(lag0_ic) and len(lag1_ic) and (lag0_ic[0] * lag1_ic[0] < 0):
                score = 2
        out[r["factor"]] = max(
            score, 1 if score == 0 and r.get("sign_flip", False) else score
        )
    return out


# ─────────────────── Step 6: Detector 4 - IR/样本量匹配 ───────────────────


def detector_4(ic_ir: float, n_dates_ic: float) -> int:
    if pd.isna(ic_ir) or pd.isna(n_dates_ic):
        return 0
    abs_ir = abs(ic_ir)
    if abs_ir >= 5 and n_dates_ic >= 60:
        return 2
    if (abs_ir >= 3 and n_dates_ic < 30) or (3 <= abs_ir < 5 and n_dates_ic >= 60):
        return 1
    if abs_ir >= 3 and n_dates_ic < 30:
        return 2  # 薄样本灌水也算可疑
    return 0


# ─────────────────── Step 7: Detector 5 - 经济含义合理性 ───────────────────

_DEF5_PRIOR = {
    "production_pool": 2,
    "dragon_tiger": 2,
    "money_flow": 2,
    "raw_today": 2,
    "raw_pv_lag": 2,
    "raw_amount_lag": 2,
    "raw_volume_lag": 2,
    "raw_close_lag": 2,
    "raw_open_lag": 2,
    "alpha101": 0,
    "qlib_alpha158": 0,
    "talib": 0,
    "emac": 0,
    "cr": 0,
    "classic_ta": 0,
    "valuation": 1,
    "fundamental": 1,
    "other": 1,
    "macro": 1,
}


def detector_5(subclass: str, ic_ir: float, family_median_ir: float) -> int:
    if pd.isna(ic_ir):
        return 0
    prior = _DEF5_PRIOR.get(subclass, 1)
    median = max(family_median_ir, 0.5)
    if prior >= 2 and abs(ic_ir) > median * 2:
        return 2
    if prior >= 2 and abs(ic_ir) > median:
        return 1
    if prior == 1 and abs(ic_ir) > median * 2:
        return 1
    return 0


# ─────────────────── 单因子 worker：把 step 1-7 合到一个函数里 ───────────────────

# 进程级共享资源（fork 后子进程继承）
_GLOBAL: dict = {}


def _init_worker(start: str, end: str, fe_lookup_slim: dict | None = None) -> None:
    from analysis_v2.core import FactorCache
    from analysis_v2.evaluation.statistics.audit import (
        run_lookahead_audit,
    )

    _GLOBAL["lookahead_audit"] = run_lookahead_audit
    cache = FactorCache()
    ohlcv = cache.load_market_panel(start, end)
    close = ohlcv["close"]
    _GLOBAL["cache"] = cache
    _GLOBAL["close"] = close
    _GLOBAL["rets_t1"] = close.shift(-1) / close - 1
    _GLOBAL["rets_t0"] = close.pct_change()
    if fe_lookup_slim is not None:
        _GLOBAL["fe_lookup"] = fe_lookup_slim


def _process_one(factor_name: str) -> dict:
    """ProcessPoolExecutor 单任务体。"""
    cache = _GLOBAL["cache"]
    run_lookahead = _GLOBAL["lookahead_audit"]
    rets_t1 = _GLOBAL["rets_t1"]
    rets_t0 = _GLOBAL["rets_t0"]
    close = _GLOBAL["close"]
    from analysis_v2.evaluation.statistics.audit import classify_factor
    from analysis_v2.factors.base import FactorRegistry

    rec: dict = {"factor": factor_name}

    # 拉注册信息
    try:
        reg = FactorRegistry.get(factor_name)
        rec["registry_registered"] = "Y"
        rec["expr_str"] = getattr(reg, "expression", None) or ""
        rec["registry_category"] = getattr(reg, "category", "") or ""
        m = FactorRegistry.get_meta(factor_name)
    except Exception:
        rec["registry_registered"] = "N"
        rec["expr_str"] = ""
        rec["registry_category"] = ""
        m = None

    # 分类
    cls, subcls = classify_factor(factor_name, m)
    rec["class"] = cls
    rec["subclass"] = subcls

    # 先从 fe_lookup 取 full_eval 基线（n_dates_ic / ic_ir / coverage）—— 对所有 class 都需要
    fe_row = _GLOBAL.get("fe_lookup", {}).get(factor_name, {})
    n_dates_ic = float(fe_row.get("n_dates_ic", 0))
    ic_ir_fe = float(fe_row.get("ic_ir", float("nan")))
    coverage_fe = float(fe_row.get("coverage", 0))
    rec["n_dates_ic"] = n_dates_ic
    rec["ic_ir"] = ic_ir_fe
    rec["coverage"] = coverage_fe

    # label/meta_data：跳过 IC 检测
    if cls in ("label", "meta_data"):
        rec["ic_correct_mean"] = float("nan")
        rec["ic_wrong_mean"] = float("nan")
        rec["sign_flip"] = False
        rec["d2_score"] = 0
        return rec

    # 拉面板
    try:
        f = cache.get(factor_name, START, END)
    except Exception as e:
        rec["error"] = f"load_fail: {type(e).__name__}: {e}"
        rec["d2_score"] = 2
        return rec
    if f is None or f.empty:
        rec["error"] = "no_data"
        rec["d2_score"] = 2
        return rec

    rec["n_dates_in_panel"] = int(f.shape[0])

    # 调用 lookahead_audit API
    result = run_lookahead(
        factor_panel=f,
        close_panel=close,
        factor_name=factor_name,
        expr_str=rec["expr_str"] or None,
        registry_meta=m,
        n_dates_ic=n_dates_ic,
        ic_ir=ic_ir_fe,
        coverage=coverage_fe,
        factor_class=cls,
        subclass=subcls,
    )

    # 从 result 取 d1/d2/d4/d5
    rec["d1_score"] = result.d1_score
    rec["d1_reason"] = result.details.get("expr_str", "")
    rec["d2_score"] = result.d2_score
    rec["d4_score"] = result.d4_score
    rec["d5_score"] = result.d5_score
    rec["ic_correct_mean"] = result.ic_correct_mean
    rec["ic_wrong_mean"] = result.ic_wrong_mean
    rec["sign_flip"] = result.sign_flip

    # lag 字段（ Detector 3 后处理）
    if re.match(r"^.*_lag\d+$", factor_name):
        m = re.search(r"_lag(\d+)$", factor_name)
        rec["lag"] = int(m.group(1))
    else:
        rec["lag"] = None

    return rec


# ─────────────────── step 5 (Detector 3) 后处理 ───────────────────


def _postprocess_detector3(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df["d3_score"] = 0
    lag_mask = df["factor"].str.match(r"^raw_[a-z_]+_lag\d+$", na=False)
    lag_df = df[lag_mask].copy()
    if lag_df.empty:
        return df
    # 抽 family prefix
    lag_df["family"] = lag_df["factor"].str.replace(r"_lag\d+$", "", regex=True)
    for _family, group in lag_df.groupby("family"):
        sub = group.sort_values("lag")
        scores = detector_3_for_family(
            sub[["factor", "lag", "ic_correct_mean"]].rename(
                columns={"ic_correct_mean": "ic_correct_mean"}
            )
        )
        for factor, s in scores.items():
            df.loc[df["factor"] == factor, "d3_score"] = s
    return df


# ─────────────────── step 6-7 汇总打分 ───────────────────


def _final_score(row) -> int:
    return (
        row["d1_score"] * W_D1
        + row["d2_score"] * W_D2
        + row["d3_score"] * W_D3
        + row["d4_score"] * W_D4
        + row["d5_score"] * W_D5
    )


def _level(score: int) -> str:
    if score >= 70:
        return "critical"
    if score >= 40:
        return "high"
    if score >= 20:
        return "medium"
    return "low"


def _postprocess_detector4_5(df: pd.DataFrame) -> pd.DataFrame:
    """d4 from full_eval (ic_ir / n_dates_ic), d5 from subclass + family_median."""
    if df.empty:
        return df
    df = df.copy()
    # d4
    df["d4_score"] = df.apply(
        lambda r: (
            detector_4(r.get("ic_ir", float("nan")), r.get("n_dates_ic", 0))
            if r.get("class") not in ("label", "meta_data")
            else 0
        ),
        axis=1,
    )
    # d5: family median |IR| over valid factors (n_dates≥30)
    valid = df[(df["n_dates_ic"] >= 30) & df["ic_ir"].notna()]
    valid = valid.assign(abs_ir=valid["ic_ir"].abs())
    if not valid.empty:
        family_med = valid.groupby("subclass")["abs_ir"].median().to_dict()
    else:
        family_med = {}
    df["d5_score"] = df.apply(
        lambda r: (
            detector_5(
                r.get("subclass", ""),
                r.get("ic_ir", float("nan")),
                family_med.get(r.get("subclass", ""), 1.0),
            )
            if r.get("class") not in ("label", "meta_data")
            else 0
        ),
        axis=1,
    )
    return df


# ─────────────────── HTML 渲染 ───────────────────

_LEVEL_COLOR = {
    "critical": "#dc3545",
    "high": "#fd7e14",
    "medium": "#ffc107",
    "low": "#28a745",
}


def render_html(df: pd.DataFrame, out_path: Path) -> None:
    """渲染分类标记 + 关键列的 HTML 总览表。"""
    cols = [
        "factor",
        "class",
        "subclass",
        "lookahead_score",
        "level",
        "d1_score",
        "d2_score",
        "d3_score",
        "d4_score",
        "d5_score",
        "ic_correct_mean",
        "ic_wrong_mean",
        "sign_flip",
        "n_dates_ic",
        "ic_ir",
        "coverage",
        "registry_registered",
        "expr_str",
    ]
    cols = [c for c in cols if c in df.columns]
    sub = df[cols].copy()
    sub["lookahead_score"] = sub["lookahead_score"].round(1)
    for c in ["ic_correct_mean", "ic_wrong_mean", "ic_ir", "coverage"]:
        if c in sub.columns:
            sub[c] = sub[c].astype(float).round(4)

    rows_html = []
    for _, r in sub.iterrows():
        level = r.get("level", "low")
        color = _LEVEL_COLOR.get(level, "#999")
        row = []
        for c in cols:
            v = r[c]
            if c == "level":
                cell = f'<td style="background:{color};color:#fff">{v}</td>'
            elif c == "lookahead_score":
                cell = f'<td style="background:{color};color:#fff;font-weight:bold">{v}</td>'
            elif c == "sign_flip" and bool(v):
                cell = '<td style="color:#dc3545;font-weight:bold">Y</td>'
            elif c == "d1_score" and int(v) >= 2:
                cell = f'<td style="color:#dc3545;font-weight:bold">{v}</td>'
            elif c == "d2_score" and int(v) >= 2:
                cell = f'<td style="color:#dc3545;font-weight:bold">{v}</td>'
            elif c == "d3_score" and int(v) >= 2:
                cell = f'<td style="color:#dc3545;font-weight:bold">{v}</td>'
            elif c == "d4_score" and int(v) >= 2:
                cell = f'<td style="color:#dc3545;font-weight:bold">{v}</td>'
            elif c == "expr_str" and v:
                s = str(v)[:80]
                cell = f"<td title='{str(v).replace(chr(39), '')}'>{s}</td>"
            elif pd.isna(v):
                cell = "<td></td>"
            else:
                cell = f"<td>{v}</td>"
            row.append(cell)
        rows_html.append("<tr>" + "".join(row) + "</tr>")

    head = "".join(f"<th>{c}</th>" for c in cols)
    html = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>Lookahead Audit Inventory</title>
<style>
body {{ font-family: -apple-system, monospace; font-size: 12px; margin: 20px; }}
h1 {{ font-size: 18px; }}
table {{ border-collapse: collapse; width: 100%; }}
th {{ background: #f0f0f0; padding: 6px 8px; text-align: left; border: 1px solid #ddd; position: sticky; top: 0; cursor: pointer; }}
td {{ padding: 4px 6px; border: 1px solid #ddd; }}
tr:hover {{ background: #fafafa; }}
.bar {{ background: #eee; height: 4px; }}
.bar > div {{ height: 100%; background: #dc3545; }}
.legend {{ margin: 10px 0; }}
.legend span {{ display: inline-block; padding: 2px 8px; color: #fff; margin-right: 8px; font-size: 11px; }}
input {{ padding: 4px 8px; margin: 5px 0; }}
</style></head>
<body>
<h1>Lookahead Audit Inventory ({len(df)} factors)</h1>
<div class="legend">
  <span style="background:#dc3545">critical ≥70</span>
  <span style="background:#fd7e14">high 40-69</span>
  <span style="background:#ffc107;color:#000">medium 20-39</span>
  <span style="background:#28a745">low 0-19</span>
</div>
<input type="text" id="search" placeholder="按因子名过滤..." onkeyup="filter()">
<table id="tb"><thead><tr>{head}</tr></thead><tbody>{"".join(rows_html)}</tbody></table>
<script>
function filter() {{
  var s = document.getElementById('search').value.toLowerCase();
  document.querySelectorAll('#tb tbody tr').forEach(function(tr) {{
    var f = tr.cells[0].textContent.toLowerCase();
    tr.style.display = f.indexOf(s) >= 0 ? '' : 'none';
  }});
}}
</script>
</body></html>"""
    out_path.write_text(html, encoding="utf-8")


# ─────────────────── report.md 生成 ───────────────────


def render_report(
    df: pd.DataFrame,
    out_path: Path,
    manifest: dict,
) -> None:
    lines: list[str] = []
    lines.append("# 全因子表 Lookahead Bias 审计报告\n")
    lines.append(f"- 生成时间: {manifest['finished_at']}")
    lines.append(f"- 因子总数: {len(df)}")
    lines.append(f"- 时间窗口: {START} ~ {END}")
    lines.append(f"- 数据来源: {manifest.get('src', '')}")
    lines.append(
        f"- git SHA: {manifest.get('git_sha', '')[:8] if manifest.get('git_sha') else 'unknown'}"
    )
    lines.append("")

    # 总体按 class 分布
    by_class = df.groupby("class").size().sort_values(ascending=False)
    lines.append("## 1. 按 class 分布\n")
    lines.append("| class | count |")
    lines.append("|---|---|")
    for k, v in by_class.items():
        lines.append(f"| {k} | {v} |")
    lines.append("")

    # 按 level 分布
    by_level = (
        df.groupby("level")
        .size()
        .reindex(["critical", "high", "medium", "low"])
        .fillna(0)
        .astype(int)
    )
    lines.append("## 2. 按 level 分布\n")
    lines.append("| level | count |")
    lines.append("|---|---|")
    for k, v in by_level.items():
        lines.append(f"| {k} | {v} |")
    lines.append("")

    # critical 清单（ 全部列出 ）
    crit = df[df["level"] == "critical"].sort_values("lookahead_score", ascending=False)
    lines.append(f"## 3. Critical 清单 ({len(crit)} 个，按 score 降序)\n")
    if len(crit):
        cols = [
            "factor",
            "class",
            "subclass",
            "lookahead_score",
            "d1_score",
            "d2_score",
            "d3_score",
            "d4_score",
            "d5_score",
            "ic_correct_mean",
            "ic_wrong_mean",
            "sign_flip",
            "n_dates_ic",
            "ic_ir",
        ]
        cols = [c for c in cols if c in crit.columns]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---"] * len(cols)) + "|")
        for _, r in crit.iterrows():
            cells = []
            for c in cols:
                v = r[c]
                if pd.isna(v):
                    cells.append("")
                elif isinstance(v, float):
                    cells.append(f"{v:.4f}")
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # 高可疑 TOP-50
    high = (
        df[df["level"] == "high"]
        .sort_values("lookahead_score", ascending=False)
        .head(50)
    )
    lines.append(f"## 4. High 可疑 TOP-50 ({len(high)} 个)\n")
    if len(high):
        cols = [
            "factor",
            "class",
            "subclass",
            "lookahead_score",
            "d2_score",
            "d4_score",
            "d5_score",
            "ic_correct_mean",
            "ic_wrong_mean",
            "sign_flip",
            "n_dates_ic",
            "ic_ir",
        ]
        cols = [c for c in cols if c in high.columns]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---"] * len(cols)) + "|")
        for _, r in high.iterrows():
            cells = []
            for c in cols:
                v = r[c]
                if pd.isna(v):
                    cells.append("")
                elif isinstance(v, float):
                    cells.append(f"{v:.4f}")
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # lag 家族 IC 序列（每族一行）
    lines.append("## 5. lag 家族 IC 衰减表\n")
    lag_df = df[df["factor"].str.match(r"^raw_[a-z_]+_lag\d+$", na=False)].copy()
    if not lag_df.empty:
        lag_df["family"] = lag_df["factor"].str.replace(r"_lag\d+$", "", regex=True)
        lag_df["lag"] = lag_df["factor"].str.extract(r"_lag(\d+)$").astype(int)
        lines.append(
            "| family | lag0 IC | lag1 IC | lag3 IC | lag5 IC | lag10 IC | lag20 IC |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for fam, g in lag_df.groupby("family"):
            g = g.sort_values("lag")
            by_lag = dict(zip(g["lag"], g["ic_correct_mean"], strict=False))
            row = [fam]
            for L in [0, 1, 3, 5, 10, 20]:
                v = by_lag.get(L, float("nan"))
                row.append(f"{v:.4f}" if not pd.isna(v) else "-")
            lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # 抽样验证案例
    lines.append("## 6. 抽样验证案例（每 class 2 个）\n")
    samples: list[pd.DataFrame] = []
    for _cls, g in df.groupby("class"):
        s = g.sample(min(2, len(g)), random_state=42)
        samples.append(s)
    if samples:
        samp = pd.concat(samples)
        cols = [
            "factor",
            "class",
            "subclass",
            "lookahead_score",
            "level",
            "ic_correct_mean",
            "ic_wrong_mean",
            "sign_flip",
            "ic_ir",
            "n_dates_ic",
        ]
        cols = [c for c in cols if c in samp.columns]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---"] * len(cols)) + "|")
        for _, r in samp.iterrows():
            cells = []
            for c in cols:
                v = r[c]
                if pd.isna(v):
                    cells.append("")
                elif isinstance(v, float):
                    cells.append(f"{v:.4f}")
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # 下一步建议
    lines.append("## 7. 下一步建议\n")
    crit_label = df[(df["level"] == "critical") & (df["class"] == "label")]
    crit_event = df[(df["level"] == "critical") & (df["class"] == "event_flow")]
    crit_alpha = df[(df["level"] == "critical") & (df["class"] == "derived_alpha")]
    high_alpha = df[(df["level"] == "high") & (df["class"] == "derived_alpha")]
    lines.append(
        f"- **label 类 critical**: {len(crit_label)} 个 — 应从因子列表排除，不参与 IC 排名（不影响 label 列本身的可用性）"
    )
    lines.append(
        f"- **event_flow 类 critical**: {len(crit_event)} 个 — 需逐因子 PIT audit，检查事件聚合窗口是否含未来信息"
    )
    lines.append(
        f"- **derived_alpha 类 critical**: {len(crit_alpha)} 个 — 需复核表达式与面板对齐方向"
    )
    lines.append(
        f"- **derived_alpha 类 high**: {len(high_alpha)} 个 — 抽样 IC shift 验证"
    )
    lines.append("- **macro_factor + n_dates<30**: 直接设 min_dates_ic>=30 门槛即可")
    lines.append("- **lag 家族反号**: 已在 §5 表中标识，需独立 audit 面板构建路径")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


# ─────────────────── 主流程 ───────────────────


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="full_eval.csv 路径")
    ap.add_argument("--start", default=_DEFAULT_START)
    ap.add_argument("--end", default=_DEFAULT_END)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    global START, END
    START = args.start
    END = args.end

    src = Path(args.src)
    if not src.exists():
        print(f"Error: {src} not found", file=sys.stderr)
        return 1

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = (
        Path(args.out)
        if args.out
        else Path(f"data_cache/temp/audit/audit_lookahead_{ts}")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    logger.info(f"Output → {out_dir}")

    # 读 full_eval（拿 ic_ir / n_dates_ic / coverage 基线）
    fe = pd.read_csv(src)
    logger.info(f"Loaded {len(fe)} factors from {src}")

    import subprocess

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()

    # 注: 巨因子列表
    factor_names = fe["factor"].tolist()
    fe_lookup = {r["factor"]: r for _, r in fe.iterrows()}

    # 把 fe_lookup 拆出关键字段塞 global（fork 后子进程继承）
    # 不要塞整 row (Series)，只塞 dict-of-dict
    fe_lookup_slim = {
        r["factor"]: {
            "n_dates_ic": float(r["n_dates_ic"]),
            "ic_ir": float(r["ic_ir"]) if not pd.isna(r["ic_ir"]) else float("nan"),
            "coverage": float(r["coverage"]) if not pd.isna(r["coverage"]) else 0.0,
        }
        for _, r in fe.iterrows()
    }

    rows: list[dict] = []
    t0 = time.time()

    # 进程池
    workers = max(1, args.workers)
    if workers == 1:
        _init_worker(START, END, fe_lookup_slim)
        for i, n in enumerate(factor_names):
            try:
                rec = _process_one(n)
            except Exception as e:
                rec = {"factor": n, "error": f"top_level: {type(e).__name__}: {e}"}
            rows.append(rec)
            if (i + 1) % 25 == 0:
                pd.DataFrame(rows).to_csv(
                    ckpt_dir / f"checkpoint_{i // 25:04d}.csv", index=False
                )
                elapsed = time.time() - t0
                eta = (len(factor_names) - (i + 1)) / max((i + 1) / elapsed, 1e-9)
                logger.info(
                    f"  [{i + 1}/{len(factor_names)}] {n} done, elapsed {elapsed:.0f}s, ETA {eta:.0f}s"
                )
                gc.collect()
    else:
        # fork 模式：主进程先初始化 _GLOBAL（含 fe_lookup），fork 后子进程直接继承内存。
        import multiprocessing as mp

        ctx = mp.get_context("fork")
        _init_worker(START, END, fe_lookup_slim)
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futures = {
                ex.submit(_process_one, n): i for i, n in enumerate(factor_names)
            }
            done = 0
            for f in as_completed(futures):
                i, n = futures[f], factor_names[futures[f]]
                try:
                    rec = f.result()
                except Exception as e:
                    rec = {"factor": n, "error": f"top_level: {type(e).__name__}: {e}"}
                rows.append(rec)
                done += 1
                if done % 25 == 0:
                    pd.DataFrame(rows).to_csv(
                        ckpt_dir / f"checkpoint_{done // 25:04d}.csv", index=False
                    )
                    elapsed = time.time() - t0
                    eta = (len(factor_names) - done) / max(done / elapsed, 1e-9)
                    logger.info(
                        f"  [{done}/{len(factor_names)}] last={rec.get('factor', '?')} elapsed {elapsed:.0f}s, ETA {eta:.0f}s"
                    )
                    gc.collect()

    # 合并 + 后处理
    logger.info("Post-processing...")
    df = pd.DataFrame(rows)

    # 合并 full_eval 的 ic_ir / n_dates_ic / coverage（如果 worker 没塞全）
    for col in ["n_dates_ic", "ic_ir", "coverage"]:
        if col not in df.columns:
            df[col] = df["factor"].map(
                lambda n: fe_lookup.get(n, {}).get(col, float("nan"))
            )

    # Step 5: Detector 3 后处理 (lag 家族)
    df = _postprocess_detector3(df)

    # Step 6-7: Detector 4-5
    df = _postprocess_detector4_5(df)

    # 总分 + level
    df["lookahead_score"] = df.apply(_final_score, axis=1).astype(float)
    df["level"] = df["lookahead_score"].map(_level)

    # 写主表
    df.to_csv(out_dir / "factor_inventory.csv", index=False)
    render_html(df, out_dir / "factor_inventory.html")

    # 跑 report
    finished = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest = {
        "run_id": out_dir.name,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)),
        "finished_at": finished,
        "src": str(src),
        "start": START,
        "end": END,
        "workers": workers,
        "n_factors": len(df),
        "n_critical": int((df["level"] == "critical").sum()),
        "n_high": int((df["level"] == "high").sum()),
        "n_medium": int((df["level"] == "medium").sum()),
        "n_low": int((df["level"] == "low").sum()),
        "git_sha": sha,
        "elapsed_seconds": int(time.time() - t0),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    render_report(df, out_dir / "report.md", manifest)
    logger.info(
        f"DONE: {manifest['n_critical']} critical / {manifest['n_high']} high / "
        f"{manifest['n_medium']} medium / {manifest['n_low']} low, total {manifest['n_factors']}"
    )
    logger.info(f"CSV:  {out_dir / 'factor_inventory.csv'}")
    logger.info(f"HTML: {out_dir / 'factor_inventory.html'}")
    logger.info(f"MD:   {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

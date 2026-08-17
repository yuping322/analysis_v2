from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import done, header, print_table, summary

logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")

START, END = "2024-01-01", "2026-06-01"

# ── baseline 8因子 ────────────────────────────────────────────────
BASELINE_FACTORS = [
    "ma_5",
    "ma_10",
    "ma_20",
    "rsi_6",
    "rsi_14",
    "atr_14",
    "force_index",
    "amt_1m_3m",
]


def compute_str(close: pd.DataFrame, window: int, delta: float) -> pd.DataFrame:
    ret = close.pct_change()
    ret = ret.iloc[1:]
    abs_r = ret.abs() ** delta
    numerator = (abs_r * np.sign(ret)).rolling(window, min_periods=window).sum()
    denominator = abs_r.rolling(window, min_periods=window).sum()
    str_val = numerator / denominator.replace(0, np.nan)
    return str_val.replace([np.inf, -np.inf], np.nan)


def cross_section_rank(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.rank(axis=1, pct=True)


def eval_version(
    eval: FactorEval, factor: pd.DataFrame, returns: pd.DataFrame, label: str
) -> dict:
    common = factor.index.intersection(returns.index)
    if len(common) < 10:
        return {
            "version": label,
            "mean_ic": np.nan,
            "ir": np.nan,
            "ls_ann": np.nan,
            "pos_pct": np.nan,
            "n_dates": 0,
        }
    f = factor.loc[common]
    r = returns.loc[common]
    ic = eval.ic(f, r)
    s = eval.ic_summary(ic)
    ls = eval.long_short(f, r)
    ls_mean = ls.dropna().mean()
    ls_ann = ls_mean * 252
    return {
        "version": label,
        "mean_ic": s["mean_ic"],
        "ir": s["ir"],
        "ls_ann": round(ls_ann, 6),
        "pos_pct": s["pos_pct"],
        "n_dates": s["n_days"],
    }


def compute_baseline(
    cache: FactorCache, eval_obj: FactorEval, returns: pd.DataFrame
) -> dict:
    panels = cache.get_many(BASELINE_FACTORS, START, END, return_format="dict")
    panels = {k: v for k, v in panels.items() if not v.empty}
    if len(panels) < 3:
        return {
            "version": "baseline_8factors",
            "mean_ic": np.nan,
            "ir": np.nan,
            "ls_ann": np.nan,
            "pos_pct": np.nan,
            "n_dates": 0,
        }
    common_symbols = list(set.intersection(*(set(v.columns) for v in panels.values())))
    common_dates = sorted(set.intersection(*(set(v.index) for v in panels.values())))
    common_dates = sorted(set(common_dates) & set(returns.index))
    if len(common_dates) < 10 or len(common_symbols) < 50:
        return {
            "version": "baseline_8factors",
            "mean_ic": np.nan,
            "ir": np.nan,
            "ls_ann": np.nan,
            "pos_pct": np.nan,
            "n_dates": 0,
        }
    names = list(panels.keys())
    ranks = []
    for n in names:
        p = panels[n].loc[common_dates, common_symbols]
        ranks.append(p.rank(axis=1, pct=True))
    composite = pd.concat(ranks, axis=0).groupby(level=0).mean()
    r = returns.loc[common_dates, common_symbols]
    ic = eval_obj.ic(composite, r)
    s = eval_obj.ic_summary(ic)
    ls = eval_obj.long_short(composite, r)
    ls_mean = ls.dropna().mean()
    ls_ann = ls_mean * 252
    return {
        "version": "baseline_8factors",
        "mean_ic": s["mean_ic"],
        "ir": s["ir"],
        "ls_ann": round(ls_ann, 6),
        "pos_pct": s["pos_pct"],
        "n_dates": s["n_days"],
    }


def main():
    header("P1 — STR 单因子深耕")
    print(f"  数据区间: {START} ~ {END}")
    print()
    print(f"  baseline: 等权 {len(BASELINE_FACTORS)} 个 qlib_alpha158 因子")
    print()

    cache = FactorCache()
    eval_obj = FactorEval()

    header("加载行情数据")
    ohlcv = cache.load_market_panel(START, END, columns=["close"])
    close = ohlcv.get("close", pd.DataFrame())
    print(f"    close: {len(close)} dates × {len(close.columns)} symbols")
    print()

    header("计算日收益率")
    returns = cache.daily_returns(START, END)
    print(f"    returns: {len(returns)} dates × {len(returns.columns)} symbols")
    print()

    header("计算 STR 各版本")
    configs = [
        ("STR_w5_d1.0", 5, 1.0),
        ("STR_w10_d1.0", 10, 1.0),
        ("STR_w5_d0.5", 5, 0.5),
        ("STR_w10_d0.5", 10, 0.5),
    ]
    str_panels: dict[str, pd.DataFrame] = {}
    for label, w, d in configs:
        p = compute_str(close, w, d)
        str_panels[label] = p
        print(f"    {label}:  {p.notna().sum().sum()} 非空值")

    rd = {"rank_" + k: cross_section_rank(v) for k, v in str_panels.items()}
    str_panels.update(rd)

    bias_panels = {}
    for k, v in str_panels.items():
        ma20 = v.rolling(20, min_periods=5).mean()
        bias_panels["bias_" + k] = v - ma20
    str_panels.update(bias_panels)
    print(f"    共计 {len(str_panels)} 个版本（含 rank_ / bias_）")
    print()

    header("评估各版本 vs baseline")
    results = [eval_version(eval_obj, v, returns, k) for k, v in str_panels.items()]
    bl = compute_baseline(cache, eval_obj, returns)
    results.append(bl)

    df = pd.DataFrame(results)
    numeric_cols = ["mean_ic", "ir", "ls_ann", "pos_pct"]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values("ir", ascending=False, na_position="last")

    print_table(df.round(4), "STR 各版本 vs baseline（按 IR 降序）")
    print()

    best_ic = df.dropna(subset=["mean_ic"]).iloc[0]
    best_ir = df.dropna(subset=["ir"]).iloc[0]
    best_ls = df.dropna(subset=["ls_ann"]).iloc[0]

    summary(
        {
            "最稳 IC": f"{best_ic['version']}  (mean_ic={best_ic['mean_ic']:.4f})",
            "最高 IR": f"{best_ir['version']}  (ir={best_ir['ir']:.2f})",
            "最高 L/S 年化": f"{best_ls['version']}  (ls_ann={best_ls['ls_ann']:.4f})",
        },
        "最佳版本",
    )

    top3 = df.head(3)["version"].tolist()
    print()
    print(f"  Top-3: {', '.join(top3)}")
    print()
    done()


if __name__ == "__main__":
    main()

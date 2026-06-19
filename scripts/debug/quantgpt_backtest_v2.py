"""QuantGPT 回测 V2 — 低波+动量+资金流组合 + 多 benchmark"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

QUANTGPT_OUTPUT = Path("/Users/fengzhi/Downloads/git2/QuantGPT/output")
OUTPUT_DIR = PROJECT_ROOT / "output" / "research" / "quantgpt_backtest_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
COMMISSION = 0.0003
INITIAL_CAPITAL = 1_000_000

POOLS = {
    "csi500": {"dir": QUANTGPT_OUTPUT / "v2_factors_weekly_csi500", "n_top": 50},
    "all_a": {"dir": QUANTGPT_OUTPUT / "v2_factors_weekly_all_a", "n_top": 100},
}

def load_pool(pool_name: str) -> pd.DataFrame:
    d = POOLS[pool_name]["dir"]
    chunks = []
    for f in sorted(d.iterdir()):
        if not f.name.endswith(".csv") or "manifest" in f.name:
            continue
        df = pd.read_csv(f)
        if "stock_id" not in df.columns and "Unnamed: 0" in df.columns:
            df = df.rename(columns={"Unnamed: 0": "stock_id"})
        df["stock_id"] = df["stock_id"].astype(str)
        df["date"] = pd.to_datetime(df["date"])
        chunks.append(df)
    full = pd.concat(chunks, ignore_index=True)
    full = full.drop_duplicates(subset=["stock_id", "date"], keep="last")
    full = full.sort_values(["date", "stock_id"]).reset_index(drop=True)
    return full

def select_factors(df: pd.DataFrame, factor_cols: list[str], ic_threshold: float = 0.01) -> list[str]:
    good = [fc for fc in factor_cols if df[fc].isna().mean() < 0.50]
    ic_data = []
    for fc in good:
        ic_list = []
        for date, g in df.groupby("date", sort=True):
            c = g[[fc, "pchg"]].dropna()
            if len(c) < 10: continue
            r, _ = stats.spearmanr(c[fc], c["pchg"])
            if not np.isnan(r): ic_list.append(r)
        ic_mean = float(np.mean(ic_list)) if ic_list else 0.0
        ic_data.append({"factor": fc, "ic_mean": ic_mean})
    ic_df = pd.DataFrame(ic_data)
    return ic_df[ic_df["ic_mean"] >= ic_threshold]["factor"].tolist(), ic_df

def run_single_backtest(df: pd.DataFrame, selected_cols: list[str], n_top: int, label: str):
    """单回测"""
    # Alpha score
    rank_list = [df.groupby("date", sort=True)[fc].rank(pct=True).fillna(0.5) for fc in selected_cols]
    df["alpha"] = sum(rank_list) / len(rank_list)

    # Pivot
    alpha_wide = df.pivot_table(index="date", columns="stock_id", values="alpha", aggfunc="first")
    close_wide = df.pivot_table(index="date", columns="stock_id", values="close", aggfunc="first").ffill()
    common = close_wide.columns.intersection(alpha_wide.columns)
    close_wide, alpha_wide = close_wide[common], alpha_wide[common]
    common_idx = close_wide.index.intersection(alpha_wide.index)
    close_wide, alpha_wide = close_wide.loc[common_idx], alpha_wide.loc[common_idx]

    # Benchmark: 全市场等权
    benchmark_ret = close_wide.pct_change().mean(axis=1).fillna(0)

    pv = [INITIAL_CAPITAL]
    for i in range(1, len(common_idx)):
        prev, curr = common_idx[i-1], common_idx[i]
        top = alpha_wide.loc[prev].dropna().sort_values(ascending=False).head(n_top).index.tolist()
        if not top:
            pv.append(pv[-1])
            continue
        p_prev = close_wide.loc[prev, top].values.astype(float)
        p_curr = close_wide.loc[curr, top].values.astype(float)
        valid = ~(np.isnan(p_prev) | np.isnan(p_curr))
        if valid.sum() == 0:
            pv.append(pv[-1])
            continue
        r = np.mean(p_curr[valid] / p_prev[valid] - 1) - COMMISSION * 2
        pv.append(pv[-1] * (1 + r))

    returns = pd.Series([pv[i]/pv[i-1]-1 for i in range(1, len(pv))], index=common_idx[1:])
    bm = benchmark_ret.loc[returns.index]
    excess = returns - bm

    total_ret = pv[-1] / pv[0] - 1
    n_years = len(returns) / 52
    ann_ret = (1 + total_ret) ** (1 / n_years) - 1 if n_years > 0 else 0
    vol = returns.std() * np.sqrt(52)
    sharpe = ann_ret / vol if vol > 0 else 0
    dd = min(pv / np.maximum.accumulate(pv) - 1)
    calmar = ann_ret / abs(dd) if dd != 0 else 0
    win = (returns > 0).mean()
    slope, intercept, _, _, _ = stats.linregress(bm.dropna(), returns.loc[bm.dropna().index])
    te = excess.std() * np.sqrt(52)
    ir = excess.mean() * 52 / te if te > 0 else 0

    # Yearly
    yr_df = pd.DataFrame({"strategy": returns, "benchmark": bm, "excess": excess})
    yr_df["year"] = yr_df.index.year
    yearly = yr_df.groupby("year").apply(lambda x: pd.Series({
        "strategy": (1 + x["strategy"]).prod() - 1,
        "benchmark": (1 + x["benchmark"]).prod() - 1,
        "excess": (1 + x["excess"]).prod() - 1,
    }))

    return {
        "label": label,
        "total_return_pct": round(total_ret * 100, 2),
        "annual_return_pct": round(ann_ret * 100, 2),
        "volatility_pct": round(vol * 100, 2),
        "sharpe": round(sharpe, 4),
        "max_dd_pct": round(abs(dd) * 100, 2),
        "calmar": round(calmar, 4),
        "win_rate_pct": round(win * 100, 2),
        "alpha_annual_pct": round(intercept * 52 * 100, 2),
        "beta": round(slope, 4),
        "info_ratio": round(ir, 4),
        "tracking_error_pct": round(te * 100, 2),
        "n_weeks": len(returns),
        "n_factors": len(selected_cols),
        "yearly": yearly.to_dict(),
        "equity": pd.Series(pv, index=common_idx),
        "returns": returns,
        "benchmark": bm,
    }

# =====================================================================
# 方案 1: CSI500 — 17 个最强因子 (IC≥0.015)
# =====================================================================
logger.info("")
logger.info("=" * 70)
logger.info("方案 1: CSI500 Top50 — 17 因子等权")
logger.info("=" * 70)
df = load_pool("csi500")
meta = {"stock_id", "date", "pchg", "open", "high", "low", "close", "volume", "amount"}
factor_cols = sorted(set(df.columns) - meta)
selected, ic_df_1 = select_factors(df, factor_cols, 0.015)
logger.info("  因子: %d → %d (IC≥0.015)", len(factor_cols), len(selected))
r1 = run_single_backtest(df, selected, 50, "CSI500_17factors")

# =====================================================================
# 方案 2: CSI500 — 仅低波+防御 (降低因子间相关性)
# =====================================================================
logger.info("")
logger.info("=" * 70)
logger.info("方案 2: CSI500 Top50 — 低波+资金流 精选 5 因子")
logger.info("=" * 70)
select5 = [c for c in selected if any(k in c for k in ["低波", "价格结构", "资金流", "均价信号"])]
select5 = select5[:5]
logger.info("  精选因子: %s", select5)
r2 = run_single_backtest(df, select5, 50, "CSI500_5factors")

# =====================================================================
# 方案 3: CSI500 — 全量正 IC 因子
# =====================================================================
logger.info("")
logger.info("=" * 70)
logger.info("方案 3: CSI500 Top50 — 全部 21 个正 IC 因子")
logger.info("=" * 70)
selected_all, _ = select_factors(df, factor_cols, 0.0)
r3 = run_single_backtest(df, selected_all, 50, "CSI500_all_pos_ic")

# =====================================================================
# 方案 4: ALL_A — Top100
# =====================================================================
logger.info("")
logger.info("=" * 70)
logger.info("方案 4: ALL_A Top100 — 全部正 IC 因子")
logger.info("=" * 70)
df_all = load_pool("all_a")
meta_all = {"stock_id", "date", "pchg", "open", "high", "low", "close", "volume", "amount"}
factor_cols_all = sorted(set(df_all.columns) - meta_all)
selected_all_a, _ = select_factors(df_all, factor_cols_all, 0.0)
r4 = run_single_backtest(df_all, selected_all_a, 100, "ALL_A_all_pos_ic")

# =====================================================================
# 汇总
# =====================================================================
results = [r1, r2, r3, r4]
summary_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("yearly", "equity", "returns", "benchmark")} for r in results])
cols_show = ["label", "annual_return_pct", "sharpe", "max_dd_pct", "calmar", "win_rate_pct",
             "alpha_annual_pct", "beta", "info_ratio", "volatility_pct", "n_factors", "n_weeks"]

logger.info("")
logger.info("=" * 100)
logger.info("全方案对比")
logger.info("=" * 100)
print(summary_df[cols_show].to_string(index=False))

# 保存
summary_df.to_csv(OUTPUT_DIR / "comparison.csv", index=False)
for r in results:
    lbl = r["label"]
    r["equity"].to_csv(OUTPUT_DIR / f"equity_{lbl}.csv")
    r["returns"].to_csv(OUTPUT_DIR / f"returns_{lbl}.csv")
    r["benchmark"].to_csv(OUTPUT_DIR / f"benchmark_{lbl}.csv")
    with open(OUTPUT_DIR / f"yearly_{lbl}.json", "w") as f:
        json.dump(r["yearly"], f, indent=2)

with open(OUTPUT_DIR / "all_results.json", "w") as f:
    clean = [{k: v for k, v in r.items() if k not in ("yearly", "equity", "returns", "benchmark")} for r in results]
    json.dump(clean, f, ensure_ascii=False, indent=2)

# 逐年详情
for r in results:
    logger.info("")
    logger.info("--- %s 逐年收益 ---", r["label"])
    yearly = r.get("yearly", {})
    for yr, vals in sorted(yearly.items()):
        logger.info("  %d: 策略=%.2f%%, 基准=%.2f%%, 超额=%.2f%%",
                    yr, vals["strategy"] * 100, vals["benchmark"] * 100, vals["excess"] * 100)

logger.info("")
logger.info("全部结果保存至: %s", OUTPUT_DIR)

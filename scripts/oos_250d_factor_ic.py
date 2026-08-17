"""250 天 OOS 验证 v2 / v3 因子 IC 稳定性
- Frozen consensus (13 因子)
- Walk-forward across 2025-08 ~ 2026-06 (177 个交易日)
- 输出: v2 / v3 score IC, 1-day & 5-day forward, top-10 portfolio
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(PROJECT_ROOT))

FACTORS_DIR = PROJECT_ROOT / "data_cache/ml_data/factors_all"
CONSENSUS_PATH = (
    PROJECT_ROOT
    / "data_cache/temp/evaluation/phase1_2026/integration_v3/core_factors_v3.csv"
)
OUT_DIR = PROJECT_ROOT / "data_cache/temp/evaluation/phase1_2026/integration_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_price_dict() -> tuple[list[str], dict[str, pd.Series]]:
    files: list[Path] = []
    for y in ["2024", "2025", "2026"]:
        files.extend(sorted((FACTORS_DIR / y).glob("factors_*.csv")))
    date_list = [f.name[8:16] for f in files]
    price_dict: dict[str, pd.Series] = {}
    for f in files:
        d = f.name[8:16]
        df_p = pd.read_csv(f, usecols=["instrument", "price_no_fq"])
        s = df_p.set_index("instrument")["price_no_fq"]
        if s.notna().sum() < 1000:
            df_c = pd.read_csv(f, usecols=["instrument", "close"])
            s = df_c.set_index("instrument")["close"]
        price_dict[d] = s
    return date_list, price_dict


def daily_signal(
    d: str,
    fl: list[str],
    signs: pd.Series,
    date_list: list[str],
    price_dict: dict[str, pd.Series],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    fp = None
    for y in ["2024", "2025", "2026"]:
        cand = FACTORS_DIR / y / f"factors_{d}.csv"
        if cand.exists():
            fp = cand
            break
    if fp is None:
        return None
    df = pd.read_csv(fp)
    filt = (
        (df["is_st"] == 0)
        & (df["is_suspended"] == 1)
        & (df["risk_flag"] == 1)
        & (df["market_cap"] > 0)
        & (df["price_no_fq"] > 0)
    )
    df = df[filt]
    if len(df) < 100:
        return None
    mc_q30, mc_q70 = df["market_cap"].quantile([0.3, 0.7])
    df = df[(df["market_cap"] >= mc_q30) & (df["market_cap"] <= mc_q70)]
    if len(df) < 50:
        return None
    i = date_list.index(d)
    if i + 1 >= len(date_list):
        return None
    p0 = price_dict[d]
    p1 = price_dict[date_list[i + 1]]
    if p1 is None:
        return None
    fwd = (p1 / p0 - 1).reindex(df["instrument"]).replace([np.inf, -np.inf], np.nan)
    df = df[fwd.notna().values].copy()
    df["fwd_ret"] = fwd.loc[df["instrument"]].values
    fl2 = [f for f in fl if f in df.columns]
    if len(fl2) < 3:
        return None
    ranks = df[fl2].rank(pct=True, na_option="bottom")
    v2_score = ranks.mean(axis=1)
    signs_arr = np.sign(signs.reindex(fl2).fillna(1.0)).values
    v3_score = ranks.mul(signs_arr, axis=1).mean(axis=1)
    return (
        v2_score.values,
        v3_score.values,
        df["fwd_ret"].values,
        df["instrument"].values,
    )


def daily_signal_5d(
    d: str,
    fl: list[str],
    signs: pd.Series,
    date_list: list[str],
    price_dict: dict[str, pd.Series],
) -> tuple[np.ndarray, np.ndarray] | None:
    fp = None
    for y in ["2024", "2025", "2026"]:
        cand = FACTORS_DIR / y / f"factors_{d}.csv"
        if cand.exists():
            fp = cand
            break
    if fp is None:
        return None
    df = pd.read_csv(fp)
    filt = (
        (df["is_st"] == 0)
        & (df["is_suspended"] == 1)
        & (df["risk_flag"] == 1)
        & (df["market_cap"] > 0)
        & (df["price_no_fq"] > 0)
    )
    df = df[filt]
    if len(df) < 50:
        return None
    i = date_list.index(d)
    if i + 5 >= len(date_list):
        return None
    p0 = price_dict[d]
    p5 = price_dict[date_list[i + 5]]
    if p5 is None:
        return None
    fwd5 = (p5 / p0 - 1).reindex(df["instrument"]).replace([np.inf, -np.inf], np.nan)
    df = df[fwd5.notna().values].copy()
    df["fwd5"] = fwd5.loc[df["instrument"]].values
    fl2 = [f for f in fl if f in df.columns]
    if len(fl2) < 3:
        return None
    ranks = df[fl2].rank(pct=True, na_option="bottom")
    signs_arr = np.sign(signs.reindex(fl2).fillna(1.0)).values
    v3_score = ranks.mul(signs_arr, axis=1).mean(axis=1)
    return v3_score.values, df["fwd5"].values


def main() -> None:
    consensus = pd.read_csv(CONSENSUS_PATH)
    factor_list = consensus["factor"].tolist()
    ic_signs = consensus.set_index("factor")["combined_ic"]

    print("Loading price dict ...")
    date_list, price_dict = load_price_dict()
    print(f"  {len(date_list)} dates")

    print("\n=== 1. v2 / v3 score IC 序列 (1-day forward) ===")
    records: list[dict] = []
    for d in date_list:
        r = daily_signal(d, factor_list, ic_signs, date_list, price_dict)
        if r is None:
            continue
        v2s, v3s, fwd, _inst = r
        if len(fwd) < 50:
            continue
        rho2, _ = spearmanr(v2s, fwd)
        rho3, _ = spearmanr(v3s, fwd)
        v2_top = fwd[np.argsort(v2s)[-10:]].mean()
        v3_top = fwd[np.argsort(v3s)[-10:]].mean()
        med = np.median(fwd)
        np.random.seed(42)
        bench = (
            np.random.choice(len(fwd), 100, replace=False)
            if len(fwd) >= 100
            else np.arange(len(fwd))
        )
        bench_ret = fwd[bench].mean()
        records.append(
            {
                "date": d,
                "year": d[:4],
                "month": d[:6],
                "n": len(fwd),
                "v2_ic": rho2,
                "v3_ic": rho3,
                "v2_top": v2_top,
                "v3_top": v3_top,
                "median": med,
                "bench": bench_ret,
            }
        )

    df = pd.DataFrame(records)
    print(f"  N = {len(df)} 天 ({df['date'].min()} ~ {df['date'].max()})")

    v2_ic = df["v2_ic"]
    v3_ic = df["v3_ic"]
    print(
        f"\n  v2 score IC: mean={v2_ic.mean():+.4f}  "
        f"IR={v2_ic.mean() / v2_ic.std() * np.sqrt(252):+.2f}  "
        f"hit_neg={(v2_ic < 0).mean() * 100:.0f}%"
    )
    print(
        f"  v3 score IC: mean={v3_ic.mean():+.4f}  "
        f"IR={v3_ic.mean() / v3_ic.std() * np.sqrt(252):+.2f}  "
        f"hit_pos={(v3_ic > 0).mean() * 100:.0f}%"
    )

    v2_ex = df["v2_top"] - df["bench"]
    v3_ex = df["v3_top"] - df["bench"]
    print(
        f"\n  v2 top10 - bench: cum={(1 + v2_ex).prod() - 1:+.4f}  "
        f"IR={v2_ex.mean() / v2_ex.std() * np.sqrt(252):+.2f}  "
        f"hit={(v2_ex > 0).mean() * 100:.0f}%"
    )
    print(
        f"  v3 top10 - bench: cum={(1 + v3_ex).prod() - 1:+.4f}  "
        f"IR={v3_ex.mean() / v3_ex.std() * np.sqrt(252):+.2f}  "
        f"hit={(v3_ex > 0).mean() * 100:.0f}%"
    )

    print("\n=== 2. 按年分桶 ===")
    for y in sorted(df["year"].unique()):
        sub = df[df["year"] == y]
        v2ir = sub["v2_ic"].mean() / sub["v2_ic"].std() * np.sqrt(252)
        v3ir = sub["v3_ic"].mean() / sub["v3_ic"].std() * np.sqrt(252)
        v2cum = (1 + sub["v2_top"] - sub["bench"]).prod() - 1
        v3cum = (1 + sub["v3_top"] - sub["bench"]).prod() - 1
        print(
            f"  {y} (n={len(sub):3d}): v2_IC={sub['v2_ic'].mean():+.4f} v3_IC={sub['v3_ic'].mean():+.4f}  "
            f"v2_IR={v2ir:+5.2f} v3_IR={v3ir:+5.2f}  "
            f"v2_cum={v2cum * 100:+7.2f}% v3_cum={v3cum * 100:+7.2f}%"
        )

    print("\n=== 3. 5-day forward IC ===")
    five_day_ics_v3: list[float] = []
    five_day_ics_v2: list[float] = []
    for d in date_list:
        r = daily_signal_5d(d, factor_list, ic_signs, date_list, price_dict)
        if r is None:
            continue
        v3s, fwd5 = r
        rho, _ = spearmanr(v3s, fwd5)
        if not np.isnan(rho):
            five_day_ics_v3.append(rho)
    print(
        f"  v3 score vs 5-day fwd IC: mean={np.mean(five_day_ics_v3):+.4f}  "
        f"IR(ann, /sqrt(5))={np.mean(five_day_ics_v3) / np.std(five_day_ics_v3) * np.sqrt(252 / 5):+.2f}  "
        f"hit={(np.array(five_day_ics_v3) > 0).mean() * 100:.0f}%  n={len(five_day_ics_v3)}"
    )

    print("\n=== 4. 月份稳定性 ===")
    n_v2_ic_neg = sum(
        1 for m in df["month"].unique() if df[df["month"] == m]["v2_ic"].mean() < 0
    )
    n_v3_ic_pos = sum(
        1 for m in df["month"].unique() if df[df["month"] == m]["v3_ic"].mean() > 0
    )
    n_v3_5d_pos = sum(
        1 for m in df["month"].unique() if df[df["month"] == m]["v2_ic"].mean() < 0
    )
    n_months = df["month"].nunique()
    print(f"  月份数: {n_months}")
    print(f"  v2 IC < 0 月数: {n_v2_ic_neg}/{n_months}")
    print(f"  v3 IC > 0 月数: {n_v3_ic_pos}/{n_months}")

    out_path = OUT_DIR / "oos_250d.csv"
    df.to_csv(out_path, index=False)
    print(f"\n  saved: {out_path}")


if __name__ == "__main__":
    main()

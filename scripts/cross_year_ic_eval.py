"""跨年因子 IC 评估：统一各年份 parquet 列名差异，跑全量."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scipy.stats import spearmanr

from analysis_v2.core.config import FACTOR_CACHE_DIR
from analysis_v2.evaluation.statistics.scoring.family_map import FAMILY_MAP

FAMILY_ORDER = [
    "basics",
    "emotion",
    "growth",
    "momentum",
    "pershare",
    "quality",
    "risk",
    "style",
    "technical",
]
ALL_FACTORS = [f for fam in FAMILY_ORDER for f in FAMILY_MAP.get(fam, [])]
factor_dir = FACTOR_CACHE_DIR

# ── 1. 扫描所有年份的列名索引 ────────────────────────────────
print("Scanning all years...")
year_date_cols: dict[int, dict[str, str]] = {}  # year -> {normalized_col -> actual_col}

for yr_dir in sorted(
    [d for d in factor_dir.iterdir() if d.is_dir() and d.name.isdigit()]
):
    yr = int(yr_dir.name)
    date_dirs = sorted(
        [d for d in yr_dir.iterdir() if d.is_dir() and d.name[0:2].isdigit()]
    )
    if not date_dirs:
        continue

    col_to_file: dict[str, str] = {}
    for d in date_dirs:
        for f in d.glob("*.parquet"):
            if f.stat().st_size < 1000:
                continue
            try:
                s = pq.read_schema(f)
                for c in s:
                    if c.name not in ("symbol", "date"):
                        col_to_file.setdefault(c.name, f.name)
            except Exception:
                continue

    year_date_cols[yr] = {}
    for col in col_to_file:
        key = col.lower().replace("_", "")
        year_date_cols[yr][key] = col

# ── 2. 解析每个因子在各年份的可用性 ──────────────────────────
factor_analysis: list[dict] = []
for f in ALL_FACTORS:
    fkey = f.lower().replace("_", "")
    avail_years = []
    for yr in sorted(year_date_cols):
        if fkey in year_date_cols[yr]:
            avail_years.append(yr)

    # 取实际的列名（2026 优先）
    actual_col = None
    for yr in [2026, 2025, 2024, 2023, 2022, 2021, 2020]:
        if yr in year_date_cols and fkey in year_date_cols[yr]:
            actual_col = year_date_cols[yr][fkey]
            break

    factor_analysis.append(
        {
            "factor": f,
            "actual_col": actual_col,
            "avail_years": avail_years,
            "n_years": len(avail_years),
        }
    )

df_fa = pd.DataFrame(factor_analysis)
print("\n因子可用性统计:")
for n in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]:
    cnt = (df_fa["n_years"] == n).sum()
    if cnt > 0:
        print(f"  {n:2d} 年: {cnt:3d} 因子")

# ── 3. 读取有数据的因子并做 IC ──────────────────────────────
print("\nLoading data & computing IC...")


def read_factor_data(actual_col: str, year_range: tuple[int, int]) -> pd.DataFrame:
    """读取某个因子全部年份数据，返回(date × symbol)面板."""
    chunks: list[pd.DataFrame] = []
    for yr in range(year_range[0], year_range[1] + 1):
        yr_dir = factor_dir / str(yr)
        if not yr_dir.is_dir():
            continue
        for d in sorted(yr_dir.iterdir()):
            if not d.is_dir() or not d.name[0:2].isdigit():
                continue
            for f in d.glob("*.parquet"):
                try:
                    s = pq.read_schema(f)
                    avail_cols = {c.name for c in s}
                    if actual_col in avail_cols:
                        df = pd.read_parquet(f, columns=["symbol", "date", actual_col])
                        chunks.append(df)
                        break
                except Exception:
                    continue
    if not chunks:
        return pd.DataFrame()
    raw = pd.concat(chunks, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["date"])
    panel = raw.pivot_table(
        index="date", columns="symbol", values=actual_col, aggfunc="first"
    )
    return panel.apply(pd.to_numeric, errors="coerce").sort_index()


def read_returns(year_range: tuple[int, int]) -> pd.DataFrame:
    """读取日收益率面板."""
    chunks: list[pd.DataFrame] = []
    base = factor_dir.parent / "market_data" / "daily" / "stock_daily"
    if not base.exists():
        return pd.DataFrame()
    for yr in range(year_range[0], year_range[1] + 1):
        yr_str = str(yr)
        for pdir in sorted(base.glob(f"date={yr_str}-*/")):
            for fp in pdir.glob("*.parquet"):
                try:
                    df = pd.read_parquet(fp, columns=["symbol", "change_pct"])
                    df["date"] = pd.to_datetime(pdir.name.replace("date=", ""))
                    chunks.append(df)
                except Exception:
                    continue
    if not chunks:
        return pd.DataFrame()
    raw = pd.concat(chunks, ignore_index=True)
    raw["symbol"] = raw["symbol"].str.lower()
    panel = raw.pivot_table(
        index="date", columns="symbol", values="change_pct", aggfunc="first"
    )
    panel = panel.apply(pd.to_numeric, errors="coerce")
    panel = panel.sort_index()
    return panel / 100.0  # pct → decimal


# Compute returns panel once
returns = read_returns((2016, 2026))
print(f"Returns panel: {len(returns)} dates, {len(returns.columns)} symbols")

# Compute IC per factor
results: list[dict] = []
for r in factor_analysis:
    f = r["factor"]
    ac = r["actual_col"]
    n_yrs = r["n_years"]

    if ac is None or n_yrs < 2:
        continue

    panel = read_factor_data(ac, (2016, 2026))
    if panel.empty:
        continue

    # Align dates with returns
    common_dates = sorted(set(panel.index) & set(returns.index))
    if len(common_dates) < 20:
        continue

    panel_a = panel.loc[common_dates]
    ret_a = returns.loc[common_dates]

    # Daily cross-sectional rank IC
    ics = []
    for dt in common_dates:
        f_vals = panel_a.loc[dt].dropna()
        r_vals = ret_a.loc[dt]
        common_syms = f_vals.index.intersection(r_vals.index)
        if len(common_syms) < 30:
            continue
        ic, _ = spearmanr(f_vals[common_syms], r_vals[common_syms])
        ics.append(ic)

    if len(ics) < 20:
        continue

    ics = np.array(ics)
    mean_ic = float(np.mean(ics))
    std_ic = float(np.std(ics))
    ir = mean_ic / std_ic if std_ic > 0 else 0.0
    pos_ratio = float((ics > 0).mean())

    results.append(
        {
            "factor": f,
            "actual_col": ac,
            "n_dates": len(ics),
            "n_years": n_yrs,
            "mean_ic": round(mean_ic, 4),
            "std_ic": round(std_ic, 4),
            "ic_ir": round(ir, 4),
            "ic_pos_ratio": round(pos_ratio, 4),
        }
    )

df_res = pd.DataFrame(results)
if len(df_res) > 0:
    df_res = df_res.sort_values("mean_ic", ascending=False)
    print(f"\n=== IC 评估结果 ({len(df_res)} 因子) ===")
    print(df_res.to_string(index=False))

    # Family summary
    print("\n=== 家族摘要 ===")
    for fam in FAMILY_ORDER:
        fam_factors = FAMILY_MAP.get(fam, [])
        found = df_res[df_res["factor"].isin(fam_factors)]
        if len(found) > 0:
            print(
                f"  {fam:12s}: {len(found):3d}/{len(fam_factors):3d}  mean_ic={found['mean_ic'].mean():+.4f}  ir={found['ic_ir'].mean():+.4f}"
            )

    out_dir = FACTOR_CACHE_DIR / "temp" / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cross_year_ic_results.csv"
    df_res.to_csv(out_path, index=False)
    print(f"\n结果保存: {out_path}")
else:
    print("No results!")

"""四月+五月A股因子分析：股票池分组 × 因子家族 IC IR 评估 + 月度对比"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── ensure analysis_v2 is importable ──────────────────────────────
PROJ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ))
os.environ["ANALYSIS_LOG_LEVEL"] = "WARNING"

# ── analysis_v2 imports ───────────────────────────────────────────
from analysis_v2.core.symbols import get_stock_pool
from analysis_v2.evaluation.family_map import classify_column
from analysis_v2.core.ic_core import ic_mean, ic_ir, ic_positive_ratio

# ── config ────────────────────────────────────────────────────────
ALL_DATES = [
    # April 2026 (21 trading days)
    "2026-04-01", "2026-04-02", "2026-04-03",
    "2026-04-07", "2026-04-08", "2026-04-09", "2026-04-10",
    "2026-04-13", "2026-04-14", "2026-04-15", "2026-04-16", "2026-04-17",
    "2026-04-20", "2026-04-21", "2026-04-22", "2026-04-23", "2026-04-24",
    "2026-04-27", "2026-04-28", "2026-04-29", "2026-04-30",
    # May 2026 (12 trading days)
    "2026-05-06", "2026-05-07", "2026-05-08",
    "2026-05-11", "2026-05-12", "2026-05-13", "2026-05-14", "2026-05-15",
    "2026-05-18", "2026-05-19", "2026-05-20", "2026-05-21",
]

APRIL_DATES = [d for d in ALL_DATES if d.startswith("2026-04")]
MAY_DATES = [d for d in ALL_DATES if d.startswith("2026-05")]

DATA_DIR = PROJ / "data_cache" / "ml_data" / "factors_all" / "2026"
POOLS = ["HS300", "SZ50", "ZZ500", "ZZ1000", "SMALL"]

NON_FACTOR_COLS = {
    "instrument", "trade_date", "close", "volume",
    "is_suspended", "is_st", "risk_flag", "future_return_1d",
    "open", "high", "low", "amount", "is_limit",
}

FAMILIES = [
    "basics", "emotion", "growth", "momentum",
    "pershare", "quality", "risk", "style", "technical",
]


def normalize_symbol(s: str) -> str:
    return s.replace(".XSHG", ".SH").replace(".XSHE", ".SZ")


def load_data(dates: list[str]) -> dict[str, pd.DataFrame]:
    data: dict[str, pd.DataFrame] = {}
    for ds in dates:
        fname = f"factors_{ds.replace('-', '')}.csv"
        fpath = DATA_DIR / fname
        if not fpath.exists():
            print(f"  [WARN] missing: {fpath}")
            continue
        df = pd.read_csv(fpath, low_memory=False)
        df["instrument"] = df["instrument"].apply(normalize_symbol)
        data[ds] = df
    return data


def classify_factors(df: pd.DataFrame) -> dict[str, str]:
    cols = [c for c in df.columns if c not in NON_FACTOR_COLS]
    return {c: classify_column(c) for c in cols}


def build_pool_constituents(
    pool: str, data: dict[str, pd.DataFrame]
) -> dict[str, set[str]]:
    members: dict[str, set[str]] = {}
    for ds in data:
        try:
            syms = get_stock_pool(pool, ds)
        except Exception:
            syms = get_stock_pool(pool)
        members[ds] = set(syms)
    return members


def compute_pool_ics(
    pool: str,
    data: dict[str, pd.DataFrame],
    members: dict[str, set[str]],
    factor_to_family: dict[str, str],
    date_subset: list[str] | None = None,
) -> pd.DataFrame:
    factor_cols = [c for c in data[next(iter(data))].columns
                   if c not in NON_FACTOR_COLS]
    all_ics: dict[str, list[float]] = {f: [] for f in factor_cols}
    date_labels: list[str] = []

    for ds in sorted(data):
        if date_subset and ds not in date_subset:
            continue
        df = data[ds]
        pool_syms = members.get(ds, set())
        if not pool_syms:
            continue
        sub = df[df["instrument"].isin(pool_syms)]
        if len(sub) < 20:
            continue

        returns = sub["future_return_1d"].values.astype(float)
        rank_ret = pd.Series(returns).rank().values

        for col in factor_cols:
            vals = sub[col].values.astype(float)
            mask = ~np.isnan(vals) & ~np.isnan(returns)
            if mask.sum() < 10:
                all_ics[col].append(np.nan)
                continue
            corr = np.corrcoef(
                pd.Series(vals[mask]).rank().values,
                rank_ret[mask],
            )[0, 1]
            all_ics[col].append(corr if not np.isnan(corr) else np.nan)
        date_labels.append(ds)

    records = []
    for factor, ics in all_ics.items():
        s = pd.Series(ics, index=date_labels).dropna()
        if len(s) < 4:
            continue
        records.append({
            "pool": pool,
            "factor": factor,
            "family": factor_to_family.get(factor, "basics"),
            "ic_mean": ic_mean(s),
            "ic_ir": ic_ir(s),
            "ic_pos_ratio": ic_positive_ratio(s),
            "n_dates": len(s),
        })
    return pd.DataFrame(records).sort_values("ic_ir", key=abs, ascending=False)


def compute_family_ics(factor_results: pd.DataFrame) -> pd.DataFrame:
    scores = []
    for family in FAMILIES:
        sub = factor_results[factor_results["family"] == family]
        if len(sub) < 2:
            continue
        scores.append({
            "family": family,
            "n_factors": len(sub),
            "mean_ic": sub["ic_mean"].mean(),
            "mean_abs_ic": sub["ic_mean"].abs().mean(),
            "mean_ir": sub["ic_ir"].mean(),
            "mean_abs_ir": sub["ic_ir"].abs().mean(),
            "mean_pos_ratio": sub["ic_pos_ratio"].mean(),
            "best_factor": sub.loc[sub["ic_ir"].abs().idxmax(), "factor"],
            "best_ir": sub["ic_ir"].abs().max(),
        })
    return pd.DataFrame(scores)


# ── print helpers ─────────────────────────────────────────────────

def print_heatmap(all_family: pd.DataFrame, title: str):
    print(f"\n{'=' * 110}")
    print(f"  {title}")
    print(f"{'=' * 110}")
    print(f"{'Pool':>8}", end="")
    for f in FAMILIES:
        print(f"  {f:>10}", end="")
    print()
    for pool in POOLS:
        print(f"{pool:>8}", end="")
        sub = all_family[all_family["pool"] == pool]
        for family in FAMILIES:
            row = sub[sub["family"] == family]
            if len(row) == 0:
                print("     —      ", end="")
            else:
                ir = row.iloc[0]["mean_abs_ir"]
                if ir > 0.20:
                    print(f"  \033[92m{ir:+.4f}\033[0m  ", end="")
                elif ir > 0.10:
                    print(f"  \033[93m{ir:+.4f}\033[0m  ", end="")
                else:
                    print(f"  \033[90m{ir:+.4f}\033[0m  ", end="")
        print()
    print()


def print_pool_top(factor_results: dict[str, pd.DataFrame], n: int = 10):
    for pool in POOLS:
        res = factor_results[pool]
        top = res.head(n)
        print(f"\n  [{pool}] Top factors (by |IC IR|)")
        print(f"  {'Factor':40s} {'Family':12s} {'IC Mean':>8} {'IC IR':>8} {'Pos%':>6} {'N':>4}")
        print(f"  {'-'*40} {'-'*12} {'-'*8} {'-'*8} {'-'*6} {'-'*4}")
        for _, r in top.iterrows():
            print(f"  {r['factor']:40s} {r['family']:12s} {r['ic_mean']:8.4f} {r['ic_ir']:8.4f} {r['ic_pos_ratio']:6.1%} {int(r['n_dates']):4d}")


def interpret_family(family: str, ir: float, ic: float):
    msgs = {
        "basics": "基本面因子 → 市场重真实业绩，防御性较强",
        "emotion": "情绪量价因子 → 资金驱动型市场，短期博弈情绪浓",
        "growth": "成长因子 → 风险偏好上升，资金追逐高增长标的",
        "momentum": "动量因子 → 趋势延续阶段，强者恒强格局",
        "quality": "质量因子 → 避险情绪升温，资金涌入优质公司",
        "risk": "风险因子 → 高波动/高风险特征，市场不确定性大",
        "style": "风格因子 → 结构性行情，特定风格占优",
        "technical": "技术因子 → 短期交易信号有效，市场无明确方向",
        "pershare": "每股指标 → 关注分红和每股收益，偏防御价值",
    }
    direction = "正向" if ic > 0 else "反向"
    strength = "显著" if ir > 0.20 else "轻微" if ir > 0.10 else "微弱"
    print(f"    → [{strength} {direction}] {msgs.get(family, '')}")


def print_market_interpretation(all_family: pd.DataFrame):
    print(f"\n{'=' * 110}")
    print("  市场状态解读")
    print("=" * 110)
    for pool in POOLS:
        sub = all_family[all_family["pool"] == pool]
        ranked = sub.sort_values("mean_abs_ir", ascending=False)
        print(f"\n  ── {pool} ──")
        for i, (_, r) in enumerate(ranked.iterrows()):
            if i >= 2:
                break
            print(f"    #{i+1} 因子家族: {r['family']}  (|IC IR|={r['mean_abs_ir']:.4f}, IC={r['mean_ic']:+.4f})")
            interpret_family(r["family"], r["mean_abs_ir"], r["mean_ic"])

    print("\n  ── 大盘 vs 小盘风格对比 (HS300 vs ZZ1000) ──")
    hs = all_family[all_family["pool"] == "HS300"].set_index("family")
    zz = all_family[all_family["pool"] == "ZZ1000"].set_index("family")
    for fam in sorted(set(hs.index) & set(zz.index)):
        h_ir = hs.loc[fam, "mean_abs_ir"]
        z_ir = zz.loc[fam, "mean_abs_ir"]
        h_ic = hs.loc[fam, "mean_ic"]
        z_ic = zz.loc[fam, "mean_ic"]
        diff = h_ir - z_ir
        if abs(diff) > 0.03:
            winner = "大盘" if diff > 0 else "小盘"
            print(f"    {fam:12s}: 大盘IR={h_ir:.4f}({'正' if h_ic>0 else '负'})  小盘IR={z_ir:.4f}({'正' if z_ic>0 else '负'})  → {winner}更有效")
        else:
            print(f"    {fam:12s}: 大盘IR={h_ir:.4f}  小盘IR={z_ir:.4f}  → 差异不大")


def compute_regime_shift(factor_results_april: dict[str, pd.DataFrame],
                          factor_results_may: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Compare per-factor IC direction consistency between months."""
    shift_results: dict[str, pd.DataFrame] = {}
    for pool in POOLS:
        apr = factor_results_april[pool].set_index("factor")[["ic_mean", "ic_ir", "family"]]
        may = factor_results_may[pool].set_index("factor")[["ic_mean", "ic_ir", "family"]]
        common = sorted(set(apr.index) & set(may.index))
        rows = []
        for f in common:
            a_ic = apr.loc[f, "ic_mean"]
            m_ic = may.loc[f, "ic_mean"]
            a_ir = apr.loc[f, "ic_ir"]
            m_ir = may.loc[f, "ic_ir"]
            sign_agree = (a_ic > 0) == (m_ic > 0)
            rows.append({
                "factor": f,
                "family": apr.loc[f, "family"],
                "apr_ic": a_ic,
                "may_ic": m_ic,
                "ic_delta": m_ic - a_ic,
                "apr_ir": a_ir,
                "may_ir": m_ir,
                "sign_stable": sign_agree,
                "abs_ir_chg": abs(m_ir) - abs(a_ir),
            })
        df = pd.DataFrame(rows)
        df["regime"] = df.apply(
            lambda r: "增强" if r["sign_stable"] and r["abs_ir_chg"] > 0.05
            else "减弱" if r["sign_stable"] and r["abs_ir_chg"] < -0.05
            else "反转" if not r["sign_stable"]
            else "稳定",
            axis=1,
        )
        shift_results[pool] = df.sort_values("ic_delta", key=abs, ascending=False)
    return shift_results


def print_regime_shift(shift_results: dict[str, pd.DataFrame]):
    print(f"\n{'=' * 110}")
    print("  月度因子有效性变化 (四月 → 五月) — 风格切换检测")
    print("=" * 110)
    for pool in POOLS:
        df = shift_results[pool]
        total = len(df)
        enhanced = (df["regime"] == "增强").sum()
        weakened = (df["regime"] == "减弱").sum()
        reversed_ = (df["regime"] == "反转").sum()
        stable = (df["regime"] == "稳定").sum()
        sign_stable_pct = df["sign_stable"].mean()
        print(f"\n  ── {pool} ──")
        print(f"    IC方向稳定性: {sign_stable_pct:.1%} ({total}因子)")
        print(f"    增强: {enhanced}  减弱: {weakened}  反转: {reversed_}  稳定: {stable}")

        # top regime changes by family
        print(f"    各因子家族IC方向反转率:")
        for fam in FAMILIES:
            sub = df[df["family"] == fam]
            if len(sub) < 3:
                continue
            rev_rate = (sub["regime"] == "反转").mean()
            bar = "█" * int(rev_rate * 20) + "░" * (20 - int(rev_rate * 20))
            print(f"      {fam:12s} {bar} {rev_rate:.0%} ({len(sub)}因子)")

        # most dramatic reversals
        top_rev = df[df["regime"] == "反转"].head(5)
        if len(top_rev) > 0:
            print(f"    最大反转因子:")
            for _, r in top_rev.iterrows():
                print(f"      {r['factor']:35s} {r['family']:12s} 四月IC={r['apr_ic']:+.4f} → 五月IC={r['may_ic']:+.4f}")


def print_month_comparison_heatmap(family_april: dict[str, pd.DataFrame],
                                    family_may: dict[str, pd.DataFrame]):
    print(f"\n{'=' * 110}")
    print("  月度对比: 因子家族 |IC IR| 变化 (四月→五月)")
    print("=" * 110)
    print(f"{'Pool':>8}  {'Family':12s}  {'四月':>8}  {'五月':>8}  {'变化':>8}  {'方向':>6}")
    print(f"  {'-'*56}")
    for pool in POOLS:
        apr = family_april[pool].set_index("family")
        may = family_may[pool].set_index("family")
        for fam in FAMILIES:
            if fam not in apr.index or fam not in may.index:
                continue
            a_ir = apr.loc[fam, "mean_abs_ir"]
            m_ir = may.loc[fam, "mean_abs_ir"]
            delta = m_ir - a_ir
            arrow = "↑" if delta > 0 else "↓"
            a_ic = apr.loc[fam, "mean_ic"]
            m_ic = may.loc[fam, "mean_ic"]
            direction_change = ""
            if (a_ic > 0) != (m_ic > 0):
                direction_change = "方向反转!"
            color = "\033[92m" if delta > 0.05 else "\033[91m" if delta < -0.05 else "\033[90m"
            print(f"  {pool:>8}  {fam:12s}  {a_ir:8.4f}  {m_ir:8.4f}  {color}{delta:+8.4f}{arrow}\033[0m  {direction_change}")


# ── main ─────────────────────────────────────────────────────────

def process_pools(data: dict[str, pd.DataFrame],
                  factor_to_family: dict[str, str],
                  date_subset: list[str] | None = None) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    factor_results: dict[str, pd.DataFrame] = {}
    family_results: dict[str, pd.DataFrame] = {}
    member_sizes: dict[str, pd.DataFrame] = {}

    for pool in POOLS:
        members = build_pool_constituents(pool, data)
        size_info = {ds: len(s) for ds, s in members.items()}
        member_sizes[pool] = pd.Series(size_info)

        factor_ics = compute_pool_ics(pool, data, members, factor_to_family, date_subset)
        factor_results[pool] = factor_ics
        family_results[pool] = compute_family_ics(factor_ics)

    return factor_results, family_results, member_sizes


def main():
    print("=" * 80)
    print("  四月+五月 A股因子综合分析 (2026-04-01 ~ 2026-05-21)")
    print(f"  总交易日: {len(ALL_DATES)} (四月{len(APRIL_DATES)}天 + 五月{len(MAY_DATES)}天)")
    print("=" * 80)

    # Step 1: load data
    print("\n[1/6] Loading factor data...")
    data = load_data(ALL_DATES)
    print(f"  Loaded {len(data)} trading days")
    if not data:
        print("  ERROR: no data loaded!")
        return

    # Step 2: classify factors
    print("\n[2/6] Classifying 260 factors into 9 economic families...")
    sample_df = next(iter(data.values()))
    factor_to_family = classify_factors(sample_df)
    family_counts = pd.Series(list(factor_to_family.values())).value_counts()
    for fam, cnt in family_counts.items():
        print(f"    {fam:12s}: {cnt}")

    # Step 3: compute ICs for full period, April only, May only
    print("\n[3/6] Computing factor ICs...")
    print("  Full period (Apr+May)...")
    full_results, full_family, sizes = process_pools(data, factor_to_family)
    print("  April only...")
    apr_results, apr_family, _ = process_pools(data, factor_to_family, APRIL_DATES)
    print("  May only...")
    may_results, may_family, _ = process_pools(data, factor_to_family, MAY_DATES)

    # Step 4: heatmaps
    print("\n[4/6] Generating reports...")
    all_family_full = pd.concat(
        [df.assign(pool=pool) for pool, df in full_family.items()],
        ignore_index=True,
    )
    print_heatmap(all_family_full, "全时段 (四月+五月) 股票池 × 因子家族  |IC IR| 热力图")

    all_family_apr = pd.concat(
        [df.assign(pool=pool) for pool, df in apr_family.items()],
        ignore_index=True,
    )
    print_heatmap(all_family_apr, "四月 股票池 × 因子家族  |IC IR| 热力图")

    all_family_may = pd.concat(
        [df.assign(pool=pool) for pool, df in may_family.items()],
        ignore_index=True,
    )
    print_heatmap(all_family_may, "五月 股票池 × 因子家族  |IC IR| 热力图")

    # Step 5: regime shift analysis
    print("\n[5/6] Regime shift analysis...")
    shift_results = compute_regime_shift(apr_results, may_results)
    print_regime_shift(shift_results)
    print_month_comparison_heatmap(apr_family, may_family)

    # Step 6: market interpretation + top factors
    print_market_interpretation(all_family_full)
    print("\n  ── 全时段 Top 10 因子 (全A视角, SMALL池) ──")
    print_pool_top(may_results, n=10)

    # Step 7: save to CSV
    print("\n[6/6] Saving results...")
    out_dir = PROJ / "output" / "analysis_apr_may_2026"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_family_full.to_csv(out_dir / "family_ic_ir_full.csv", index=False, float_format="%.6f")
    all_family_apr.to_csv(out_dir / "family_ic_ir_april.csv", index=False, float_format="%.6f")
    all_family_may.to_csv(out_dir / "family_ic_ir_may.csv", index=False, float_format="%.6f")

    for pool in POOLS:
        for label, res in [("full", full_results), ("apr", apr_results), ("may", may_results)]:
            res[pool].to_csv(
                out_dir / f"factor_ics_{pool.lower()}_{label}.csv",
                index=False,
                float_format="%.6f",
            )
    for pool in POOLS:
        shift_results[pool].to_csv(
            out_dir / f"regime_shift_{pool.lower()}.csv",
            index=False,
            float_format="%.6f",
        )

    print(f"  Results saved to {out_dir}/")
    print("\n  Done!")


if __name__ == "__main__":
    main()

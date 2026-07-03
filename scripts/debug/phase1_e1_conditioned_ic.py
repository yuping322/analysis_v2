"""
Phase 1-E1: 状态条件 IC 分析（全A × 3d 窗口）

优化版：先缓存因子数据为 parquet，再分析。
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("phase1_e1")

OUT_DIR = Path("data_cache/temp/research/phase1_e1")
FACTOR_DIR = Path("data_cache/ml_data/factors")
REGIME_CSV = Path("data_cache/temp/research/phase0_q3/csi300_regime_data.csv")

# 代表因子（覆盖主要因子家族）
FACTOR_COLS = [
    "ROC6", "ROC12", "ROC60", "ROC120",
    "Price1M", "Price3M", "Price1Y",
    "BIAS10", "BIAS60",
    "VOL5", "VOL10", "VOL20",
    "VSTD10", "VSTD20",
    "ATR6", "ATR14",
    "TVMA6", "DAVOL5", "DAVOL10", "DAVOL20",
    "fifty_two_week_close_rank",
    "cfo_to_ev", "eps_ttm", "roe_ttm",
    "money_flow_20", "MFI14",
    "MAC5", "MAC10", "MAC20", "MAC60",
]

NEEDED_COLS = ["instrument", "trade_date", "close"] + FACTOR_COLS

# 缓存 parquet（加速重复运行）
PANEL_CACHE = Path("data_cache/temp/research/phase1_e1/factor_panel.parquet")

# 因子家族分组
FACTOR_FAMILIES = {
    "Momentum/Price": ["ROC6", "ROC12", "ROC60", "ROC120", "Price1M", "Price3M", "Price1Y", "BIAS10", "BIAS60"],
    "Volatility": ["VOL5", "VOL10", "VOL20", "VSTD10", "VSTD20", "ATR6", "ATR14"],
    "Volume/Turnover": ["TVMA6", "DAVOL5", "DAVOL10", "DAVOL20"],
    "Cross-sectional": ["fifty_two_week_close_rank"],
    "Fundamental": ["cfo_to_ev", "eps_ttm", "roe_ttm"],
    "Flow/Money": ["money_flow_20", "MFI14"],
    "MACD": ["MAC5", "MAC10", "MAC20", "MAC60"],
}


def build_factor_panel() -> pd.DataFrame:
    """将每年因子文件合并为 panel（parquet 缓存）。"""
    if PANEL_CACHE.exists():
        logger.info("Loading cached panel from %s", PANEL_CACHE)
        df = pd.read_parquet(PANEL_CACHE)
        logger.info("  %d rows, %d stocks", len(df), df["instrument"].nunique())
        return df

    logger.info("Building factor panel from CSV files...")
    dfs = []
    for year in [2024, 2025, 2026]:
        files = sorted(FACTOR_DIR.glob(f"{year}/factors_*.csv"))
        logger.info("  Year %d: %d files", year, len(files))

        # Determine available columns from first file
        first_cols = pd.read_csv(files[0], nrows=0).columns.tolist()
        year_cols = [c for c in NEEDED_COLS if c in first_cols]
        logger.info("    Available: %d/%d columns", len(year_cols), len(NEEDED_COLS))

        year_data = {}
        for f in files:
            try:
                df = pd.read_csv(f, usecols=year_cols)
                year_data[f.name] = df
            except ValueError:
                file_cols = pd.read_csv(f, nrows=0).columns.tolist()
                file_avail = [c for c in year_cols if c in file_cols]
                df = pd.read_csv(f, usecols=file_avail)
                year_data[f.name] = df

        if year_data:
            year_df = pd.concat(year_data.values(), ignore_index=True)
            year_df["trade_date"] = pd.to_datetime(year_df["trade_date"])
            logger.info("    → %d rows, %d stocks", len(year_df), year_df["instrument"].nunique())
            dfs.append(year_df)

    full = pd.concat(dfs, ignore_index=True)
    full = full.sort_values(["instrument", "trade_date"]).reset_index(drop=True)
    logger.info("Total panel: %d rows, %d stocks", len(full), full["instrument"].nunique())

    PANEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(PANEL_CACHE)
    logger.info("Cached to %s", PANEL_CACHE)
    return full


def compute_daily_ic(
    df: pd.DataFrame, factor_cols: list[str], ret_col: str
) -> pd.DataFrame:
    """对每个日期计算所有因子的截面 Rank IC（向量化）。"""
    records = []

    for date, group in df.groupby("trade_date"):
        group = group.dropna(subset=[ret_col])
        if len(group) < 50:
            continue

        # 向量化：所有因子同时 rank + corrwith
        factor_ranks = group[factor_cols].rank()
        ret_rank = group[ret_col].rank()
        ics = factor_ranks.corrwith(ret_rank).to_dict()

        for factor, ic in ics.items():
            if pd.notna(ic):
                records.append({"date": date, "factor": factor, "ic": ic})

    return pd.DataFrame(records)


def aggregate_ic(ic_df: pd.DataFrame) -> pd.DataFrame:
    return (
        ic_df.groupby("factor")["ic"]
        .agg(["mean", "std", "count"])
        .rename(columns={"mean": "ic_mean", "std": "ic_std", "count": "n_days"})
        .assign(
            ic_ir=lambda x: x["ic_mean"] / x["ic_std"].clip(lower=1e-6),
            ic_abs=lambda x: x["ic_mean"].abs(),
        )
        .sort_values("ic_abs", ascending=False)
        .reset_index()
    )


def load_regime_labels() -> pd.DataFrame:
    """加载 CSI 300 状态标签。"""
    df = pd.read_csv(REGIME_CSV, parse_dates=["date"])
    return df[["date", "regime"]].dropna()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 加载因子面板（parquet 缓存）
    panel = build_factor_panel()

    # 2. 计算 3d 前向收益
    logger.info("Computing 3d forward returns...")
    panel["close_fwd_3d"] = panel.groupby("instrument")["close"].shift(-3)
    panel["ret_3d"] = panel["close_fwd_3d"] / panel["close"] - 1
    panel = panel.dropna(subset=["ret_3d"])
    logger.info("  %d rows with 3d returns", len(panel))

    # 3. 加载状态标签并合并
    regime = load_regime_labels()
    panel["date"] = panel["trade_date"]
    merged = panel.merge(regime, on="date", how="inner")
    logger.info("Merged with regime: %d rows", len(merged))

    # 状态三分类
    merged["regime_group"] = merged["regime"].apply(
        lambda r: "TRENDING" if r in ("TRENDING_UP", "TRENDING_DOWN") else r
    )

    state_counts = merged.groupby("regime_group")["date"].nunique()
    for s, n in state_counts.items():
        logger.info("  %s: %d days (%.1f%%)", s, n, n / sum(state_counts) * 100)

    # 4. 计算无条件 IC
    logger.info("Computing unconditional IC...")
    ic_uncond = compute_daily_ic(merged, FACTOR_COLS, "ret_3d")
    agg_uncond = aggregate_ic(ic_uncond).rename(
        columns={c: f"{c}" for c in ["ic_mean", "ic_std", "ic_ir", "ic_abs", "n_days"]}
    )

    # 5. 计算条件 IC（按状态）
    logger.info("Computing conditional IC...")
    agg_conditioned = {}
    for regime_name in ["QUIET", "HIGH_VOL", "TRENDING"]:
        sub = merged[merged["regime_group"] == regime_name]
        ic_df = compute_daily_ic(sub, FACTOR_COLS, "ret_3d")
        suff = regime_name
        agg_conditioned[regime_name] = aggregate_ic(ic_df).rename(
            columns={c: f"{c}_{suff}" if c not in ("factor",) else c
                     for c in ["ic_mean", "ic_std", "ic_ir", "ic_abs", "n_days"]}
        )

    # 6. 合并结果
    summary = agg_uncond[["factor", "ic_mean", "ic_ir", "n_days"]].copy()
    for rn in ["QUIET", "HIGH_VOL", "TRENDING"]:
        a = agg_conditioned[rn][["factor", f"ic_mean_{rn}", f"ic_ir_{rn}", f"n_days_{rn}"]]
        summary = summary.merge(a, on="factor", how="outer")

    # 计算条件提升
    for rn in ["QUIET", "HIGH_VOL", "TRENDING"]:
        summary[f"diff_{rn}"] = summary[f"ic_mean_{rn}"] - summary["ic_mean"]
        summary[f"improve_{rn}"] = (summary[f"ic_mean_{rn}"].abs() > summary["ic_mean"].abs())

    # 7. 按因子家族汇总
    family_summary = []
    for family, factors in FACTOR_FAMILIES.items():
        fam_sub = summary[summary["factor"].isin(factors)]
        if fam_sub.empty:
            continue
        row = {"family": family, "n_factors": len(fam_sub)}
        row["ic_uncond"] = fam_sub["ic_mean"].abs().mean()
        for rn in ["QUIET", "HIGH_VOL", "TRENDING"]:
            row[f"ic_{rn}"] = fam_sub[f"ic_mean_{rn}"].abs().mean()
            row[f"improve_{rn}"] = (fam_sub[f"improve_{rn}"]).mean()
        family_summary.append(row)

    fam_df = pd.DataFrame(family_summary)
    fam_df.to_csv(OUT_DIR / "family_summary.csv", index=False, float_format="%.4f")

    # 8. 保存详细结果
    summary.to_csv(OUT_DIR / "conditioned_ic_results.csv", index=False, float_format="%.6f")

    # 9. 报告
    lines = [
        "# Phase 1-E1: 状态条件 IC 分析报告",
        "",
        f"**时间**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        f"**股票池**: 全 A（{merged['instrument'].nunique():,}只）",
        f"**期长**: 3d",
        f"**日期范围**: {merged['date'].min().date()} ~ {merged['date'].max().date()}",
        f"**因子数**: {len(FACTOR_COLS)}（覆盖 {len(FACTOR_FAMILIES)} 个家族）",
        "",
        "---",
        "",
        "## 状态分布",
        "",
    ]
    for s, n in state_counts.items():
        lines.append(f"- **{s}**: {n} 天 ({n/sum(state_counts)*100:.1f}%)")

    lines.extend([
        "",
        "---",
        "",
        "## 按因子家族汇总",
        "",
        "| 家族 | N | 无条件 | QUIET | HIGH_VOL | TRENDING | QUIET改善 | HV改善 | TR改善 |",
        "|------|---|--------|-------|----------|----------|----------|--------|--------|",
    ])
    for _, r in fam_df.iterrows():
        lines.append(
            f"| {r['family']:<25s} | {r['n_factors']:>2d} | {r['ic_uncond']:.4f} | "
            f"{r['ic_QUIET']:.4f} | {r['ic_HIGH_VOL']:.4f} | {r['ic_TRENDING']:.4f} | "
            f"{r['improve_QUIET']:.0%} | {r['improve_HIGH_VOL']:.0%} | {r['improve_TRENDING']:.0%} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 全样本 IC Top 20",
        "",
        "| 因子 | 无条件 IC | ICIR | QUIET IC | HV IC | TRENDING IC |",
        "|------|----------|------|----------|-------|------------|",
    ])
    for _, r in summary.head(20).iterrows():
        lines.append(
            f"| {r['factor']:<25s} | {r['ic_mean']:+7.4f} | {r['ic_ir']:+7.3f} | "
            f"{r.get('ic_mean_QUIET', 0):+7.4f} | {r.get('ic_mean_HIGH_VOL', 0):+7.4f} | "
            f"{r.get('ic_mean_TRENDING', 0):+7.4f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 各状态 IC 提升 > 50% 的因子",
        "",
    ])
    for rn in ["QUIET", "HIGH_VOL", "TRENDING"]:
        improved = summary[summary[f"improve_{rn}"].fillna(False)]
        improved = improved.sort_values(f"diff_{rn}", key=abs, ascending=False)
        lines.append(f"### {rn}")
        lines.append("")
        if improved.empty:
            lines.append("无 IC 提升的因子")
        else:
            lines.append(f"| 因子 | 无条件 IC | 条件 IC | 差异 | 提升 |")
            lines.append(f"|------|----------|--------|------|------|")
            for _, r in improved.head(8).iterrows():
                imp_pct = (abs(r[f"ic_mean_{rn}"]) / max(abs(r["ic_mean"]), 1e-8) - 1) * 100
                lines.append(
                    f"| {r['factor']:<25s} | {r['ic_mean']:+7.4f} | "
                    f"{r[f'ic_mean_{rn}']:+7.4f} | {r[f'diff_{rn}']:+7.4f} | "
                    f"{imp_pct:+.0f}% |"
                )
        lines.append("")

    text = "\n".join(lines)
    with open(OUT_DIR / "report.md", "w") as f:
        f.write(text)

    logger.info("\n%s", text)
    logger.info("Saved to %s", OUT_DIR / "report.md")


if __name__ == "__main__":
    main()

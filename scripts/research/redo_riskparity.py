#!/usr/bin/env python3
"""
统一因子池后重跑 RiskParity。

挑选 2018-2025 每年都有 >80% 交易日有数据的因子，然后：
  - 等权全因子 (baseline)
  - RiskParity (逆波动率加权，每年初用去年全年 vol 算权重)
  - ML_S1_YoyOnly (yoy_eps_q / yoy_eps 单因子)
  - P6 (4 个 rolling var/rank 复合因子)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)

from analysis_v2.core import FactorCache

cache = FactorCache()
OUTPUT = Path("data_cache/temp/research/redo_riskparity")
OUTPUT.mkdir(parents=True, exist_ok=True)

START = "2018-01-01"
END = "2025-12-31"
YEARS = list(range(2018, 2026))
# 2025 factor data is sparse (technical factors only computed Jan only, financial up to Jun).
# Use 2018-2024 for factor filtering, then run portfolio on all available dates.
FILTER_YEARS = list(range(2018, 2025))
TRADING_DAYS_FULL = 242

CANDIDATES = [
    "bias_20",
    "rsi_14",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
    "bias_10",
    "bias_60",
    "atr_14",
    "ma_5",
    "ma_10",
    "ma_60",
    "gs_ret_std_20",
]

FILE_MAP: dict[str, str] = {
    "bias_20": "factors_technical.parquet",
    "rsi_14": "factors_technical.parquet",
    "ma_20": "factors_technical.parquet",
    "bias_10": "factors_technical.parquet",
    "bias_60": "factors_technical.parquet",
    "atr_14": "factors_technical.parquet",
    "ma_5": "factors_technical.parquet",
    "ma_10": "factors_technical.parquet",
    "ma_60": "factors_technical.parquet",
    "amt_1m_3m": "factors_financial.parquet",
    "mom_1y": "factors_financial.parquet",
    "gs_ret_std_20": "factors_financial.parquet",
}


def coverage_per_year(name: str) -> dict[int, float]:
    """Fast coverage using schema scanning — pd.read_schema only, no data loading."""
    result: dict[int, float] = {}
    fname = FILE_MAP.get(name)
    if fname is None:
        return dict.fromkeys(FILTER_YEARS, 0.0)
    for yr in FILTER_YEARS:
        yr_dir = cache._cache_dir / "factors" / str(yr)
        if not yr_dir.is_dir():
            result[yr] = 0.0
            continue
        date_dirs = sorted(d for d in yr_dir.iterdir() if d.is_dir())
        if not date_dirs:
            result[yr] = 0.0
            continue
        # Sample every 5th date for speed, then estimate
        sample = date_dirs[::5]
        found = 0
        for d in sample:
            fp = d / fname
            if fp.exists():
                try:
                    s = pq.read_schema(fp)
                    if name in s.names:
                        found += 1
                except Exception:
                    pass
        ratio = found / len(sample) if sample else 0.0
        result[yr] = round(ratio, 4)
    return result


def filter_factors(candidates: list[str], threshold: float = 0.80) -> list[str]:
    """Keep factors where every year has coverage >= threshold."""
    selected: list[str] = []
    print(f"\n筛选因子（每年 coverage >= {threshold:.0%} 的样本日期）:\n")
    print(
        f"{'因子':<20} {'2018':>6} {'2019':>6} {'2020':>6} {'2021':>6} {'2022':>6} {'2023':>6} {'2024':>6} {'通过':>4}"
    )
    print("-" * 82)
    for name in candidates:
        cov = coverage_per_year(name)
        ok = all(r >= threshold for r in cov.values())
        cov_strs = [f"{cov[y]:.0%}" for y in FILTER_YEARS]
        print(
            f"{name:<20} {' '.join(f'{c:>6}' for c in cov_strs)} {'Y' if ok else 'N':>4}"
        )
        if ok:
            selected.append(name)
    print(f"\n筛选结果: {len(selected)}/{len(candidates)} 因子通过")
    print(f"保留因子: {selected}")
    return selected


def load_factor_panels(names: list[str]) -> dict[str, pd.DataFrame]:
    """Load all factor panels from cache."""
    return cache.get_many(
        names, START, END, ffill_days=0, ohlcv_fallback=False, return_format="dict"
    )


def compute_p6(ohlcv: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    P6 = 0.30 * prod_low_close_var
       + 0.25 * prod_low_volume_var
       + 0.25 * prod_low_turnover_20d
       + 0.20 * prod_close_rank_std

    每个子因子 = -rolling_XXX.rank(pct=True)，所以值越大表示做多倾向越强。
    不使用 expression 引擎，只从 close/volume panel 手动计算。
    """
    close = ohlcv["close"]
    volume = ohlcv["volume"]

    f1 = -close.rolling(20, min_periods=10).var()
    f1 = f1.rank(axis=1, pct=True)

    f2 = -volume.rolling(20, min_periods=10).var()
    f2 = f2.rank(axis=1, pct=True)

    avg_vol_20 = volume.rolling(20, min_periods=10).mean()
    turnover_ratio = volume / avg_vol_20.replace(0, np.nan)
    f3 = -turnover_ratio.rolling(20, min_periods=10).mean()
    f3 = f3.rank(axis=1, pct=True)

    f4 = -close.rank(axis=1, pct=True).mul(100).rolling(15, min_periods=8).std()
    f4 = f4.rank(axis=1, pct=True)

    return 0.30 * f1 + 0.25 * f2 + 0.25 * f3 + 0.20 * f4


def compute_portfolio_returns(
    factor_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    weights_method: str = "equal",
) -> pd.Series:
    """
    For each year, compute factor scores (cross-sectional rank z-score), then
    combine with given weighting method, then form long-short portfolio return.

    weights_method:
      - "equal": equal weight across all factors
      - "risk_parity": inverse volatility weighting using prior-year vol
    """
    if weights_method == "risk_parity":
        # Vol from prior year (or first year = equal)
        prior_vol: dict[str, float] = {}
        all_years_vol: dict[str, float] = {}

    combined_returns: list[pd.Series] = []

    for yr_idx, yr in enumerate(YEARS):
        in_start = f"{yr}-01-01"
        in_end = f"{yr}-12-31"

        # Subset returns for this year
        yr_ret = (
            returns.loc[in_start:in_end]
            if in_start in returns.index or in_end in returns.index
            else returns.loc[returns.index.year == yr]
        )
        if yr_ret.empty:
            continue

        # Compute daily combined factor score
        yr_factors = []
        for name, panel in factor_panels.items():
            yr_p = panel.loc[panel.index.year == yr]
            if yr_p.empty:
                continue
            # Cross-sectional rank z-score each day
            rank_pct = yr_p.rank(axis=1, pct=True, na_option="keep")
            yr_factors.append(rank_pct)

        if not yr_factors:
            continue

        combined_panel = pd.concat(yr_factors, axis=1, keys=range(len(yr_factors)))
        combined_panel = combined_panel.groupby(level=0, axis=1).first()

        # Determine weights for this year
        n = combined_panel.shape[1]
        if weights_method == "equal":
            w = np.ones(n) / n
        elif weights_method == "risk_parity":
            if yr_idx == 0:
                w = np.ones(n) / n
            else:
                # Compute vol of each factor from the whole combined panel
                # Actually: use prior year vol from the factor panels themselves
                vols = np.array(
                    [
                        prior_vol.get(name, 1.0)
                        for name in list(factor_panels.keys())[:n]
                    ]
                )
                inv_vol = 1.0 / np.maximum(vols, 1e-10)
                w = inv_vol / inv_vol.sum()

        # Score = weighted sum of rank z-scores
        # Convert to z-score first
        z_scores = []
        for i in range(n):
            col = combined_panel.iloc[:, i]
            z = (col - col.mean()) / col.std().clip(lower=1e-10)
            z_scores.append(z)
        z_panel = pd.concat(z_scores, axis=1)
        score = (z_panel * w).sum(axis=1)

        # Compute daily long-short return: top 30% - bottom 30%
        common_symbols = score.columns.intersection(yr_ret.columns)
        score = score[common_symbols]
        yr_ret_aligned = yr_ret[common_symbols]

        daily_ls = []
        for dt in score.index:
            if dt not in yr_ret_aligned.index:
                continue
            row_score = score.loc[dt].dropna()
            row_ret = yr_ret_aligned.loc[dt]
            if len(row_score) < 60:
                continue
            cutoff = int(len(row_score) * 0.3)
            sorted_idx = row_score.sort_values(ascending=False)
            top = sorted_idx.index[:cutoff]
            bot = sorted_idx.index[-cutoff:]
            ls_ret = row_ret[top].mean() - row_ret[bot].mean()
            daily_ls.append(pd.Series(ls_ret, index=[dt]))

        if daily_ls:
            combined_returns.append(pd.concat(daily_ls))

        # Update prior vol for next year (using this year's factor panel return vol)
        if weights_method == "risk_parity":
            for i, name in enumerate(list(factor_panels.keys())[:n]):
                col = combined_panel.iloc[:, i]
                daily_vol = col.std()
                prior_vol[name] = daily_vol

    if not combined_returns:
        return pd.Series(dtype=float)
    return pd.concat(combined_returns).sort_index()


def annual_metrics(ls_returns: pd.Series) -> pd.DataFrame:
    """Compute annual and full-period metrics for a long-short return series."""
    rows = []
    for yr in YEARS:
        sub = ls_returns.loc[ls_returns.index.year == yr]
        if len(sub) < 10:
            continue
        ann_ret = sub.mean() * 242
        ann_vol = sub.std() * np.sqrt(242)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
        max_dd = (sub.cumsum().cummax() - sub.cumsum()).max()
        rows.append(
            {
                "year": str(yr),
                "n_days": len(sub),
                "ann_ret": ann_ret,
                "ann_vol": ann_vol,
                "sharpe": sharpe,
                "max_dd": max_dd,
                "calmar": ann_ret / max_dd if max_dd > 0 else np.inf,
            }
        )
    sub = ls_returns
    if len(sub) >= 10:
        ann_ret = sub.mean() * 242
        ann_vol = sub.std() * np.sqrt(242)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
        max_dd = (sub.cumsum().cummax() - sub.cumsum()).max()
        rows.append(
            {
                "year": "all",
                "n_days": len(sub),
                "ann_ret": ann_ret,
                "ann_vol": ann_vol,
                "sharpe": sharpe,
                "max_dd": max_dd,
                "calmar": ann_ret / max_dd if max_dd > 0 else np.inf,
            }
        )
    return pd.DataFrame(rows).set_index("year")


def apply_tcost(ls_returns: pd.Series, cost: float = 0.003) -> pd.Series:
    """Apply transaction cost: reduce each day's return by cost * 2 (round-trip)."""
    return ls_returns - cost * 2


def main():
    print("=" * 80)
    print("RiskParity 重跑 — 统一因子池后")
    print(f"范围: {START} → {END}")
    print("=" * 80)

    # Step 1: filter factors by annual coverage
    selected = filter_factors(CANDIDATES, threshold=0.80)
    if not selected:
        print("没有因子通过筛选，退出")
        return

    # Step 2: load factor panels
    print("\n加载因子面板...")
    panels = load_factor_panels(selected)
    print(f"加载了 {len(panels)} 个因子")

    # Step 3: load returns
    print("加载日收益率...")
    returns = cache.daily_returns(START, END)
    print(f"收益率面板: {returns.shape}")

    # Step 4: load OHLCV for P6
    print("加载行情面板 (P6 计算)...")
    ohlcv = cache.load_market_panel(START, END, columns=["close", "volume"])
    print(f"行情面板: close {ohlcv['close'].shape}, volume {ohlcv['volume'].shape}")

    # Step 5: compute P6
    print("\n计算 P6 复合因子...")
    p6_panel = compute_p6(ohlcv)
    print(f"P6 面板: {p6_panel.shape}")

    # Step 6: load yoy_eps for ML_S1_YoyOnly
    print("\n加载 yoy_eps 因子 (ML_S1)...")
    yoy_eps = cache.get("yoy_eps", START, END, ffill_days=0, ohlcv_fallback=False)
    print(f"yoy_eps 面板: {yoy_eps.shape}")

    # Step 7: compute long-short returns for each method
    print("\n计算各策略长短期收益...")

    print("  [1/4] Baseline (等权全因子)...")
    ls_equal = compute_portfolio_returns(panels, returns, weights_method="equal")

    print("  [2/4] RiskParity (逆波动率加权)...")
    ls_rp = compute_portfolio_returns(panels, returns, weights_method="risk_parity")

    print("  [3/4] ML_S1_YoyOnly...")
    yoy_panels = {"yoy_eps": yoy_eps}
    ls_yoy = compute_portfolio_returns(yoy_panels, returns, weights_method="equal")

    print("  [4/4] P6...")
    p6_panels = {"P6": p6_panel}
    ls_p6 = compute_portfolio_returns(p6_panels, returns, weights_method="equal")

    # Step 8: compute metrics
    print("\n计算各策略年度指标...")
    metrics = {
        "Baseline(等权)": ls_equal,
        "RiskParity(逆波动率)": ls_rp,
        "ML_S1_YoyOnly": ls_yoy,
        "P6": ls_p6,
    }

    report_lines = [
        "# RiskParity 重跑结果\n",
        f"范围: {START} → {END}\n",
        f"筛选因子 ({len(selected)}): {selected}\n\n",
    ]

    # Full table
    all_rows = []
    for name, ls_ret in metrics.items():
        if ls_ret.empty:
            print(f"  {name}: 空结果，跳过")
            continue
        am = annual_metrics(ls_ret)
        am["strategy"] = name
        am = am.reset_index().set_index(["strategy", "index"])
        all_rows.append(am)

    if all_rows:
        full_table = pd.concat(all_rows)
        print(f"\n{full_table.to_string()}")
        report_lines.append("## 年度绩效指标\n\n")
        report_lines.append(full_table.to_string())
        report_lines.append("\n\n")

    # Transaction cost analysis for RiskParity and P6
    print("\n千三交易成本敏感性分析...")
    cost = 0.003
    cost_rows = []
    for name, ls_ret in [("RiskParity", ls_rp), ("P6", ls_p6)]:
        if ls_ret.empty:
            continue
        ls_after = apply_tcost(ls_ret, cost)
        before = annual_metrics(ls_ret)
        after = annual_metrics(ls_after)
        before["cost"] = "before"
        after["cost"] = "after (0.3%)"
        combined = pd.concat([before, after])
        combined["strategy"] = name
        combined = combined.reset_index().set_index(["cost", "strategy", "index"])
        cost_rows.append(combined)
        print(f"\n{name}:")
        print(combined.to_string())

    report_lines.append("\n## 千三交易成本敏感性分析\n\n")
    if cost_rows:
        cost_table = pd.concat(cost_rows)
        report_lines.append(cost_table.to_string())

    report_path = OUTPUT / "report.md"
    report_path.write_text("\n".join(report_lines))
    print(f"\n报告已写入 {report_path}")


if __name__ == "__main__":
    main()

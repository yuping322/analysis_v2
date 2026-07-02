"""
8-Dimension Alpha Evaluation System.

Reorganises the 18-category factor zoo into 8 orthogonal dimensions,
each independently generating alpha:

1. Quality (质量)  — 盈利能力、盈利质量、应计利润、稳定性
2. Value   (估值)  — EP、BP、SP、CFP、综合估值得分
3. LowVol  (低波)  — 波动率、下行风险、beta、Sharpe
4. Momentum(动量)  — 价格动量、行业动量、TRIX、ROC
5. Size    (小盘)  — ln市值、非线性市值
6. Growth  (成长)  — YoY EPS/ROE/NP/OpsRev/OCFPS
7. Sentiment(情绪) — 散户情绪、资金博弈、涨跌比、换手率变化
8. Sector  (板块)  — 行业动量/广度/轮动、板块联动
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import pandas as pd
import warnings

logger = logging.getLogger("eight_dim")

# ─────────────────────────────────────────────
#  8-Dimension definition
# ─────────────────────────────────────────────

EIGHT_DIMENSIONS: dict[str, dict[str, Any]] = {
    "Quality": {
        "label": "质量",
        "description": "盈利能力、盈利质量、应计利润、价格稳定性",
        "factors": [
            "defense_profitability",
            "defense_price_stability",
            "defense_quality_raw",
            "defense_accrual_proxy",
        ],
        "invert": [],           # higher is better for all
        "min_factors": 2,
    },
    "Value": {
        "label": "估值",
        "description": "EP、BP、SP、CFP 等估值得分",
        "factors": [
            "value_earnings_yield",
            "value_book_to_price",
            "value_ps_inv",
            "value_pcf_inv",
            "value_composite",
        ],
        "invert": [],
        "min_factors": 2,
    },
    "LowVol": {
        "label": "低波",
        "description": "波动率、下行风险、beta、Sharpe",
        "factors": [
            "volatility_20",
            "volatility_60",
            "volatility_120",
            "sharpe_20",
            "sharpe_60",
            "sharpe_120",
        ],
        "invert": [
            "volatility_20",
            "volatility_60",
            "volatility_120",
        ],  # lower volatility = better
        "min_factors": 2,
    },
    "Momentum": {
        "label": "动量",
        "description": "价格动量、行业动量、TRIX、ROC",
        "factors": [
            "momentum_20",
            "momentum_60",
            "momentum_120",
            "roc_6",
            "roc_12",
            "roc_20",
            "roc_60",
            "trix",
            "ind_momentum_20",
            "ind_momentum_60",
        ],
        "invert": [],
        "min_factors": 2,
    },
    "Size": {
        "label": "小盘",
        "description": "市值、非线性市值、立方市值",
        "factors": ["size"],
        "invert": ["size"],  # smaller = better for SMB
        "min_factors": 1,
    },
    "Growth": {
        "label": "成长",
        "description": "YoY EPS/ROE/NP/OpsRev/OCFPS 等基本面增长",
        "factors": [
            "yoy_eps",
            "yoy_roe",
            "yoy_np",
            "yoy_or",
            "yoy_ocfps",
            "yoy_bps",
            "yoy_np_q",
            "yoy_or_q",
        ],
        "invert": [],
        "min_factors": 2,
    },
    "Sentiment": {
        "label": "情绪",
        "description": "散户情绪、资金博弈、涨跌比、换手率变化",
        "factors": [
            "sent_turnover_change",
            "sent_vol_abnormality",
            "sent_amount_abnormality",
            "sent_amount_trend",
            "sent_vol_ratio",
            "sent_adv_ratio",
            "sent_composite",
            "sent_streak_up_5",
            "sent_streak_down_5",
        ],
        "invert": ["sent_streak_down_5"],
        "min_factors": 2,
    },
    "Sector": {
        "label": "板块",
        "description": "行业动量/广度/轮动强度、板块联动",
        "factors": [
            "ind_momentum_20",
            "ind_momentum_60",
            "ind_adjusted_mom_20",
            "ind_adjusted_mom_60",
            "ind_breadth_20",
            "ind_breadth_60",
            "ind_rotation_5",
            "ind_rotation_20",
        ],
        "invert": [],
        "min_factors": 2,
    },
}


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────


def _avg_rank(
    panels: dict[str, pd.DataFrame | pd.Series],
    factor_names: list[str],
    invert_names: list[str] | None = None,
    ffill: bool = True,
) -> pd.DataFrame | None:
    """平均 percentile rank (per-stock, per-date) 得到复合得分."""
    invert = set(invert_names or [])
    parts: list[pd.DataFrame] = []
    for name in factor_names:
        src = panels.get(name)
        if src is None:
            continue
        if isinstance(src, pd.Series):
            src = src.to_frame(name)
        rk = src.rank(axis=1, pct=True)
        if name in invert:
            rk = -rk
        parts.append(rk)
    if not parts:
        return None
    ref = max(parts, key=lambda p: p.shape[0] * p.shape[1])
    aligned = [p.reindex(index=ref.index, columns=ref.columns) for p in parts]
    # Forward-fill fundamental factors (e.g. yoy_*) that are sparse.
    # We MUST fill BEFORE reindex: reindex sets non-overlapping dates to NaN,
    # so ffill after reindex would have nothing to propagate.
    if ffill:
        ffilled = []
        for df in aligned:
            # Extend index backward so ffill can propagate values
            combined_idx = ref.index.union(df.index).sort_values()
            ffilled.append(
                df.reindex(index=combined_idx)
                .ffill()
                .reindex(index=ref.index)
            )
        aligned = ffilled
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        arr = np.stack([df.values for df in aligned], axis=-1)
        avg = np.nanmean(arr, axis=-1)
    result = pd.DataFrame(avg, index=ref.index, columns=ref.columns)
    if ffill:
        result = result.ffill()
    return result


def _per_date_rank_ic(
    factor: pd.DataFrame,
    forward_ret: pd.DataFrame,
    min_stocks: int = 30,
) -> pd.Series:
    """Per-date Spearman rank-IC between factor and forward return."""
    from analysis_v2.core.ic_core import cross_sectional_ic
    return cross_sectional_ic(factor, forward_ret, method="rank", min_stocks=min_stocks)


# ─────────────────────────────────────────────
#  Composite builder
# ─────────────────────────────────────────────


def add_eight_dim_composites(panels: dict) -> dict:
    """为 8 个维度分别构建复合得分，存入 panels."""
    for dim_name, dim_cfg in EIGHT_DIMENSIONS.items():
        key = f"dim_{dim_name.lower()}"
        available = [n for n in dim_cfg["factors"] if n in panels]
        if len(available) < dim_cfg["min_factors"]:
            logger.info(
                f"  [8Dim] {dim_name}: insufficient factors "
                f"({len(available)}/{dim_cfg['min_factors']}), skip"
            )
            continue
        composite = _avg_rank(panels, available, dim_cfg.get("invert"))
        if composite is not None:
            panels[key] = composite
            # Also store z-scored version
            c_mean = composite.mean(axis=1)
            c_std = composite.std(axis=1).replace(0, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                panels[f"{key}_z"] = composite.sub(c_mean, axis=0).div(c_std, axis=0)
            logger.info(
                f"  [8Dim] {dim_name}: composite from "
                f"{len(available)}/{len(dim_cfg['factors'])} factors"
            )
    return panels


# ─────────────────────────────────────────────
#  Per-dimension IC computation
# ─────────────────────────────────────────────


def compute_per_date_ic(
    panels: dict,
    rets: pd.DataFrame,
    dim_names: list[str] | None = None,
    min_stocks: int = 30,
) -> dict[str, pd.DataFrame]:
    """计算每个维度的逐日 rank-IC 及统计量.

    Returns: {dim_name: DataFrame with ic_mean, ic_std, ic_ir, win_rate, n_dates}
    """
    dims = dim_names or list(EIGHT_DIMENSIONS.keys())
    results: dict[str, pd.DataFrame] = {}

    for dim in dims:
        key = f"dim_{dim.lower()}"
        composite = panels.get(key)
        if composite is None:
            logger.info(f"  [8Dim] {dim}: no composite found, skip IC eval")
            continue
        ic_series = _per_date_rank_ic(composite, rets, min_stocks=min_stocks)
        if len(ic_series) < 5:
            continue
        results[dim] = pd.DataFrame(
            {
                "ic_mean": ic_series.mean(),
                "ic_std": ic_series.std(),
                "ic_ir": ic_series.mean() / ic_series.std()
                if ic_series.std() > 0
                else 0.0,
                "win_rate": (ic_series > 0).mean(),
                "ic_positive_count": (ic_series > 0).sum(),
                "ic_negative_count": (ic_series < 0).sum(),
                "n_dates": len(ic_series),
            },
            index=[dim],
        )
    return results


# ─────────────────────────────────────────────
#  Full evaluation
# ─────────────────────────────────────────────


def evaluate_all_dimensions(
    panels: dict,
    rets: pd.DataFrame,
    min_stocks: int = 30,
) -> pd.DataFrame:
    """评估所有 8 个维度的 IC 表现."""
    ic_results = compute_per_date_ic(panels, rets, min_stocks=min_stocks)
    if not ic_results:
        return pd.DataFrame()
    summary = pd.concat(ic_results.values())
    summary["dimension"] = summary.index
    return summary[["dimension", "ic_mean", "ic_std", "ic_ir", "win_rate", "n_dates"]]


# ─────────────────────────────────────────────
#  Cross-regime evaluation
# ─────────────────────────────────────────────


REGIMES: dict[str, dict[str, str]] = {
    "Bull_2024Q1": {
        "label": "牛市 24Q1",
        "start": "2024-02-01",
        "end": "2024-04-30",
    },
    "Crash_2025Jan": {
        "label": "暴跌 2025.01",
        "start": "2025-01-01",
        "end": "2025-03-31",
    },
    "Bear_2026May": {
        "label": "熊市 2026.05",
        "start": "2026-05-15",
        "end": "2026-06-30",
    },
}


def cross_regime_evaluation(
    panels: dict,
    rets: pd.DataFrame,
    regimes: dict[str, dict[str, str]] | None = None,
    min_stocks: int = 30,
) -> pd.DataFrame:
    """分市场状态的维度评估."""
    regimes = regimes or REGIMES
    rows: list[dict] = []

    for regime_id, rcfg in regimes.items():
        start, end = rcfg["start"], rcfg["end"]
        rets_window = rets.loc[start:end]
        ic_results = compute_per_date_ic(panels, rets_window, min_stocks=min_stocks)
        if not ic_results:
            continue
        for dim, df in ic_results.items():
            rows.append(
                {
                    "regime": regime_id,
                    "regime_label": rcfg["label"],
                    "dimension": dim,
                    "ic_mean": df.loc[dim, "ic_mean"],
                    "ic_ir": df.loc[dim, "ic_ir"],
                    "win_rate": df.loc[dim, "win_rate"],
                    "n_dates": df.loc[dim, "n_dates"],
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["regime", "dimension"])


# ─────────────────────────────────────────────
#  Orthogonality
# ─────────────────────────────────────────────


def compute_orthogonality(
    panels: dict,
    dim_names: list[str] | None = None,
    lookback: int = 60,
) -> pd.DataFrame:
    """计算 8 个维度复合得分之间的 Spearman 相关矩阵.

    Returns: correlation matrix (dimension × dimension), averaged over last `lookback` days.
             Returns empty DataFrame if <2 valid dimensions have data.
    """
    dims = dim_names or list(EIGHT_DIMENSIONS.keys())
    scores: dict[str, pd.Series] = {}
    for dim in dims:
        key = f"dim_{dim.lower()}"
        composite = panels.get(key)
        if composite is None or not isinstance(composite, pd.DataFrame):
            continue
        # Cross-sectional median per date
        scores[dim] = composite.iloc[-lookback:].median(axis=1)
    if len(scores) < 2:
        return pd.DataFrame()
    df = pd.DataFrame(scores)
    # Drop dimensions that are entirely NaN (e.g. Growth with no yoy data)
    df = df.dropna(axis=1, how="all")
    # Also drop constant columns (zero variance, e.g. forward-filled from 1 date)
    df = df.loc[:, df.std() > 0]
    # Drop dates where any dimension is NaN (after dropping NaN/constant dims)
    df = df.dropna(how="any")
    if len(df.columns) < 2 or len(df) < 2:
        return pd.DataFrame()
    return df.corr(method="spearman")


# ─────────────────────────────────────────────
#  Report
# ─────────────────────────────────────────────


def format_8d_report(
    ic_summary: pd.DataFrame,
    regime_result: pd.DataFrame | None = None,
    orthogonality: pd.DataFrame | None = None,
    factor_availability: dict[str, int] | None = None,
) -> str:
    """生成 8 维度评估报告的 Markdown 字符串."""
    lines = ["# 8-Dimension Alpha Evaluation Report\n"]

    # ── Overview ──
    lines.append("## 1. Overall IC Performance\n")
    lines.append("| Dimension | IC Mean | IC Std | IC IR | Win Rate | N Dates |")
    lines.append("|-----------|---------|--------|-------|----------|---------|")
    for _, row in ic_summary.iterrows():
        lines.append(
            f"| {row['dimension']:<18} | {row['ic_mean']:>7.4f} | "
            f"{row['ic_std']:>6.4f} | {row['ic_ir']:>6.4f} | "
            f"{row['win_rate']:>7.2%} | {row['n_dates']:>7d} |"
        )

    # Average
    avg_ic = ic_summary["ic_mean"].mean()
    avg_ir = ic_summary["ic_ir"].mean()
    lines.append(
        f"| {'Average':<18} | {avg_ic:>7.4f} | {'':>6} | {avg_ir:>6.4f} | "
        f"{'':>7} | {'':>7} |"
    )

    # ── Regime ──
    if regime_result is not None and len(regime_result) > 0:
        lines.append("\n## 2. Cross-Regime Evaluation\n")
        lines.append(
            "| Regime | Dimension | IC Mean | IC IR | Win Rate | N Dates |"
        )
        lines.append("|--------|-----------|---------|-------|----------|---------|")
        for _, row in regime_result.iterrows():
            lines.append(
                f"| {row['regime_label']:<18} | {row['dimension']:<18} | "
                f"{row['ic_mean']:>7.4f} | {row['ic_ir']:>6.4f} | "
                f"{row['win_rate']:>7.2%} | {row['n_dates']:>7d} |"
            )

    # ── Orthogonality ──
    if orthogonality is not None and isinstance(orthogonality, pd.DataFrame) and len(orthogonality) > 1:
        lines.append("\n## 3. Dimension Orthogonality (Spearman Correlation)\n")
        lines.append("| | " + " | ".join(orthogonality.columns) + " |")
        lines.append("|" + "|".join(["---"] * (len(orthogonality.columns) + 1)) + "|")
        def _safe_fmt(v: float) -> str:
            """Format float, return "  nan  " for NaN."""
            return f"{v:>7.4f}" if not pd.isna(v) else "   nan "
        for idx in orthogonality.index:
            row_vals = [_safe_fmt(orthogonality.loc[idx, c]) for c in orthogonality.columns]
            lines.append(f"| {idx:<10} | {' | '.join(row_vals)} |")

        # Avg absolute correlation (excl. diagonal)
        n = len(orthogonality.columns)
        off_diag = []
        for i, c1 in enumerate(orthogonality.columns):
            for j, c2 in enumerate(orthogonality.columns):
                if i < j:
                    v = orthogonality.loc[c1, c2]
                    if not pd.isna(v) and not np.isnan(v):
                        off_diag.append(abs(v))
        if off_diag:
            lines.append(
                f"\n- **Average absolute off-diagonal correlation**: "
                f"{np.mean(off_diag):.4f}"
            )
            lines.append(
                f"- **Max absolute off-diagonal correlation**: "
                f"{np.max(off_diag):.4f}"
            )

    # ── Factor coverage ──
    lines.append("\n## 4. Factor Coverage\n")
    lines.append(
        "| Dimension | Label | # Factors (Available/Defined) | Description |"
    )
    lines.append("|-----------|-------|------|-------------|")
    for dim, cfg in EIGHT_DIMENSIONS.items():
        avail = factor_availability.get(dim, 0) if factor_availability else 0
        lines.append(
            f"| {dim:<18} | {cfg['label']:<6} | "
            f"{avail:>3d}/{len(cfg['factors']):<4} | {cfg['description']} |"
        )

    return "\n".join(lines)


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────


def evaluate_eight_dimensions(
    panels: dict,
    rets: pd.DataFrame,
    regimes: dict[str, dict[str, str]] | None = None,
    min_stocks: int = 30,
    lookback_ortho: int = 60,
) -> dict:
    """完整的 8 维度评估流程.

    Returns:
        dict with keys:
          - "ic_summary": DataFrame of per-dimension IC stats
          - "regime_result": DataFrame of per-regime IC stats
          - "orthogonality": DataFrame of dimension correlation matrix
          - "report": Markdown report string
    """
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("8-Dimension Alpha Evaluation")
    logger.info("=" * 60)

    # 1. Build composites (if not already present)
    logger.info("[1/4] Building 8-dim composites...")
    panels = add_eight_dim_composites(panels)

    # 2. Evaluate all dimensions
    logger.info("[2/4] Evaluating all dimensions...")
    ic_summary = evaluate_all_dimensions(panels, rets, min_stocks=min_stocks)

    # 3. Cross-regime evaluation
    logger.info("[3/4] Cross-regime evaluation...")
    regime_result = cross_regime_evaluation(panels, rets, regimes, min_stocks=min_stocks)

    # 4. Orthogonality
    logger.info("[4/4] Computing orthogonality...")
    orthogonality = compute_orthogonality(panels, lookback=lookback_ortho)

    # Track factor availability for report
    factor_availability = {}
    for dim_name, dim_cfg in EIGHT_DIMENSIONS.items():
        key = f"dim_{dim_name.lower()}"
        if key in panels:
            factor_availability[dim_name] = sum(
                1 for n in dim_cfg["factors"] if n in panels
            )
    # Format report
    report = format_8d_report(
        ic_summary, regime_result, orthogonality,
        factor_availability=factor_availability,
    )

    elapsed = time.time() - t0
    logger.info(f"8D evaluation complete ({elapsed:.1f}s)")

    # Print summary
    if ic_summary is not None and len(ic_summary) > 0:
        print(f"\n{'='*70}")
        print(f"  8-DIMENSION ALPHA EVALUATION SUMMARY")
        print(f"{'='*70}")
        for _, row in ic_summary.iterrows():
            ic_val = row["ic_mean"] if not pd.isna(row["ic_mean"]) else 0.0
            bar = "■" * max(0, min(50, int(ic_val * 100 + 50)))
            print(
                f"  {row['dimension']:<12} IC={row['ic_mean']:>7.4f}  "
                f"IR={row['ic_ir']:>6.4f}  WR={row['win_rate']:>6.2%}  "
                f"n={int(row['n_dates']):>3d}  {bar}"
            )

    return {
        "ic_summary": ic_summary,
        "regime_result": regime_result,
        "orthogonality": orthogonality,
        "report": report,
    }

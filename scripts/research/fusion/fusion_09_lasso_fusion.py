"""
fusion_09 Lasso 稀疏融合

用 LassoCV 在前 6 个月训练期学因子权重，后续 1 个月用该权重预测。
滚动窗口：训练 6 个月 → 回测 1 个月，逐步滑窗。

因子 (8+1):
  - close_max_div_min_1m (价格范围)
  - emac_5               (动量/均线)
  - gs_ret_std_20        (波动率)
  - gmi                  (日内模式)
  - talib_ad             (成交量)
  - volume_1m            (成交量)
  - pe_ratio             (估值)
  - pb_ratio             (估值)
  - capitalization       (市值)

Baseline: 等权融合
Lasso:    LassoCV 学习稀疏权重

用法:
  uv run python3 scripts/research/fusion/fusion_09_lasso_fusion.py
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler

from analysis_v2.core.factor_cache import FactorCache

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("fusion_09")

FACTOR_NAMES = [
    "close_max_div_min_1m",
    "emac_5",
    "gs_ret_std_20",
    "gmi",
    "talib_ad",
    "volume_1m",
    "pe_ratio",
    "pb_ratio",
    "capitalization",
]

START = "2024-01-01"
END = "2026-06-01"
TRAIN_MONTHS = 6
TEST_MONTHS = 1
ROLLING_STEP = TEST_MONTHS  # 1-month step


def _to_month_start(dt: datetime) -> datetime:
    return dt.replace(day=1)


def _add_months(dt: datetime, n: int) -> datetime:
    month = dt.month - 1 + n
    year = dt.year + month // 12
    month = month % 12 + 1
    return dt.replace(year=year, month=month, day=1)


def _rank_standardize(panel: pd.DataFrame) -> pd.DataFrame:
    """横截面 rank 标准化 → [0,1]. NaN 用 0.5（中性）填充。"""
    ranks = panel.rank(axis=1, pct=True)
    return ranks.fillna(0.5)


def _compute_blended_signal(
    factor_panels: dict[str, pd.DataFrame],
    weights: pd.Series,
) -> pd.DataFrame:
    """加权融合因子得到 date×symbol 合成信号。"""
    blended = None
    for name, panel in factor_panels.items():
        if name not in weights.index or weights[name] == 0:
            continue
        rank = _rank_standardize(panel)
        if blended is None:
            blended = rank * weights[name]
        else:
            blended = blended.add(rank * weights[name], fill_value=0)
    return blended


def _long_short_returns(
    signal_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    quantile: float = 0.2,
) -> pd.Series:
    """根据合成信号分 top/bottom quantile 做多-做空组合日收益。

    Args:
        signal_panel: date×symbol 合成信号
        returns_panel: date×symbol 日收益
        quantile: long/short 分位阈值 (0.2 = top 20% & bottom 20%)
    """
    common_symbols = signal_panel.columns.intersection(returns_panel.columns)
    common_dates = signal_panel.index.intersection(returns_panel.index)
    signal_panel = signal_panel.loc[common_dates, common_symbols]
    returns_panel = returns_panel.loc[common_dates, common_symbols]
    out = []
    for dt in common_dates:
        sig = signal_panel.loc[dt].dropna()
        if len(sig) < 10:
            out.append(np.nan)
            continue
        ret = returns_panel.loc[dt]
        cutoff = int(len(sig) * quantile)
        if cutoff < 2:
            out.append(np.nan)
            continue
        sorted_sig = sig.sort_values()
        long_idx = sorted_sig.index[-cutoff:]
        short_idx = sorted_sig.index[:cutoff]
        long_ret = float(ret[long_idx].mean())
        short_ret = float(ret[short_idx].mean())
        out.append(long_ret - short_ret)
    return pd.Series(out, index=common_dates, name="ls")


def _record_test(
    wi: int,
    ts_s: datetime,
    ts_e: datetime,
    weights: pd.Series,
    factor_names: list[str],
    all_factors: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    baseline_nav: list[pd.Series],
    lasso_nav: list[pd.Series],
    baseline_scores: list[dict],
    lasso_scores: list[dict],
    eval: FactorEval,
) -> None:
    """在一个测试窗口下记录 baseline 和 lasso 的绩效。"""
    test_dates = returns.loc[ts_s:ts_e].index
    if len(test_dates) == 0:
        return

    common_symbols = returns.columns
    for name in factor_names:
        common_symbols = common_symbols.intersection(all_factors[name].columns)

    test_factor_panels = {
        name: all_factors[name].loc[ts_s:ts_e, common_symbols] for name in factor_names
    }

    # Baseline: equal weight
    ew = pd.Series(1.0 / len(factor_names), index=factor_names)
    sig_ew = _compute_blended_signal(test_factor_panels, ew)
    sig_lasso = _compute_blended_signal(test_factor_panels, weights)
    test_returns = returns.loc[ts_s:ts_e, common_symbols]

    blended_ew = _long_short_returns(sig_ew, test_returns)
    blended_lasso = _long_short_returns(sig_lasso, test_returns)

    baseline_nav.append(blended_ew)
    lasso_nav.append(blended_lasso)

    ic_scores = {}
    for name in factor_names:
        panel = test_factor_panels[name]
        ic = eval.ic(panel, test_returns)
        ic_scores[name] = eval.ic_summary(ic)
    baseline_scores.append(ic_scores)

    common_dates_ls = sig_lasso.index.intersection(test_returns.index)
    if len(common_dates_ls) > 5:
        lasso_ic = eval.ic(
            sig_lasso.loc[common_dates_ls],
            test_returns.loc[common_dates_ls],
        )
        lasso_scores.append(eval.ic_summary(lasso_ic))


def _lasso_weights(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int = 42,
) -> tuple[pd.Series, LassoCV]:
    """用 LassoCV 训练得到每个因子的系数（权重）。

    X_train: date×factor, 横截面 rank 标准化
    y_train: date×symbol, 未来 1 日（rank 标准化）
    """
    # Stack into tidy format for sklearn
    n_dates = X_train.index.nlevels
    is_multi = n_dates == 2

    if is_multi:
        # Already multiindex (date, symbol)
        X = X_train.values
        y = y_train.values
    else:
        # Single date — expand
        msg = "Expected MultiIndex (date, symbol)"
        raise ValueError(msg)

    mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[mask], y[mask]
    if len(X) < 100:
        logger.warning("Too few samples (%d) for Lasso training", len(X))
        return pd.Series(1.0 / X_train.shape[1], index=X_train.columns), None

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    lasso = LassoCV(
        alphas=np.logspace(-4, -1, 30),  # 1e-4 ~ 1e-1, gentler regularization
        cv=5,
        max_iter=10000,
        random_state=seed,
        n_jobs=-1,
    )
    lasso.fit(X_scaled, y)
    coef = pd.Series(lasso.coef_, index=X_train.columns)
    coef = coef.clip(lower=0)  # non-negative constraint
    if coef.sum() > 0:
        coef = coef / coef.sum()
    else:
        coef = pd.Series(1.0 / len(coef), index=coef.index)
    return coef, lasso


def main() -> None:
    cache = FactorCache()
    eval = FactorEval()

    date_range = pd.bdate_range(START, END)
    start_dt = pd.to_datetime(START)
    end_dt = pd.to_datetime(END)

    # Load all factor panels
    logger.info("Loading factor panels %s → %s ...", START, END)
    all_factors = {}
    for name in FACTOR_NAMES:
        panel = cache.get(name, START, END)
        if panel is None or panel.empty:
            logger.warning("Factor %s not available, skipping", name)
            continue
        all_factors[name] = panel
    logger.info("Loaded %d factors", len(all_factors))

    # Load returns
    returns = cache.daily_returns(START, END)
    logger.info("Returns shape: %s", returns.shape)

    factor_names = list(all_factors.keys())

    # Rolling windows: train 6 months, test 1 month
    # Start first test window at TRAIN_MONTHS+1 months after START so
    # the training window has enough data.
    windows = []
    cursor = _to_month_start(start_dt) + timedelta(days=32)
    cursor = _to_month_start(cursor)
    # First test month = START + TRAIN_MONTHS months
    first_test = _to_month_start(start_dt + timedelta(days=32 + TRAIN_MONTHS * 31))
    cursor = _to_month_start(first_test)

    while _add_months(cursor, TEST_MONTHS) <= end_dt:
        train_start = _to_month_start(_add_months(cursor, -TRAIN_MONTHS))
        train_end = cursor - timedelta(days=1)
        test_start = cursor
        test_end = _to_month_start(_add_months(cursor, TEST_MONTHS)) - timedelta(days=1)
        windows.append((train_start, train_end, test_start, test_end))
        cursor = _add_months(cursor, ROLLING_STEP)

    logger.info("Total windows: %d", len(windows))

    # Results storage
    lasso_coefs: list[pd.Series] = []
    baseline_nav: list[pd.Series] = []
    lasso_nav: list[pd.Series] = []
    dropped_history: list[list[str]] = []
    baseline_scores: list[dict] = []
    lasso_scores: list[dict] = []
    all_lasso_models = []

    for wi, (tr_s, tr_e, ts_s, ts_e) in enumerate(windows):
        logger.info(
            "Window %d/%d: train %s→%s, test %s→%s",
            wi + 1,
            len(windows),
            tr_s.date(),
            tr_e.date(),
            ts_s.date(),
            ts_e.date(),
        )

        # ── Train ──
        train_dates = returns.loc[tr_s:tr_e].index
        if len(train_dates) < 20:
            logger.warning(
                "  Too few train dates (%d), reserving to fallback", len(train_dates)
            )
            weights = pd.Series(1.0 / len(factor_names), index=factor_names)
            lasso_coefs.append(weights.copy())
            dropped_history.append([])
            all_lasso_models.append(None)
            _record_test(
                wi,
                ts_s,
                ts_e,
                weights,
                factor_names,
                all_factors,
                returns,
                baseline_nav,
                lasso_nav,
                baseline_scores,
                lasso_scores,
                eval,
            )
            continue

        # Find common symbols + dates across all factors for training
        common_symbols = returns.columns
        for name in factor_names:
            common_symbols = common_symbols.intersection(all_factors[name].columns)

        common_dates_train = returns.loc[tr_s:tr_e].index
        for name in factor_names:
            common_dates_train = common_dates_train.intersection(
                all_factors[name].index
            )
        common_dates_train = common_dates_train.sort_values()
        if len(common_dates_train) < 10:
            logger.warning(
                "  Too few common train dates (%d), fallback to equal weight",
                len(common_dates_train),
            )
            weights = pd.Series(1.0 / len(factor_names), index=factor_names)
            lasso_coefs.append(weights.copy())
            dropped_history.append([])
            all_lasso_models.append(None)
            _record_test(
                wi,
                ts_s,
                ts_e,
                weights,
                factor_names,
                all_factors,
                returns,
                baseline_nav,
                lasso_nav,
                baseline_scores,
                lasso_scores,
                eval,
            )
            continue

        X_frames = {}
        for name in factor_names:
            panel = all_factors[name].loc[common_dates_train, common_symbols]
            X_frames[name] = _rank_standardize(panel)

        X_stacked = pd.concat(
            {k: v.stack() for k, v in X_frames.items()},
            axis=1,
        )
        X_stacked.index.names = ["date", "symbol"]
        X_stacked = X_stacked.replace([np.inf, -np.inf], np.nan).fillna(0.5)

        y_train_raw = returns.loc[tr_s:tr_e, common_symbols]
        y_ranked = _rank_standardize(y_train_raw)
        y_stacked = y_ranked.stack()
        common_idx = X_stacked.index.intersection(y_stacked.index)
        X_stacked = X_stacked.loc[common_idx]
        y_stacked = y_stacked.loc[common_idx]

        if len(X_stacked) < 200:
            logger.warning(
                "  Too few train samples (%d), fallback to equal weight", len(X_stacked)
            )
            weights = pd.Series(1.0 / len(factor_names), index=factor_names)
            lasso_coefs.append(weights.copy())
            dropped_history.append([])
            all_lasso_models.append(None)
            _record_test(
                wi,
                ts_s,
                ts_e,
                weights,
                factor_names,
                all_factors,
                returns,
                baseline_nav,
                lasso_nav,
                baseline_scores,
                lasso_scores,
                eval,
            )
            continue

        weights, model = _lasso_weights(X_stacked, y_stacked, seed=wi)
        if model is not None:
            all_lasso_models.append(model)

        lasso_coefs.append(weights.copy())
        dropped = [n for n, w in weights.items() if w < 1e-4]
        dropped_history.append(dropped)
        logger.info("  Lasso weights: %s", weights.round(4).to_dict())
        logger.info("  Dropped factors: %s", dropped or "None")

        _record_test(
            wi,
            ts_s,
            ts_e,
            weights,
            factor_names,
            all_factors,
            returns,
            baseline_nav,
            lasso_nav,
            baseline_scores,
            lasso_scores,
            eval,
        )

    # ── Aggregate results ──
    coef_df = pd.DataFrame(lasso_coefs, columns=factor_names)
    coef_df.index.name = "window"

    # Monthly NAV
    baseline_all = pd.concat(baseline_nav).sort_index()
    lasso_all = pd.concat(lasso_nav).sort_index()
    comp = pd.DataFrame(
        {
            "baseline": baseline_all,
            "lasso": lasso_all,
        }
    ).dropna()
    comp["excess"] = comp["lasso"] - comp["baseline"]

    # Performance summary
    def perf_stats(series: pd.Series) -> dict:
        clean = series.dropna()
        if len(clean) < 10:
            return {"ann_ret": 0, "sharpe": 0, "max_dd": 0}
        ann = float(clean.mean() * 252)
        sharpe = float(ann / (clean.std() * np.sqrt(252))) if clean.std() > 0 else 0
        cum = (1 + clean).cumprod()
        dd = cum / cum.cummax() - 1
        mdd = float(dd.min())
        return {
            "ann_ret": round(ann, 4),
            "sharpe": round(sharpe, 4),
            "max_dd": round(mdd, 4),
        }

    baseline_stat = perf_stats(baseline_all)
    lasso_stat = perf_stats(lasso_all)

    # ── Report ──
    report_lines = []
    report_lines.append("# fusion_09 Lasso 稀疏融合报告\n")
    report_lines.append(f"**数据范围**: {START} → {END}\n")
    report_lines.append(f"**因子**: {', '.join(factor_names)}\n")
    report_lines.append(
        f"**训练窗口**: {TRAIN_MONTHS}个月, **测试窗口**: {TEST_MONTHS}个月\n"
    )
    report_lines.append(f"**滑窗数**: {len(windows)}\n")

    report_lines.append("## 绩效对比\n\n")
    report_lines.append("| 指标 | Baseline (等权) | Lasso 融合 | 差值 |\n")
    report_lines.append("|---|---:|---:|---:|\n")
    for k in ["ann_ret", "sharpe", "max_dd"]:
        b = baseline_stat[k]
        l = lasso_stat[k]
        d = l - b
        report_lines.append(f"| {k} | {b:.4f} | {l:.4f} | {d:+.4f} |\n")

    report_lines.append("\n## 系数统计\n\n")
    report_lines.append(
        f"**平均非零系数**: {coef_df[coef_df > 1e-4].count(axis=1).mean():.1f} / {len(factor_names)}\n"
    )
    report_lines.append("**被剔除(系数=0)次数**:\n\n")
    report_lines.append("| 因子 | 剔除次数/总窗口 | 平均系数 |\n")
    report_lines.append("|---|---:|---:|\n")
    for name in factor_names:
        drop_cnt = sum(name in d for d in dropped_history)
        avg_coef = float(coef_df[name].mean())
        report_lines.append(
            f"| {name} | {drop_cnt}/{len(windows)} | {avg_coef:.4f} |\n"
        )

    report_lines.append("\n## 最后 5 个滑窗的 Lasso 系数\n\n")
    report_lines.append("| window | " + " | ".join(factor_names) + " |\n")
    report_lines.append("|" + "---|" * (len(factor_names) + 1) + "\n")
    for i in range(max(0, len(coef_df) - 5), len(coef_df)):
        row = coef_df.iloc[i]
        values = [f"{row[n]:.3f}" for n in factor_names]
        report_lines.append(f"| {i} | " + " | ".join(values) + " |\n")

    report_lines.append("\n## 高剔除率因子\n\n")
    for name in factor_names:
        drop_cnt = sum(name in d for d in dropped_history)
        if drop_cnt / len(windows) > 0.5:
            report_lines.append(
                f"- **{name}**: {drop_cnt}/{len(windows)} 次被剔除 ({(drop_cnt / len(windows) * 100):.0f}%)\n"
            )

    report_lines.append("\n### Lasso alpha 选择\n\n")
    lasso_models_valid = [m for m in all_lasso_models if m is not None]
    if lasso_models_valid:
        alphas = [m.alpha_ for m in lasso_models_valid]
        report_lines.append(
            f"LassoCV 选择的 alpha 范围: {min(alphas):.4f} ~ {max(alphas):.4f}\n"
        )
        report_lines.append(f"平均 alpha: {np.mean(alphas):.4f}\n")

    report_text = "".join(report_lines)
    print(report_text)

    # ── Save ──
    out_dir = Path("data_cache") / "temp" / "research" / "fusion" / "fusion_09_lasso"
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "method": "Lasso 稀疏融合",
        "factors": factor_names,
        "train_months": TRAIN_MONTHS,
        "test_months": TEST_MONTHS,
        "n_windows": len(windows),
        "baseline": baseline_stat,
        "lasso": lasso_stat,
        "coef_summary": {
            name: {
                "mean": float(coef_df[name].mean()),
                "std": float(coef_df[name].std()),
                "drop_count": int(sum(name in d for d in dropped_history)),
                "drop_pct": round(
                    sum(name in d for d in dropped_history) / len(windows), 3
                ),
            }
            for name in factor_names
        },
    }

    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False)
    )
    (out_dir / "report.md").write_text(report_text)
    coef_df.to_parquet(out_dir / "lasso_coefs.parquet")
    comp.to_parquet(out_dir / "nav_comparison.parquet")

    logger.info("Results saved to %s", out_dir)
    logger.info("Baseline: %s", baseline_stat)
    logger.info("Lasso:    %s", lasso_stat)


if __name__ == "__main__":
    main()

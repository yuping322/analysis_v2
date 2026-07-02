"""对比 v2 基线、时序特征、LambdaRank 的预测效果。

实验设计
--------
- 数据：data_cache/ml_data/factors_weekly（周频因子）
- 基线：L3 等权 rank + L4 ridge，无 L5
- +Temporal+Regression：加入 5 个时序特征，L5 LightGBM 拟合残差（MSE）
- +Temporal+LambdaRank：加入 5 个时序特征，L5 LightGBM 拟合残差（lambdarank）
- 验证：完整 walk-forward OOF

输出指标
--------
- OOF mean rank IC / ICIR / IC 正收益占比
- Decile spread（top10% - bottom10%）
- Top-50 等权组合：年化收益 / Sharpe / max drawdown / 平均换手

使用方法
--------
    cd /Users/fengzhi/Downloads/git2/analysis_v2
    python scripts/debug/compare_v2_temporal_lambdarank.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.ml.v2.data.pit_panel import build_pit_panel
from analysis_v2.evaluation.statistics.family_map import ALL_FACTORS, FAMILY_MAP
from analysis_v2.ml.v2.portfolio.optimizer import TopNEqualWeightOptimizer
from analysis_v2.ml.v2.preprocessing.factor_preprocessor import (
    add_temporal_features,
    impute_factors,
    standardize_factors,
    winsorize_cross_section,
)
from analysis_v2.ml.v2.synthesis.cross_family import CrossFamilyModel
from analysis_v2.ml.v2.synthesis.intra_family import equal_rank_score
from analysis_v2.ml.v2.synthesis.residual_overlay import ResidualGBDTOverlay

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

WEEKLY_DIR = PROJECT_ROOT / "data_cache" / "ml_data" / "factors_weekly"
OUTPUT_DIR = PROJECT_ROOT / "output" / "debug" / "v2_temporal_lambdarank"

TEMPORAL_SUFFIXES = ["ma4", "ma13", "slope4", "slope13", "zscore"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_raw_data() -> pd.DataFrame:
    """Load weekly factor panel and apply tradable mask."""
    logger.info("[L0] Loading weekly factor panel from %s", WEEKLY_DIR)
    panel = build_pit_panel(WEEKLY_DIR)
    df = panel.df
    tradable_mask = panel.tradable_mask
    logger.info("[L0] Loaded: %s", panel)

    # Exclude final holdout (last ~104 weeks or 20%)
    dates = sorted(df["date"].unique())
    n_holdout = min(104, len(dates) // 5)
    if len(dates) > n_holdout + 10:
        research_dates = dates[:-n_holdout]
        df = df[df["date"].isin(research_dates)].copy()
        tradable_mask = tradable_mask.loc[df.index]
        logger.info(
            "[L0] Research data: %d dates (excluded last %d weeks as holdout)",
            len(research_dates),
            n_holdout,
        )

    if not tradable_mask.empty:
        tradable_mask = tradable_mask.reindex(df.index, fill_value=False)
        df = df.loc[tradable_mask].copy()
        logger.info("[L0] After tradable mask: %d rows", len(df))

    return df


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


def _extend_family_map(
    family_map: dict[str, list[str]],
    suffixes: list[str],
    available_cols: pd.Index,
) -> dict[str, list[str]]:
    """将每个因子的时序变体归到同一家族。"""
    extended: dict[str, list[str]] = {}
    for family, factors in family_map.items():
        extended_factors: list[str] = []
        for f in factors:
            if f in available_cols:
                extended_factors.append(f)
            for suffix in suffixes:
                ext_col = f"{f}_{suffix}"
                if ext_col in available_cols:
                    extended_factors.append(ext_col)
        if extended_factors:
            extended[family] = extended_factors
    return extended


def preprocess(
    df: pd.DataFrame,
    use_temporal: bool = False,
) -> tuple[pd.DataFrame, dict[str, list[str]], list[str], pd.Series, pd.DataFrame]:
    """Run L1 preprocessing and return standardized panel + feature matrix."""
    all_factor_cols = [c for c in ALL_FACTORS if c in df.columns]
    logger.info(
        "[L1] Preprocessing: use_temporal=%s, base factors=%d",
        use_temporal,
        len(all_factor_cols),
    )

    df_winsor = winsorize_cross_section(df, all_factor_cols)
    df_imputed, _ = impute_factors(df_winsor, all_factor_cols)

    if use_temporal:
        df_imputed, temporal_cols = add_temporal_features(
            df_imputed, all_factor_cols, TEMPORAL_SUFFIXES
        )
        factor_cols = all_factor_cols + temporal_cols
        family_map = _extend_family_map(FAMILY_MAP, TEMPORAL_SUFFIXES, df_imputed.columns)
        logger.info(
            "[L1] Temporal features added: %d new cols (total %d)",
            len(temporal_cols),
            len(factor_cols),
        )
    else:
        factor_cols = all_factor_cols
        family_map = {
            family: [f for f in factors if f in df_imputed.columns]
            for family, factors in FAMILY_MAP.items()
        }
        family_map = {k: v for k, v in family_map.items() if v}

    df_rank, _ = standardize_factors(df_imputed, factor_cols)

    idx = df_rank.set_index(["date", "stock_id"]).index
    y = df_rank.set_index(["date", "stock_id"])["pchg"]
    X = df_rank.set_index(["date", "stock_id"])[factor_cols]

    # Ensure consistent index
    common = idx.intersection(y.index).intersection(X.index)
    y = y.loc[common]
    X = X.loc[common]

    logger.info("[L1] Done: %d rows, %d factors", len(df_rank), len(factor_cols))
    return df_rank, family_map, factor_cols, y, X


# ---------------------------------------------------------------------------
# Family scores (L3)
# ---------------------------------------------------------------------------


def build_family_scores(
    df_rank: pd.DataFrame,
    family_map: dict[str, list[str]],
) -> pd.DataFrame:
    """L3: equal-rank family scores."""
    logger.info("[L3] Building family scores for %d families", len(family_map))
    family_scores: dict[str, pd.Series] = {}
    for family_name, family_factors in family_map.items():
        if not family_factors:
            continue
        score = equal_rank_score(df_rank, family_factors)
        family_scores[family_name] = score
    S = pd.DataFrame(family_scores)
    logger.info("[L3] Family score matrix: %s", S.shape)
    return S


# ---------------------------------------------------------------------------
# Walk-forward synthesis (L4 +/- L5)
# ---------------------------------------------------------------------------


def walk_forward_synthesis(
    S: pd.DataFrame,
    y: pd.Series,
    X: pd.DataFrame | None = None,
    l5_enabled: bool = False,
    l5_objective: str = "regression",
    l5_eta: float = 0.10,
    min_train: int = 200,
    test_block: int | None = None,
    step: int | None = None,
    embargo: int = 1,
) -> tuple[pd.Series, int]:
    """Walk-forward OOF synthesis."""
    all_dates = sorted(S.index.get_level_values("date").unique())
    n_dates = len(all_dates)

    # Adapt to data size
    min_train = min(min_train, int(n_dates * 0.6))
    if test_block is None:
        test_block = max(10, int(n_dates * 0.05))
    if step is None:
        step = max(4, test_block // 3)

    logger.info(
        "[WF] Walk-forward: n_dates=%d, min_train=%d, test_block=%d, step=%d, embargo=%d",
        n_dates,
        min_train,
        test_block,
        step,
        embargo,
    )

    oof_alpha: dict[tuple, float] = {}
    train_end = min_train - 1
    n_folds = 0

    while True:
        test_start = train_end + embargo + 1
        test_end = test_start + test_block - 1
        if test_end >= n_dates:
            break

        train_dates = all_dates[: train_end + 1]
        test_dates = all_dates[test_start : test_end + 1]

        train_mask = S.index.get_level_values("date").isin(train_dates)
        test_mask = S.index.get_level_values("date").isin(test_dates)

        S_train = S[train_mask]
        S_test = S[test_mask]
        y_train = y[y.index.isin(S_train.index)]

        if len(S_train) < 50 or len(S_test) < 5:
            train_end += step
            continue

        try:
            # L4: cross-family ridge
            l4_model = CrossFamilyModel()
            l4_model.fit(S_train, y_train, best_alpha=1.0, best_l1_ratio=0.0)
            alpha_linear_test = l4_model.predict(S_test)

            if l5_enabled:
                if X is None:
                    raise ValueError("X must be provided when l5_enabled=True")
                X_train = X[X.index.get_level_values("date").isin(train_dates)]
                X_test = X[X.index.get_level_values("date").isin(test_dates)]

                # In-sample L4 predictions on train for residual target
                alpha_linear_train = l4_model.predict(S_train)

                l5 = ResidualGBDTOverlay(
                    eta=l5_eta, enabled=True, objective=l5_objective
                )
                l5.fit(X_train, alpha_linear_train, y_train)
                alpha_test = l5.predict(X_test, alpha_linear_test)
            else:
                alpha_test = alpha_linear_test

            for key, val in alpha_test.items():
                if key not in oof_alpha:
                    oof_alpha[key] = float(val)
            n_folds += 1

            logger.info(
                "[WF] Fold %d: train=%s~%s, test=%s~%s, preds=%d",
                n_folds,
                train_dates[0],
                train_dates[-1],
                test_dates[0],
                test_dates[-1],
                len(alpha_test),
            )

        except Exception as e:
            logger.warning("[WF] Fold failed: %s", e)

        train_end += step

    if not oof_alpha:
        return pd.Series(dtype=float), 0

    keys = list(oof_alpha.keys())
    vals = list(oof_alpha.values())
    idx = pd.MultiIndex.from_tuples(keys, names=["date", "stock_id"])
    return pd.Series(vals, index=idx, name="oof_alpha"), n_folds


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def compute_ic_metrics(alpha: pd.Series, y: pd.Series) -> dict[str, float]:
    """OOF rank IC, ICIR, IC positive ratio, decile spread."""
    if alpha.empty:
        return {
            "mean_ic": float("nan"),
            "icir": float("nan"),
            "ic_positive_pct": float("nan"),
            "decile_spread": float("nan"),
            "n_dates": 0,
        }

    common = alpha.index.intersection(y.index)
    a = alpha.loc[common].dropna()
    l = y.loc[common].dropna()
    common2 = a.index.intersection(l.index)

    if len(common2) == 0:
        return {
            "mean_ic": float("nan"),
            "icir": float("nan"),
            "ic_positive_pct": float("nan"),
            "decile_spread": float("nan"),
            "n_dates": 0,
        }

    dates = common2.get_level_values("date").unique()
    ic_list: list[float] = []
    spreads: list[float] = []

    for date in dates:
        try:
            a_d = a.xs(date, level="date")
            l_d = l.xs(date, level="date")
            both = a_d.index.intersection(l_d.index)
            if len(both) < 5:
                continue

            a_v = a_d.loc[both]
            l_v = l_d.loc[both]

            corr, _ = stats.spearmanr(a_v, l_v)
            if np.isfinite(corr):
                ic_list.append(float(corr))

            # Decile spread: top 10% - bottom 10%
            if len(a_v) >= 20:
                top_q = a_v.quantile(0.9)
                bot_q = a_v.quantile(0.1)
                top_ret = l_v[a_v >= top_q].mean()
                bot_ret = l_v[a_v <= bot_q].mean()
                if np.isfinite(top_ret) and np.isfinite(bot_ret):
                    spreads.append(float(top_ret - bot_ret))
        except Exception:
            continue

    ic_series = pd.Series(ic_list)
    mean_ic = float(ic_series.mean()) if len(ic_series) > 0 else float("nan")
    icir = (
        float(mean_ic / ic_series.std())
        if len(ic_series) > 1 and ic_series.std() > 0
        else float("nan")
    )
    ic_pos = float((ic_series > 0).mean()) if len(ic_series) > 0 else float("nan")
    decile_spread = float(np.mean(spreads)) if spreads else float("nan")

    return {
        "mean_ic": mean_ic,
        "icir": icir,
        "ic_positive_pct": ic_pos,
        "decile_spread": decile_spread,
        "n_dates": len(ic_series),
    }


def compute_portfolio_metrics(
    alpha: pd.Series,
    y: pd.Series,
    n_stocks: int = 50,
    max_single_weight: float = 0.03,
    max_turnover: float = 0.30,
) -> dict[str, float]:
    """Top-N equal-weight portfolio backtest metrics."""
    if alpha.empty:
        return {
            "ann_return": float("nan"),
            "sharpe": float("nan"),
            "max_drawdown": float("nan"),
            "avg_turnover": float("nan"),
        }

    optimizer = TopNEqualWeightOptimizer(
        n_stocks=n_stocks,
        max_single_weight=max_single_weight,
        max_turnover=max_turnover,
    )

    dates = alpha.index.get_level_values("date").unique()
    records: list[dict] = []
    prev_weights: pd.Series | None = None

    for date in sorted(dates):
        try:
            a_d = alpha.xs(date, level="date")
            y_d = y.xs(date, level="date")
        except KeyError:
            continue

        # Tradable: stocks with valid return
        tradable = y_d.notna() & np.isfinite(y_d)
        if tradable.sum() < n_stocks:
            continue

        weights = optimizer.optimize(a_d, tradable, prev_weights=prev_weights)
        port_ret = float((weights * y_d.reindex(weights.index).fillna(0)).sum())
        turnover = (
            0.0
            if prev_weights is None
            else optimizer.compute_turnover(weights, prev_weights)
        )

        records.append({"date": date, "ret": port_ret, "turnover": turnover})
        prev_weights = weights

    if not records:
        return {
            "ann_return": float("nan"),
            "sharpe": float("nan"),
            "max_drawdown": float("nan"),
            "avg_turnover": float("nan"),
        }

    ret_df = pd.DataFrame(records).set_index("date")
    rets = ret_df["ret"]

    ann_ret = float(rets.mean() * 52)
    ann_vol = float(rets.std() * np.sqrt(52))
    sharpe = float(ann_ret / ann_vol) if ann_vol > 0 else float("nan")

    cum = (1 + rets).cumprod()
    running_max = cum.expanding().max()
    dd = (cum - running_max) / running_max
    max_dd = float(dd.min())

    avg_turnover = float(ret_df["turnover"].mean())

    return {
        "ann_return": ann_ret,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "avg_turnover": avg_turnover,
    }


def compute_all_metrics(alpha: pd.Series, y: pd.Series) -> dict[str, float]:
    """Combine IC and portfolio metrics."""
    ic_metrics = compute_ic_metrics(alpha, y)
    port_metrics = compute_portfolio_metrics(alpha, y)
    return {**ic_metrics, **port_metrics}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_single_experiment(
    name: str,
    S: pd.DataFrame,
    y: pd.Series,
    X: pd.DataFrame | None = None,
    l5_enabled: bool = False,
    l5_objective: str = "regression",
    l5_eta: float = 0.10,
) -> dict:
    """Run one walk-forward experiment and return metrics."""
    logger.info("=" * 70)
    logger.info("Running experiment: %s", name)
    logger.info("=" * 70)

    alpha, n_folds = walk_forward_synthesis(
        S,
        y,
        X=X,
        l5_enabled=l5_enabled,
        l5_objective=l5_objective,
        l5_eta=l5_eta,
    )
    logger.info("[%s] OOF predictions: %d, folds: %d", name, len(alpha), n_folds)

    metrics = compute_all_metrics(alpha, y)
    metrics["name"] = name
    metrics["n_folds"] = n_folds
    metrics["n_predictions"] = len(alpha)

    logger.info("[%s] Metrics: %s", name, metrics)
    return metrics


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cache_dir = OUTPUT_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_files = {
        "S_base": cache_dir / "S_base.parquet",
        "S_temp": cache_dir / "S_temp.parquet",
        "y_base": cache_dir / "y_base.parquet",
        "y_temp": cache_dir / "y_temp.parquet",
        "X_temp": cache_dir / "X_temp.parquet",
    }

    if all(p.exists() for p in cache_files.values()):
        logger.info("Loading cached preprocessed data...")
        S_base = pd.read_parquet(cache_files["S_base"])
        S_temp = pd.read_parquet(cache_files["S_temp"])
        y_base = pd.read_parquet(cache_files["y_base"]).squeeze()
        y_temp = pd.read_parquet(cache_files["y_temp"]).squeeze()
        X_temp = pd.read_parquet(cache_files["X_temp"])
    else:
        df_raw = load_raw_data()

        logger.info("Preprocessing baseline...")
        df_rank_base, family_map_base, _, y_base, _ = preprocess(df_raw, use_temporal=False)
        S_base = build_family_scores(df_rank_base, family_map_base)

        logger.info("Preprocessing temporal variant...")
        df_rank_temp, family_map_temp, _, y_temp, X_temp = preprocess(df_raw, use_temporal=True)
        S_temp = build_family_scores(df_rank_temp, family_map_temp)

        # Cache for future runs
        S_base.to_parquet(cache_files["S_base"])
        S_temp.to_parquet(cache_files["S_temp"])
        y_base.to_frame().to_parquet(cache_files["y_base"])
        y_temp.to_frame().to_parquet(cache_files["y_temp"])
        X_temp.to_parquet(cache_files["X_temp"])
        logger.info("Preprocessed data cached to %s", cache_dir)

    results: list[dict] = []

    # Baseline
    results.append(
        run_single_experiment(
            "Baseline (L4 only)",
            S_base,
            y_base,
        )
    )

    # Temporal + Regression
    results.append(
        run_single_experiment(
            "+Temporal+Regression",
            S_temp,
            y_temp,
            X=X_temp,
            l5_enabled=True,
            l5_objective="regression",
            l5_eta=0.10,
        )
    )

    # Temporal + LambdaRank
    results.append(
        run_single_experiment(
            "+Temporal+LambdaRank",
            S_temp,
            y_temp,
            X=X_temp,
            l5_enabled=True,
            l5_objective="lambdarank",
            l5_eta=0.10,
        )
    )

    # Summary table
    logger.info("=" * 70)
    logger.info("SUMMARY")
    logger.info("=" * 70)
    summary = pd.DataFrame(results)
    cols = [
        "name",
        "n_folds",
        "n_predictions",
        "mean_ic",
        "icir",
        "ic_positive_pct",
        "decile_spread",
        "ann_return",
        "sharpe",
        "max_drawdown",
        "avg_turnover",
    ]
    print(summary[[c for c in cols if c in summary.columns]].to_string(index=False))

    # Save results
    summary_path = OUTPUT_DIR / "comparison_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    logger.info("Summary saved to %s", summary_path)


if __name__ == "__main__":
    main()

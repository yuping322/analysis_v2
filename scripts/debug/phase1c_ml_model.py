"""
Phase 1c: ML 模型增强 — 市场特征 + 原始收益标签 + 状态交互

对比 3 个模型：
A) Ridge + 原始收益标签 + 仅股票因子（基线）
B) Ridge + 原始收益标签 + 股票因子 + 市场特征 + 状态交互（本文）
C) Ridge + rank标准收益标签（v3 复制，验证方向预测为0）

评价：每日截面 IC + 方向预测准确率 + 状态依赖表现
"""

from __future__ import annotations
import logging, warnings, time
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("phase1c")

OUT_DIR = Path("data_cache/temp/research/phase1c")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PANEL_CACHE = Path("data_cache/temp/research/phase1_e1/factor_panel.parquet")
REGIME_CSV = Path("data_cache/temp/research/phase0_q3/csi300_regime_data.csv")

FACTOR_COLS = [
    "ROC6","ROC12","ROC60","ROC120","Price1M","Price3M","Price1Y",
    "BIAS10","BIAS60",
    "VOL5","VOL10","VOL20","VSTD10","VSTD20","ATR6","ATR14",
    "TVMA6","DAVOL5","DAVOL10","DAVOL20",
    "fifty_two_week_close_rank",
    "cfo_to_ev","eps_ttm","roe_ttm",
    "money_flow_20","MFI14",
    "MAC5","MAC10","MAC20","MAC60",
]

MARKET_FEATURES = ["ret_20d", "vol_20d", "ret_5d", "vol_5d", "atr_ratio", "price_position"]


def prepare_features() -> pd.DataFrame:
    """Load panel + market features → fully featured DataFrame."""
    t0 = time.time()

    # Stock-level factors
    panel = pd.read_parquet(PANEL_CACHE)
    panel = panel.sort_values(["instrument", "trade_date"])

    # 3d forward returns
    panel["close_fwd_3d"] = panel.groupby("instrument")["close"].shift(-3)
    panel["ret_3d"] = panel["close_fwd_3d"] / panel["close"] - 1
    panel = panel.dropna(subset=["ret_3d"])
    panel["ret_3d_clipped"] = panel["ret_3d"].clip(-0.15, 0.15)  # outlier clip
    panel["ret_3d_rank"] = panel.groupby("trade_date")["ret_3d"].rank(pct=True) * 2 - 1  # v3 style rank

    # Market features from CSI 300
    market = pd.read_csv(REGIME_CSV, parse_dates=["date"])
    market = market[MARKET_FEATURES + ["date", "regime"]].dropna()
    market["regime_group"] = market["regime"].apply(
        lambda r: "TRENDING" if r in ("TRENDING_UP", "TRENDING_DOWN") else r
    )

    # One-hot regime dummies
    for s in ["QUIET", "HIGH_VOL", "TRENDING"]:
        market[f"regime_{s}"] = (market["regime_group"] == s).astype(float)

    panel["date"] = pd.to_datetime(panel["trade_date"])
    merged = panel.merge(market, on="date", how="inner")

    logger.info("Features prepared: %d rows in %.1fs", len(merged), time.time() - t0)
    return merged


def build_model_data(df: pd.DataFrame, use_market: bool = True, target: str = "ret_3d_clipped"):
    """Build feature matrix X and target y.

    Args:
        use_market: If True, include market features + regime interactions
        target: 'ret_3d_clipped' (raw) or 'ret_3d_rank' (v3 rank)
    """
    features = list(FACTOR_COLS)  # always include stock-level factors

    if use_market:
        features += MARKET_FEATURES
        for s in ["QUIET", "HIGH_VOL", "TRENDING"]:
            features.append(f"regime_{s}")
            # Interactions: each factor × regime
            for f in FACTOR_COLS:
                features.append(f"interact_{f}_x_{s}")

    # Build X with available columns
    available = [c for c in features if c in df.columns]
    logger.debug("Features: %d/%d available", len(available), len(features))

    # Pre-compute interaction features if needed
    X_list = [df[[c for c in available if c in FACTOR_COLS or c in MARKET_FEATURES or c.startswith("regime_")]]]
    if "interact_" in str(available):
        X_list.append(
            pd.concat([
                df[f] * df[f"regime_{s}"]
                for f in FACTOR_COLS
                for s in ["QUIET", "HIGH_VOL", "TRENDING"]
                if f"interact_{f}_x_{s}" in available
            ], axis=1)
        )
    X = pd.concat(X_list, axis=1) if len(X_list) > 1 else X_list[0]
    y = df[target].values

    # Drop any remaining NaN rows
    mask = ~np.isnan(y) & ~X.isna().any(axis=1).values
    return X[mask], y[mask], df[mask]


def evaluate_predictions(pred_df: pd.DataFrame) -> dict:
    """Compute daily IC, direction correlation, and regime-conditioned metrics."""
    daily_ics = {}
    daily_ic_list = []
    direction_correct = []

    for date, grp in pred_df.groupby("trade_date"):
        if len(grp) < 30:
            continue
        pred_rank = grp["pred"].rank()
        actual_rank = grp["actual"].rank()
        ic = pred_rank.corr(actual_rank)
        daily_ics[date] = ic
        daily_ic_list.append(ic)

        # Direction: mean prediction vs mean actual
        dir_correct = 1 if (grp["pred"].mean() > 0) == (grp["actual"].mean() > 0) else 0
        direction_correct.append(dir_correct)

    # Aggregate
    result = {
        "n_days": len(daily_ic_list),
        "ic_mean": np.mean(daily_ic_list) if daily_ic_list else 0,
        "ic_std": np.std(daily_ic_list) if daily_ic_list else 0,
        "ic_ir": np.mean(daily_ic_list) / max(np.std(daily_ic_list), 1e-6) if daily_ic_list else 0,
        "dir_accuracy": np.mean(direction_correct) if direction_correct else 0,
        "direction_n_days": len(direction_correct),
    }

    # Regime-conditioned IC
    regime_ics = {}
    for regime in ["QUIET", "HIGH_VOL", "TRENDING"]:
        sub = pred_df[pred_df["regime_group"] == regime]
        if len(sub) < 30:
            continue
        regime_ics[regime] = {}
        for date, grp in sub.groupby("trade_date"):
            if len(grp) < 10:
                continue
            ic = grp["pred"].rank().corr(grp["actual"].rank())
            regime_ics[regime][date] = ic

        ics = list(regime_ics[regime].values())
        if ics:
            result[f"ic_{regime}_mean"] = np.mean(ics)
            result[f"ic_{regime}_std"] = np.std(ics)
            result[f"ic_{regime}_ir"] = np.mean(ics) / max(np.std(ics), 1e-6)
            result[f"ic_{regime}_n"] = len(ics)

    return result


def walkforward_ridge(df: pd.DataFrame,
                      train_cut: str = "2025-01-01",
                      test_cut: str = "2025-07-01",
                      use_market: bool = True,
                      target: str = "ret_3d_clipped",
                      label: str = "Model") -> tuple[pd.DataFrame, dict]:
    """Simple 2-fold walk-forward Ridge."""
    all_preds = []

    # Fold 1: train 2024 → test 2025H1
    t0 = time.time()
    train1 = df[df["date"] < train_cut]
    test1 = df[(df["date"] >= train_cut) & (df["date"] < test_cut)]

    if len(train1) > 100 and len(test1) > 100:
        X_tr, y_tr, _ = build_model_data(train1, use_market, target)
        X_te, y_te, te_fold = build_model_data(test1, use_market, target)

        model = Ridge(alpha=1.0, random_state=42)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)

        fold1 = te_fold.copy()
        fold1["pred"] = preds
        fold1["actual"] = y_te
        fold1["fold"] = "Fold1_2025H1"
        all_preds.append(fold1)
        logger.info("Fold 1 (train≤%s, test %s-%s): %d test samples in %.1fs",
                    train_cut, train_cut, test_cut, len(fold1), time.time() - t0)
    r1 = evaluate_predictions(fold1) if 'fold1' in dir() and len(fold1) > 0 else {}

    # Fold 2: train ≤2025 → test 2025H2-2026
    t0 = time.time()
    train2 = df[df["date"] < test_cut]
    test2 = df[df["date"] >= test_cut]

    if len(train2) > 100 and len(test2) > 100:
        X_tr, y_tr, _ = build_model_data(train2, use_market, target)
        X_te, y_te, te_fold2 = build_model_data(test2, use_market, target)

        model = Ridge(alpha=1.0, random_state=42)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)

        fold2 = te_fold2.copy()
        fold2["pred"] = preds
        fold2["actual"] = y_te
        fold2["fold"] = "Fold2_2025H2_2026"
        all_preds.append(fold2)
        logger.info("Fold 2 (train≤%s, test ≥%s): %d test samples in %.1fs",
                    test_cut, test_cut, len(fold2), time.time() - t0)
    r2 = evaluate_predictions(fold2) if len(fold2) > 0 else {}

    combined = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    r_combined = evaluate_predictions(combined) if len(combined) > 0 else {}

    return combined, {"fold1": r1, "fold2": r2, "combined": r_combined, "label": label}


def main():
    # 1. Prepare features
    df = prepare_features()
    logger.info("Date range: %s to %s", df["date"].min(), df["date"].max())
    logger.info("Stocks: %d, Days: %d, Regime split: %s",
                df["instrument"].nunique(), df["date"].nunique(),
                df["regime_group"].value_counts().to_dict())

    cut1 = "2025-01-01"
    cut2 = "2025-07-01"

    # 2. Run 3 model comparisons
    models = [
        ("A_Raw_OnlyFactors", False, "ret_3d_clipped"),
        ("B_Raw_MarketAndInteract", True, "ret_3d_clipped"),
        ("C_Rank_OnlyFactors", False, "ret_3d_rank"),
    ]

    all_results = {}
    all_combined = {}
    for label, use_market, target in models:
        logger.info("\n" + "=" * 60)
        logger.info("Model: %s", label)
        logger.info("=" * 60)
        combined, results = walkforward_ridge(df, cut1, cut2, use_market, target, label)
        all_results[label] = results
        all_combined[label] = combined

        cr = results["combined"]
        logger.info(
            "  Combined: IC=%.4f, ICIR=%.3f, DirAcc=%.1f%% (N=%d)",
            cr.get("ic_mean", 0), cr.get("ic_ir", 0),
            cr.get("dir_accuracy", 0) * 100, cr.get("n_days", 0)
        )
        for r in ["QUIET", "HIGH_VOL", "TRENDING"]:
            key = f"ic_{r}_mean"
            if key in cr:
                logger.info("  %s: IC=%.4f (N=%d)", r, cr[key], cr.get(f"ic_{r}_n", 0))

    # 3. Save results
    summary_rows = []
    for label, result in all_results.items():
        row = {"model": label}
        for suffix in ["ic_mean", "ic_ir", "dir_accuracy", "n_days", "direction_n_days"]:
            row[suffix] = result["combined"].get(suffix, 0)
        for r in ["QUIET", "HIGH_VOL", "TRENDING"]:
            ic_key = f"ic_{r}_mean"
            row[ic_key] = result["combined"].get(ic_key, 0)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)

    # 4. Report
    lines = [
        "# Phase 1c: ML 模型增强报告",
        "",
        f"**时间**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        f"**因子数**: {len(FACTOR_COLS)} 个股票因子 + 6 个市场特征 + 90 个交互项",
        f"**模型**: Ridge(α=1.0)",
        f"**训练/测试**: Walk-forward 2 折（1) 2024→2025H1, 2) ≤2025H1→2025H2-2026）",
        "",
        "---",
        "",
        "## 模型对比",
        "",
        "| 模型 | 说明 | 标签 | 市场特征 | 交互项 |",
        "|------|------|------|---------|-------|",
        "| A | 基线 | 原始收益 | ❌ | ❌ |",
        "| B | 本文 | 原始收益 | ✅ | ✅ |",
        "| C | v3 复制 | rank标准化 | ❌ | ❌ |",
        "",
        "## 结果",
        "",
        "| 模型 | IC | ICIR | 方向准确率 | N天 |",
        "|------|-----|------|-----------|-----|",
    ]
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['model']:<25s} | {r['ic_mean']:+7.4f} | {r['ic_ir']:+7.3f} | "
            f"{r['dir_accuracy']*100:>5.1f}% | {r['n_days']:>4d} |"
        )

    lines += [
        "",
        "### 状态条件 IC",
        "",
        "| 模型 | QUIET IC | HV IC | TRENDING IC |",
        "|------|---------|-------|-------------|",
    ]
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['model']:<25s} | {r.get('ic_QUIET_mean', 0):+7.4f} | "
            f"{r.get('ic_HIGH_VOL_mean', 0):+7.4f} | {r.get('ic_TRENDING_mean', 0):+7.4f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 关键发现",
        "",
    ]

    # Key findings from the comparison
    model_b = all_results.get("B_Raw_MarketAndInteract", {}).get("combined", {})
    model_c = all_results.get("C_Rank_OnlyFactors", {}).get("combined", {})

    b_dir = model_b.get("dir_accuracy", 0)
    c_dir = model_c.get("dir_accuracy", 0)
    b_ic = model_b.get("ic_mean", 0)
    c_ic = model_c.get("ic_mean", 0)

    lines.append(f"- **B vs C（市场特征 vs rank标签）**: Direction={b_dir:.1%} vs {c_dir:.1%}")
    lines.append(f"- **B vs C（IC对比）**: {b_ic:+.4f} vs {c_ic:+.4f}")
    lines.append(f"- **B vs A（市场特征效果）**: Direction={b_dir:.1%} vs {all_results.get('A_Raw_OnlyFactors',{}).get('combined',{}).get('dir_accuracy',0):.1%}")
    lines.append("")

    # 与手动策略比较
    lines.append("### 与手动策略（Phase 1b）的比较")
    lines.append("")
    lines.append("Phase 1b 手动状态权重策略 Sharpe=2.39，ML 模型侧重方向预测（IC为主）。")
    lines.append("ML 的优势是自动学习特征交互和非线性关系，劣势是对 555 天数据可能过拟合。")
    lines.append("")

    report = "\n".join(lines)
    with open(OUT_DIR / "report.md", "w") as f:
        f.write(report)

    logger.info("\n%s", report)
    logger.info("Results saved to %s", OUT_DIR)

    return all_results, all_combined


if __name__ == "__main__":
    main()

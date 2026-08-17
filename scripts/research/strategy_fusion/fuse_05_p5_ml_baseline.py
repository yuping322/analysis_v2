#!/usr/bin/env python3
"""P5 ML融合 — LightGBM walk-forward 训练并回测，验证 STR 因子信息增量。

11 特征: ma5, ma20, rsi14, atr14, force_index, gs_ret_std_20,
          amt_1m_3m, corr_c10_amt20, STR_w5_d1.0

Walk-forward: 6个月训练 + 1个月预测, 滚动.

用法:
  uv run python3 scripts/research/strategy_fusion/fuse_05_p5_ml_baseline.py
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import (
    done,
    header,
    kv,
    print_table,
    subheader,
    summary,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

TRAIN_START, TRAIN_END = "2024-01-01", "2025-06-01"
TEST_END = "2026-06-01"
TRAIN_MONTHS = 6
PREDICT_MONTHS = 1
TOP_K = 30

CACHED_FACTOR_NAMES = [
    "amt_1m_3m",
    "corr_c10_amt20",
]  # gs_ret_std_20 already computed from close


def compute_str(
    close: pd.DataFrame, window: int = 5, delta: float = 1.0
) -> pd.DataFrame:
    ret = close.pct_change().iloc[1:]
    abs_r = ret.abs() ** delta
    num = (abs_r * np.sign(ret)).rolling(window, min_periods=window).sum()
    den = abs_r.rolling(window, min_periods=window).sum()
    return num / den.replace(0, np.nan).replace([np.inf, -np.inf], np.nan)


def compute_technical(
    close: pd.DataFrame, volume: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    out = {}
    out["ma5"] = close.rolling(5, min_periods=3).mean()
    out["ma20"] = close.rolling(20, min_periods=10).mean()
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14, min_periods=7).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14, min_periods=7).mean()
    out["rsi14"] = gain / (gain + loss).replace(0, np.nan) * 100
    high_low = close.rolling(2).max() - close.rolling(2).min()
    out["atr14"] = high_low.rolling(14, min_periods=7).mean()
    fi = close * volume
    out["force_index"] = fi.ewm(span=13, adjust=False, min_periods=7).mean()
    r = close.pct_change()
    out["gs_ret_std_20"] = r.rolling(20, min_periods=10).std()
    return out


def panel_to_long(
    panel: pd.DataFrame, date_idx: pd.DatetimeIndex, name: str
) -> pd.DataFrame:
    """Convert a date×symbol panel to long-form (trade_date, instrument, value)."""
    rows = []
    for dt in date_idx:
        if dt in panel.index:
            sr = panel.loc[dt].dropna()
            for sym, val in sr.items():
                rows.append({"trade_date": dt, "instrument": sym, name: val})
    return pd.DataFrame(rows)


def build_ml_dataset(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    start: str,
    end: str,
) -> pd.DataFrame:
    """Build long-form ML dataset with all features + label."""
    cache = FactorCache()
    date_idx = close.index

    # Technical factors (all share close/volume columns)
    tech = compute_technical(close, volume)

    # STR
    str_raw = compute_str(close, 5, 1.0)
    tech["STR_w5_d1.0"] = str_raw.rank(axis=1, pct=True)

    # Cached factors — load and stack into long form
    cached_panels: dict[str, pd.DataFrame] = {}
    for name in CACHED_FACTOR_NAMES:
        p = cache.get(name, start, end)
        if p is not None and not p.empty:
            cached_panels[name] = p

    # Build long-form from the primary panel (ma5 has all symbols)
    base_df = panel_to_long(tech["ma5"], date_idx, "ma5")
    for name in list(tech.keys()):
        if name == "ma5":
            continue
        sub_df = panel_to_long(tech[name], date_idx, name)
        base_df = base_df.merge(sub_df, on=["trade_date", "instrument"], how="left")

    # Merge cached factors
    for name, panel in cached_panels.items():
        sub_df = panel_to_long(panel, date_idx, name)
        base_df = base_df.merge(sub_df, on=["trade_date", "instrument"], how="left")

    # Label: future 5-day return, rank-normalized per date
    fwd_chg = close.pct_change(5).shift(-5)
    label_df = panel_to_long(fwd_chg, date_idx, "label_5d")
    base_df = base_df.merge(label_df, on=["trade_date", "instrument"], how="left")
    base_df["label_5d"] = base_df.groupby("trade_date")["label_5d"].rank(pct=True)

    # Filter date range
    t_start, t_end = pd.to_datetime(start), pd.to_datetime(end)
    base_df = base_df[
        (base_df["trade_date"] >= t_start) & (base_df["trade_date"] <= t_end)
    ]
    return base_df.sort_values(["trade_date", "instrument"]).reset_index(drop=True)


def train_lgb(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str = "label_5d",
) -> tuple[object, dict[str, float], float]:
    import lightgbm as lgb

    train_valid = train_df[[*feature_cols, label_col, "trade_date"]].dropna()
    if len(train_valid) < 100:
        raise ValueError(f"训练样本不足: {len(train_valid)}")

    dtrain = lgb.Dataset(
        train_valid[feature_cols].values,
        label=train_valid[label_col].values,
        feature_name=feature_cols,
    )
    params = {
        "objective": "regression",
        "metric": "mse",
        "num_leaves": 31,
        "learning_rate": 0.03,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbosity": -1,
        "seed": 42,
        "num_threads": -1,
    }
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=300,
        callbacks=[lgb.log_evaluation(0)],
    )
    imp = dict(zip(feature_cols, model.feature_importance(importance_type="gain"), strict=False))
    total = sum(imp.values()) or 1
    imp_pct = {k: v / total for k, v in imp.items()}

    pred = model.predict(
        train_valid[feature_cols].values, num_iteration=model.best_iteration
    )
    train_valid = train_valid.copy()
    train_valid["pred"] = pred
    daily_ic = train_valid.groupby("trade_date").apply(
        lambda g: g["pred"].corr(g[label_col], method="spearman"),
        include_groups=False,
    )
    train_ic = float(daily_ic.dropna().mean()) if len(daily_ic.dropna()) > 0 else 0.0
    return model, imp_pct, train_ic


def walk_forward_predict(
    full_df: pd.DataFrame,
    feature_cols: list[str],
    train_months: int = 6,
    pred_months: int = 1,
) -> tuple[pd.DataFrame, list[dict]]:
    df = full_df.sort_values("trade_date").copy()
    all_dates = sorted(df["trade_date"].unique())
    date_groups: dict[str, list[pd.Timestamp]] = {}
    for dt in all_dates:
        key = f"{dt.year}-{dt.month:02d}"
        date_groups.setdefault(key, []).append(dt)
    sorted_months = sorted(date_groups.keys())

    predictions_list = []
    fold_records = []

    for i in range(train_months, len(sorted_months) - pred_months + 1):
        train_months_keys = sorted_months[i - train_months : i]
        pred_months_keys = sorted_months[i : i + pred_months]
        train_dates = [d for m in train_months_keys for d in date_groups[m]]
        pred_dates = [d for m in pred_months_keys for d in date_groups[m]]

        train_df = df[df["trade_date"].isin(train_dates)]
        pred_df = df[df["trade_date"].isin(pred_dates)]

        try:
            model, imp, train_ic = train_lgb(train_df, feature_cols)
        except (ValueError, Exception) as e:
            logger.warning("Fold %s: 训练失败: %s", pred_months_keys[0], e)
            continue

        pred_raw = model.predict(
            pred_df[feature_cols].values, num_iteration=model.best_iteration
        )
        pred_df = pred_df.copy()
        pred_df["pred"] = pred_raw

        pred_valid = pred_df[["trade_date", "pred", "label_5d"]].dropna()
        daily_ic = pred_valid.groupby("trade_date").apply(
            lambda g: g["pred"].corr(g["label_5d"], method="spearman"),
            include_groups=False,
        )
        pred_ic = float(daily_ic.dropna().mean()) if len(daily_ic.dropna()) > 0 else 0.0

        predictions_list.append(pred_df)

        fold_records.append(
            {
                "train_start": str(train_dates[0]),
                "train_end": str(train_dates[-1]),
                "pred_start": str(pred_dates[0]),
                "pred_end": str(pred_dates[-1]),
                "train_ic": train_ic,
                "pred_ic": pred_ic,
                "n_features": len(feature_cols),
                "feature_importance": imp,
            }
        )
        top3 = sorted(imp, key=imp.get, reverse=True)[:3]
        logger.info(
            "  %s → %s: train_ic=%.4f pred_ic=%.4f top3=%s",
            train_months_keys[0],
            pred_months_keys[0],
            train_ic,
            pred_ic,
            top3,
        )

    if not predictions_list:
        return pd.DataFrame(), fold_records
    all_pred = pd.concat(predictions_list).sort_index()
    return all_pred, fold_records


def backtest_topk(
    pred_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    k: int = 30,
    forward_days: int = 1,
) -> pd.Series:
    """Use prediction on day T to trade on day T+forward_days."""
    ret_list = []
    sorted_idx = returns_df.index
    for dt, grp in pred_df.groupby("trade_date"):
        dt_ts = pd.Timestamp(dt)
        target_dt = dt_ts + pd.Timedelta(days=forward_days)
        pos = sorted_idx.searchsorted(target_dt)
        if pos >= len(sorted_idx):
            continue
        trade_dt = sorted_idx[pos]
        picked = grp.nlargest(k, "pred")
        day_ret = returns_df.loc[trade_dt].reindex(picked["instrument"]).dropna().mean()
        ret_list.append({"trade_date": dt_ts, "port_ret": day_ret})
    return pd.DataFrame(ret_list).set_index("trade_date")["port_ret"]


def backtest_ew_baseline(
    composite_factor: pd.DataFrame,
    returns_df: pd.DataFrame,
    k: int = 30,
) -> pd.Series:
    ranked = composite_factor.rank(axis=1, pct=True)
    ret_list = []
    for dt in ranked.index:
        if dt not in returns_df.index:
            continue
        top = ranked.loc[dt].nlargest(k).index
        day_ret = returns_df.loc[dt].reindex(top).dropna().mean()
        ret_list.append({"trade_date": dt, "port_ret": day_ret})
    return pd.DataFrame(ret_list).set_index("trade_date")["port_ret"]


def metrics(series: pd.Series) -> dict[str, str]:
    s = series.dropna()
    if len(s) < 5:
        return {"ann_ret": "N/A", "ann_vol": "N/A", "sharpe": "N/A", "mdd": "N/A"}
    ann_ret = float(s.mean() * 252)
    ann_vol = float(s.std() * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 1e-12 else 0.0
    cum = (1 + s).cumprod()
    peak = cum.expanding().max()
    dd = (cum - peak) / peak
    mdd = float(dd.min())
    return {
        "ann_ret": f"{ann_ret * 100:.2f}%",
        "ann_vol": f"{ann_vol * 100:.2f}%",
        "sharpe": f"{sharpe:.3f}",
        "mdd": f"{mdd * 100:.2f}%",
    }


def compute_ic_stat(pred_df: pd.DataFrame) -> dict:
    grp = pred_df[["trade_date", "pred", "label_5d"]].dropna().groupby("trade_date")
    ic_vals = grp.apply(
        lambda g: g["pred"].corr(g["label_5d"], method="spearman"),
        include_groups=False,
    ).dropna()
    if len(ic_vals) == 0:
        return {"mean_ic": 0.0, "ir": 0.0, "pos_pct": 0.0, "n": 0}
    mean_ic = float(ic_vals.mean())
    std_ic = float(ic_vals.std()) or 1e-12
    ir = float(ic_vals.mean() / std_ic) * np.sqrt(252)
    pos_pct = float((ic_vals > 0).mean())
    return {"mean_ic": mean_ic, "ir": ir, "pos_pct": pos_pct, "n": len(ic_vals)}


def main() -> None:
    header("P5 ML融合 — LightGBM Walk-Forward (6m + 1m)")
    kv("区间", f"{TRAIN_START} → {TEST_END}")
    kv(
        "特征",
        f"ma5, ma20, rsi14, atr14, force_index, gs_ret_std_20, {', '.join(CACHED_FACTOR_NAMES)}, STR_w5_d1.0",
    )
    kv("训练窗口", f"{TRAIN_MONTHS}个月训练 + {PREDICT_MONTHS}个月预测 (walk-forward)")
    kv("选股", f"每日 top {TOP_K}")
    print()

    cache = FactorCache()

    # 1. Data
    subheader("数据加载")
    ohlcv = cache.load_market_panel(TRAIN_START, TEST_END)
    close = ohlcv.get("close", pd.DataFrame())
    volume = ohlcv.get("volume", pd.DataFrame())
    kv("close", f"{len(close)} dates × {len(close.columns)} symbols")
    kv("volume", f"{len(volume)} dates × {len(volume.columns)} symbols")

    returns = cache.daily_returns(TRAIN_START, TEST_END)
    kv("returns", f"{len(returns)} dates × {len(returns.columns)} symbols")

    # 2. ML dataset
    subheader("ML 数据集构建 (长表)")
    df = build_ml_dataset(close, volume, TRAIN_START, TEST_END)
    kv(
        "ML 数据集",
        f"{len(df)} rows ({len(df['trade_date'].unique())} dates × {df['instrument'].nunique()} symbols)",
    )

    # Feature columns (all numeric cols except trade_date, instrument, label_5d)
    feature_cols = [
        c for c in df.columns if c not in ("trade_date", "instrument", "label_5d")
    ]
    kv("特征列", ", ".join(feature_cols))

    # 3. Walk-forward
    subheader("Walk-Forward 训练与预测")
    pred_df, fold_records = walk_forward_predict(
        df,
        feature_cols,
        train_months=TRAIN_MONTHS,
        pred_months=PREDICT_MONTHS,
    )
    if len(pred_df) == 0:
        kv("ERROR", "Walk-forward 无有效预测!")
        done()
        return
    kv("预测覆盖", f"{len(pred_df)} rows ({len(pred_df['trade_date'].unique())} dates)")
    kv("折数", f"{len(fold_records)}")

    # 4. Feature importance
    subheader("特征重要性分析 (跨折平均)")
    all_imps: dict[str, list[float]] = {}
    for fold in fold_records:
        for feat, imp in fold["feature_importance"].items():
            all_imps.setdefault(feat, []).append(imp)
    fi_mean = {k: float(np.mean(v)) for k, v in all_imps.items()}
    fi_std = {k: float(np.std(v)) for k, v in all_imps.items()}
    fi_df = pd.DataFrame(
        {
            "feature": list(fi_mean.keys()),
            "mean_imp": list(fi_mean.values()),
            "std_imp": list(fi_std.values()),
        }
    ).sort_values("mean_imp", ascending=False)
    print_table(fi_df.round(4), "特征重要性 (Gain, 跨折平均)")

    # 5. IC
    subheader("ML 模型预测 IC (样本外)")
    ic_stat = compute_ic_stat(pred_df)
    kv("Mean IC", f"{ic_stat['mean_ic']:+.6f}")
    kv("IR (ann)", f"{ic_stat['ir']:.3f}")
    kv("正值率", f"{ic_stat['pos_pct']:.1%}")

    fold_ic = pd.DataFrame(
        [
            {
                "fold_start": r.get("pred_start", ""),
                "fold_end": r.get("pred_end", ""),
                "train_ic": r["train_ic"],
                "pred_ic": r["pred_ic"],
            }
            for r in fold_records
        ]
    )
    print_table(fold_ic.round(4), "每折 IC")

    # 6. Backtest — aligned to OOS prediction period only
    subheader("回测对比 (样本外, top-30 每日)")
    returns.index = pd.to_datetime(returns.index)

    oos_dates = sorted(pred_df["trade_date"].unique())
    oos_dates_ts = pd.DatetimeIndex([pd.Timestamp(d) for d in oos_dates])
    kv("样本外日期", f"{len(oos_dates_ts)}")

    ml_ret = backtest_topk(pred_df, returns, k=TOP_K)
    ml_ret = ml_ret.reindex(oos_dates_ts).dropna()
    kv("ML 回测天数", f"{len(ml_ret)}")

    # Baseline: equal-weight long-short portfolio (market neutral)
    # Average of all feature ranks (cross-sectionally), then top-K minus bottom-K
    oos_common = pd.DatetimeIndex([d for d in oos_dates_ts if d in returns.index])
    if len(oos_common) > 0:
        rank_dfs = []
        for feat in feature_cols:
            sub = df[["trade_date", "instrument", feat]].dropna(subset=[feat])
            sub = sub.copy()
            sub["rank"] = sub.groupby("trade_date")[feat].rank(pct=True)
            rank_dfs.append(sub[["trade_date", "instrument", "rank"]])

        def compute_ls_returns(grp: pd.DataFrame) -> float:
            """Long top K, short bottom K, return long-short spread."""
            top = grp.nlargest(TOP_K, "rank")["instrument"]
            bot = grp.nsmallest(TOP_K, "rank")["instrument"]
            dt_ts = pd.Timestamp(grp.name)
            if dt_ts not in returns.index:
                return np.nan
            day_ret = returns.loc[dt_ts]
            long_ret = day_ret.reindex(top).dropna().mean()
            short_ret = day_ret.reindex(bot).dropna().mean()
            return long_ret - short_ret

        all_ranks = (
            pd.concat(rank_dfs)
            .groupby(["trade_date", "instrument"])["rank"]
            .mean()
            .reset_index()
        )
        ls_ret = all_ranks.groupby("trade_date").apply(
            compute_ls_returns, include_groups=False
        )
        ls_ret = ls_ret.dropna()
        kv("baseline L/S 天数", f"{len(ls_ret)}")
    else:
        ls_ret = pd.Series(dtype=float)

    # Also compute a simple market-relative baseline: equal weight top-K only
    if len(oos_common) > 0:
        all_ranks_ew = (
            pd.concat(rank_dfs)
            .groupby(["trade_date", "instrument"])["rank"]
            .mean()
            .reset_index()
        )
        all_ranks_ew = all_ranks_ew[all_ranks_ew["trade_date"].isin(oos_common)]
        ew_ret_list = []
        for dt, grp in all_ranks_ew.groupby("trade_date"):
            dt_ts = pd.Timestamp(dt)
            top = grp.nlargest(TOP_K, "rank")["instrument"]
            day_ret = returns.loc[dt_ts].reindex(top).dropna().mean()
            ew_ret_list.append({"trade_date": dt_ts, "port_ret": day_ret})
        ew_topk = pd.DataFrame(ew_ret_list).set_index("trade_date")["port_ret"]
        kv("baseline top-K 天数", f"{len(ew_topk)}")
    else:
        ew_topk = pd.Series(dtype=float)

    ml_m = metrics(ml_ret)
    ew_m = metrics(ew_topk)
    ls_m = metrics(ls_ret)

    comp = pd.DataFrame(
        {
            "指标": ["年化收益", "年化波动", "Sharpe", "最大回撤"],
            "Baseline top-K": [
                ew_m[k] for k in ["ann_ret", "ann_vol", "sharpe", "mdd"]
            ],
            "Baseline L/S": [ls_m[k] for k in ["ann_ret", "ann_vol", "sharpe", "mdd"]],
            "ML top-K": [ml_m[k] for k in ["ann_ret", "ann_vol", "sharpe", "mdd"]],
        }
    )
    print_table(comp, title="绩效对比 (样本外)")

    # 7. STR info increment analysis
    subheader("STR 信息增量分析")
    str_rank = fi_mean.get("STR_w5_d1.0", 0.0)
    str_std = fi_std.get("STR_w5_d1.0", 0.0)
    sorted_imps = sorted(fi_mean.values(), reverse=True)
    str_top3 = str_rank >= sorted_imps[2] if len(sorted_imps) >= 3 else False
    kv("STR 权重 (mean)", f"{str_rank:.4f} ({str_rank * 100:.1f}%)")
    kv("STR 权重 (std)", f"{str_std:.4f}")
    if str_top3:
        verdict = "STR 进入 Top-3 特征! ML 从 STR 学到了额外信息."
    elif str_rank > 0.05:
        verdict = "STR 有一定贡献但非主导特征."
    else:
        verdict = "STR 贡献微小, ML 主要依赖其他量价因子."
    kv("结论", verdict)
    print()

    summary(
        {
            "特征数": str(len(feature_cols)),
            "Walk-Forward 折数": str(len(fold_records)),
            "ML Mean IC": f"{ic_stat['mean_ic']:+.4f}",
            "ML IR": f"{ic_stat['ir']:.3f}",
            "Sharpe(baseline top-K)": ew_m["sharpe"],
            "Sharpe(baseline L/S)": ls_m["sharpe"],
            "Sharpe(ML)": ml_m["sharpe"],
            "STR 地位": verdict,
        },
        "P5 ML 融合总结",
    )
    done()


if __name__ == "__main__":
    main()

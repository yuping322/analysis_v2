"""
Phase 0-Q3: 市场状态可预测性分析

核心问题：A股市场在不同状态（趋势/震荡/高波/低波）之间切换是否存在规律？
我们能否预测明天的市场状态？

分析方法：
  1. 用 CSI 300 日线数据计算滚动特征
  2. 定义 4 种市场状态
  3. 计算转移矩阵（Markov 分析）
  4. 随机洗牌检验状态持续性
  5. 逻辑回归预测明天状态
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("phase0_q3")

OUT_DIR = Path("data_cache/temp/research/phase0_q3")


def load_csi300() -> pd.DataFrame:
    df = pd.read_parquet(OUT_DIR / "csi300.parquet")
    df["date"] = pd.to_datetime(df["date"])
    logger.info("CSI 300 数据：%d 行，%s ~ %s", len(df), df["date"].min().date(), df["date"].max().date())
    return df


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values("date")
    df["return"] = df["close"].pct_change()

    for w in [5, 10, 20, 60]:
        df[f"ret_{w}d"] = df["close"].pct_change(w)
        df[f"vol_{w}d"] = df["return"].rolling(w).std() * np.sqrt(252)
        df[f"skew_{w}d"] = df["return"].rolling(w).skew()
        df[f"kurt_{w}d"] = df["return"].rolling(w).kurt()

    # ATR 比率
    df["tr"] = np.maximum(
        df["high"] - df["low"],
        np.maximum(
            abs(df["high"] - df["close"].shift(1)),
            abs(df["low"] - df["close"].shift(1)),
        ),
    )
    df["atr_14"] = df["tr"].rolling(14).mean()
    df["atr_ratio"] = df["atr_14"] / df["tr"].rolling(60).mean()

    # 价格在 20 日区间中的位置
    df["price_position"] = (df["close"] - df["low"].rolling(20).min()) / (
        df["high"].rolling(20).max() - df["low"].rolling(20).min() + 1e-10
    )

    return df


def assign_regimes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    vol_70pct = df["vol_20d"].quantile(0.70)
    median_vol = df["vol_20d"].median()

    def regime(row):
        if pd.isna(row["vol_20d"]) or pd.isna(row["ret_20d"]):
            return "N/A"
        if row["vol_20d"] > vol_70pct:
            return "HIGH_VOL"
        if row["ret_20d"] > 0.03 and row["vol_20d"] <= median_vol:
            return "TRENDING_UP"
        if row["ret_20d"] < -0.03 and row["vol_20d"] <= median_vol:
            return "TRENDING_DOWN"
        return "QUIET"

    df["regime"] = df.apply(regime, axis=1)
    df["regime_id"] = df["regime"].map({"TRENDING_UP": 0, "TRENDING_DOWN": 1, "HIGH_VOL": 2, "QUIET": 3})
    df["next_regime"] = df["regime"].shift(-1)
    df["next_regime_id"] = df["regime_id"].shift(-1)

    logger.info("状态分布（2020-2026）:")
    for r in ["TRENDING_UP", "TRENDING_DOWN", "HIGH_VOL", "QUIET"]:
        pct = (df["regime"] == r).mean() * 100
        logger.info("  %s: %.1f%%", r, pct)
    return df


def compute_transition_matrix(df: pd.DataFrame) -> pd.DataFrame:
    valid = df.dropna(subset=["regime_id", "next_regime_id"])
    state_names = ["TRENDING_UP", "TRENDING_DOWN", "HIGH_VOL", "QUIET"]
    trans = np.zeros((4, 4))
    for _, row in valid.iterrows():
        trans[int(row["regime_id"]), int(row["next_regime_id"])] += 1
    trans_pct = trans / trans.sum(axis=1, keepdims=True) * 100
    trans_pct = np.nan_to_num(trans_pct, nan=0.0)
    tm = pd.DataFrame(trans_pct, index=state_names, columns=[f"→{s}" for s in state_names])
    tm["N"] = trans.sum(axis=1).astype(int)
    print("\n状态转移矩阵（%）:")
    print(tm.round(1).to_string())
    print("\n状态持久性:")
    for i, name in enumerate(state_names):
        print(f"  {name:20s}: {tm.iloc[i,i]:.1f}%")
    return tm


def compute_half_lives(df: pd.DataFrame) -> dict:
    valid = df.dropna(subset=["regime_id", "next_regime_id"])
    trans = np.zeros((4, 4))
    for _, row in valid.iterrows():
        trans[int(row["regime_id"]), int(row["next_regime_id"])] += 1
    P = trans / trans.sum(axis=1, keepdims=True)
    P = np.nan_to_num(P, nan=0.0)
    # 稳定分布
    eigvals, eigvecs = np.linalg.eig(P.T)
    stationary = np.real(eigvecs[:, np.argmin(np.abs(eigvals - 1))])
    stationary = stationary / stationary.sum()
    # 半衰期
    state_names = ["TRENDING_UP", "TRENDING_DOWN", "HIGH_VOL", "QUIET"]
    half_lives = {}
    for state_id in range(4):
        P_n = P.copy()
        for n in range(1, 100):
            if P_n[state_id, state_id] < 0.5:
                half_lives[state_names[state_id]] = n
                break
            P_n = P_n @ P
    print("\n半衰期:")
    for name, hl in half_lives.items():
        print(f"  {name:20s}: {hl} 天")
    print("\n稳定分布:")
    for i, name in enumerate(state_names):
        print(f"  {name:20s}: {stationary[i]:.1%}")
    return {"half_lives": half_lives, "stationary": stationary.tolist()}


def test_persistence_significance(df: pd.DataFrame) -> dict:
    valid = df.dropna(subset=["regime_id", "next_regime_id"])
    observed = valid["regime_id"].values
    next_states = valid["next_regime_id"].values
    diag_obs = np.mean(observed == next_states)

    n_shuffles = 500
    np.random.seed(42)
    diag_shuffled = []
    for _ in range(n_shuffles):
        shuffled = np.random.permutation(observed)
        diag_shuffled.append(np.mean(shuffled == next_states))
    z_score = (diag_obs - np.mean(diag_shuffled)) / (np.std(diag_shuffled) + 1e-10)
    p_value = np.mean(np.array(diag_shuffled) >= diag_obs)

    print(f"\n持续性显著性检验:")
    print(f"  观察到的自转移率: {diag_obs:.3f}")
    print(f"  随机洗牌均值: {np.mean(diag_shuffled):.3f} ± {np.std(diag_shuffled):.3f}")
    print(f"  Z-score: {z_score:.2f}")
    print(f"  p-value: {p_value:.3f}")
    print(f"  {'显著 > 随机' if p_value < 0.05 else '不显著（不能拒绝随机游走假设）'}")
    return {"diag_obs": float(diag_obs), "z_score": float(z_score), "p_value": float(p_value)}


def test_logistic_predict(df: pd.DataFrame, state_names: list[str]) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import TimeSeriesSplit

    feature_cols = ["ret_5d", "ret_10d", "ret_20d", "ret_60d",
                    "vol_5d", "vol_10d", "vol_20d", "vol_60d",
                    "skew_20d", "kurt_20d", "atr_ratio", "price_position"]

    valid = df.dropna(subset=feature_cols + ["next_regime_id"])
    X = valid[feature_cols].values
    tscv = TimeSeriesSplit(n_splits=5)
    results = {}

    for state_id, state_name in enumerate(state_names):
        y = (valid["next_regime_id"].values == state_id).astype(int)
        baseline = 1 - y.mean()
        lr = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
        scores, f1s = [], []
        for tr, te in tscv.split(X):
            try:
                lr.fit(X[tr], y[tr])
                yp = lr.predict(X[te])
                from sklearn.metrics import accuracy_score, f1_score
                scores.append(accuracy_score(y[te], yp))
                f1s.append(f1_score(y[te], yp))
            except:
                pass
        results[state_name] = {
            "accuracy": float(np.mean(scores)) if scores else None,
            "f1": float(np.mean(f1s)) if f1s else None,
            "baseline": float(baseline),
            "improvement": float(np.mean(scores) - baseline) if scores else None,
        }
        if scores:
            print(f"  {state_name:20s}: acc={np.mean(scores):.3f}±{np.std(scores):.3f}  "
                  f"f1={np.mean(f1s):.3f}  baseline={baseline:.3f}  "
                  f"improvement={np.mean(scores)-baseline:+.3f}")

    return results


def test_linear_prediction(df: pd.DataFrame) -> dict:
    """用当前特征直接预测未来 3d 收益率。"""
    from sklearn.linear_model import LinearRegression, RidgeCV
    from sklearn.metrics import r2_score
    from sklearn.model_selection import TimeSeriesSplit

    df = df.copy()
    df["future_3d_ret"] = df["close"].pct_change(3).shift(-3)
    feature_cols = ["ret_5d", "ret_10d", "ret_20d", "ret_60d",
                    "vol_5d", "vol_10d", "vol_20d", "vol_60d",
                    "atr_ratio", "price_position"]

    valid = df.dropna(subset=feature_cols + ["future_3d_ret"])
    X = valid[feature_cols].values
    y = valid["future_3d_ret"].values
    tscv = TimeSeriesSplit(n_splits=5)
    r2s, dirs = [], []
    for tr, te in tscv.split(X):
        lr = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0])
        lr.fit(X[tr], y[tr])
        yp = lr.predict(X[te])
        r2s.append(r2_score(y[te], yp))
        dirs.append(np.nanmean((yp > 0) == (y[te] > 0)))

    print(f"\n未来 3 天收益方向预测（用当前特征）:")
    print(f"  R²: {np.nanmean(r2s):.4f} ± {np.nanstd(r2s):.4f}")
    print(f"  方向准确率: {np.nanmean(dirs):.3f} ± {np.nanstd(dirs):.3f}")
    print(f"  {'有预测能力' if np.nanmean(r2s) > 0.01 else '无显著预测能力'}")
    return {"r2_mean": float(np.nanmean(r2s)), "dir_acc_mean": float(np.nanmean(dirs))}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Phase 0-Q3: 市场状态可预测性分析")
    print("=" * 80)

    # 1. 加载数据
    df = load_csi300()
    df = compute_features(df)
    df = assign_regimes(df)

    # 保存分析用数据
    state_names = ["TRENDING_UP", "TRENDING_DOWN", "HIGH_VOL", "QUIET"]

    # 2. 转移矩阵
    print("\n--- 2. 状态转移矩阵 ---")
    tm = compute_transition_matrix(df)

    # 3. Markov 半衰期
    print("\n--- 3. Markov 半衰期 ---")
    hl = compute_half_lives(df)

    # 4. 持续性显著性检验
    print("\n--- 4. 持续性显著性检验 ---")
    sig = test_persistence_significance(df)

    # 5. Logistic 预测
    print("\n--- 5. 特征预测明天状态 ---")
    pred_results = test_logistic_predict(df, state_names)

    # 6. 线性回归预测未来 3d 收益
    print("\n--- 6. 线性回归预测未来 3d 收益 ---")
    lin_pred = test_linear_prediction(df)

    # 保存 CSV
    out_cols = ["date", "close", "return", "regime", "regime_id", "next_regime",
                "ret_20d", "vol_20d", "atr_ratio", "price_position", "ret_5d", "vol_5d"]
    df[[c for c in out_cols if c in df.columns]].to_csv(OUT_DIR / "csi300_regime_data.csv", index=False)
    print(f"\n数据已保存: {OUT_DIR}")
    print(f"  csi300_regime_data.csv — 逐日状态标签")

    # 保存汇总
    summary = {
        "total_days": int(len(df)),
        "regime_distribution": {k: int(v) for k, v in df["regime"].value_counts().to_dict().items()},
        "transition_matrix": tm.round(2).to_dict(),
        "half_lives": hl["half_lives"],
        "persistence_significance": sig,
        "prediction_results": pred_results,
        "linear_prediction": lin_pred,
    }
    with open(OUT_DIR / "q3_summary.json", "w") as f:
        json.dump({k: v for k, v in summary.items() if k != "regime_distribution"}, f, indent=2, ensure_ascii=False, default=str)

    return df, tm, sig, pred_results


if __name__ == "__main__":
    main()

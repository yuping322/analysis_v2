"""
大规模回测：多日验证 + 多模型对比

对最近 N 个有 future_return_1d 的日期，批量验证所有实验模型。
输出每个模型每天的 IC 和累计 IC 统计。

用法：
    uv run python3 tmp_batch_validate.py
"""
import pickle
import sys
sys.path.insert(0, '.')
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ── 所有可用模型 ────────────────────────────────────────────────────────────
MODEL_DIR = Path("data_cache/ml_models/v3")
FACTORS_DIR = Path("data_cache/ml_data/factors/2026")

MODELS = {
    "Ridge_Baseline": "exp_1_Ridge_Baseline.pkl",
    "Ridge_ShortWin": "exp_3_Ridge_ShortWin.pkl",
    "Ridge_Weighted": "exp_4_Ridge_Weighted.pkl",
    "LGB_ShortWin": "exp_5_LightGBM_ShortWin.pkl",
    "LGB_Weighted": "exp_6_LightGBM_Weighted.pkl",
    "LGB_Full": "exp_2_LightGBM.pkl",
}


def preprocess(df: pd.DataFrame, factor_cols: list[str]) -> pd.DataFrame:
    mask = (
        (df["is_suspended"].fillna(0) == 0)
        & (df["is_st"].fillna(0) == 0)
        & (df["is_limit"].fillna(0) == 0)
    )
    filt = df[mask].copy()
    for col in factor_cols:
        if col in filt.columns:
            s = filt[col].fillna(filt[col].median())
            filt[col] = s.rank(pct=True) - 0.5
    return filt


def daily_ic(df: pd.DataFrame, factor_cols: list[str], model) -> float:
    """计算单日截面 Spearman IC。"""
    filt = preprocess(df, factor_cols)
    valid = filt[filt["future_return_1d"].notna()].copy()
    if len(valid) < 20:
        return np.nan
    X = valid[factor_cols].fillna(0).values
    valid["score"] = model.predict(X)
    r, _ = spearmanr(valid["score"], valid["future_return_1d"])
    return r


def decile_spread(df: pd.DataFrame, factor_cols: list[str], model) -> float:
    """计算 Top vs Bottom 十分位收益差。"""
    filt = preprocess(df, factor_cols)
    valid = filt[filt["future_return_1d"].notna()].copy()
    if len(valid) < 20:
        return np.nan
    X = valid[factor_cols].fillna(0).values
    valid["score"] = model.predict(X)
    valid["decile"] = pd.qcut(valid["score"], 10, labels=False, duplicates="drop")
    decile_ret = valid.groupby("decile")["future_return_1d"].mean()
    if len(decile_ret) >= 2:
        return decile_ret.iloc[-1] - decile_ret.iloc[0]
    return np.nan


def load_model(name: str, path: str):
    with open(MODEL_DIR / path, "rb") as f:
        return pickle.load(f)


# ── 找所有可验证的日期 ───────────────────────────────────────────────────────
def find_valid_dates():
    """找所有既有 factor CSV 又有 future_return_1d 数据的日期。"""
    # We need: factors_YYYYMMDD.csv where future_return_1d has values
    # AND the NEXT trading day also has factor CSV (for next-day return computation)
    valid_dates = []
    all_dates = sorted([f.stem.replace("factors_", "") for f in FACTORS_DIR.glob("factors_*.csv")])

    for date_str in all_dates:
        f = FACTORS_DIR / f"factors_{date_str}.csv"
        if f.stat().st_size < 1000:
            continue
        # Check if future_return is populated
        df = pd.read_csv(f, usecols=["future_return_1d", "instrument"])
        if df["future_return_1d"].notna().sum() >= 50:
            valid_dates.append(date_str)

    return valid_dates


def main():
    print("加载模型...")
    model_data = {}
    for name, path in MODELS.items():
        try:
            data = load_model(name, path)
            model_data[name] = data
            n_f = len(data["factor_cols"])
            print(f"  {name}: {n_f} factors  ({data['train_start']} ~ {data['train_end']})")
        except Exception as e:
            print(f"  {name}: 加载失败 - {e}")

    if not model_data:
        print("没有可用模型！")
        return

    print("\n查找可验证日期...")
    valid_dates = find_valid_dates()
    print(f"  可验证日期：{len(valid_dates)} 个")

    # 过滤：只保留最近 10 个
    recent = valid_dates[-10:]
    print(f"  回测区间：{recent[0]} ~ {recent[-1]}（共{len(recent)}天）")
    for d in recent:
        print(f"    {d}")

    # 批量计算
    print("\n批量计算每日 IC...")
    results = {}  # model_name -> {date -> ic}
    spread_results = {}

    for name, data in model_data.items():
        results[name] = {}
        spread_results[name] = {}

    for i, date_str in enumerate(recent):
        f = FACTORS_DIR / f"factors_{date_str}.csv"
        df = pd.read_csv(f, low_memory=False)
        n = df["future_return_1d"].notna().sum()

        for name, data in model_data.items():
            ic = daily_ic(df, data["factor_cols"], data["model"])
            sp = decile_spread(df, data["factor_cols"], data["model"])
            results[name][date_str] = ic
            spread_results[name][date_str] = sp

        ic_str = "  ".join(
            f"{name}={results[name][date_str]:+.3f}" if not np.isnan(results[name][date_str]) else f"{name}=N/A"
            for name in model_data
        )
        print(f"  {date_str} ({n}样本): {ic_str}")

    # 统计汇总
    print("\n" + "=" * 120)
    print("汇总统计")
    print("=" * 120)

    print(f"\n{'模型':<20} {'天数':>5} {'均值IC':>8} {'IC std':>8} {'正IC率':>8} {'IC>0':>6} {'累计spread':>10} {'Best':>6} {'Worst':>6}")
    print("-" * 90)

    stat_rows = []
    for name in model_data:
        ics = [v for v in results[name].values() if not np.isnan(v)]
        spreads = [v for v in spread_results[name].values() if not np.isnan(v)]

        if not ics:
            continue

        n = len(ics)
        mean_ic = np.mean(ics)
        std_ic = np.std(ics)
        pos_rate = np.mean([1 if x > 0 else 0 for x in ics])
        total_spread = np.sum(spreads) if spreads else np.nan
        best = np.max(ics)
        worst = np.min(ics)

        stat_rows.append({
            "name": name,
            "n": n,
            "mean_ic": mean_ic,
            "std_ic": std_ic,
            "pos_rate": pos_rate,
            "total_spread": total_spread,
            "best": best,
            "worst": worst,
            "ics": ics,
            "dates": [d for d in recent if d in results[name]],
        })

        print(f"{name:<20} {n:>5} {mean_ic:>+8.4f} {std_ic:>8.4f} {pos_rate:>7.0%}  {'✓' if mean_ic > 0 else '✗':>4}"
              f" {total_spread*100:>+9.1f}% {best:>+6.3f} {worst:>+6.3f}")

    # 每日 IC 详细矩阵
    print("\n每日 IC 矩阵：")
    dates = [d for d in recent if any(not np.isnan(results[m].get(d, np.nan)) for m in model_data)]
    date_labels = [d[4:] for d in dates]  # 简化显示 0506, 0507...
    print(f"{'模型':<20} " + "".join(f"{dl:>8}" for dl in date_labels) + f"{'均值':>8}")
    print("-" * (20 + 8 * len(dates) + 8))

    for name in model_data:
        row = []
        for d in dates:
            v = results[name].get(d, np.nan)
            row.append(f"{v:+.3f}" if not np.isnan(v) else "   N/A")
        mean_v = np.mean([v for v in results[name].values() if not np.isnan(v)]) if results[name] else 0
        print(f"{name:<20} " + "".join(f"{x:>8}" for x in row) + f"{mean_v:>+8.3f}")

    print()
    print("说明：")
    print("  - 日期：预测日的因子数据，验证收益为次日实际收益")
    print("  - 均值IC > 0 且正IC率高 → 模型有持续预测能力")
    print("  - 注意：仅 10 个交易日，单日噪声较大，需累计spread验证")
    print(f"  - 验证区间：{recent[0]} ~ {recent[-1]}（{len(recent)}天）")

    # 最佳模型推荐
    print("\n" + "=" * 90)
    print("推荐方案")
    print("=" * 90)
    valid = [r for r in stat_rows if r["mean_ic"] > 0]
    if valid:
        best = max(valid, key=lambda r: r["mean_ic"])
        print(f"\n  ★ 最佳：{best['name']}")
        print(f"    均值IC={best['mean_ic']:+.4f}  正IC率={best['pos_rate']:.0%}  累计spread={best['total_spread']*100:+.1f}%")
    else:
        print("  所有模型均值IC均为负，建议结合多模型使用")

    # 05-11 今日预测（用最佳模型）
    print("\n" + "=" * 90)
    print("05-11 今日预测（最佳模型）")
    print("=" * 90)

    if valid:
        best_name = best["name"]
        data = model_data[best_name]

        df = pd.read_csv(FACTORS_DIR / "factors_20260511.csv", low_memory=False)
        filt = preprocess(df, data["factor_cols"])
        X = filt[data["factor_cols"]].fillna(0).values
        filt["score"] = data["model"].predict(X)

        top = filt.nlargest(20, "score")
        btm = filt.nsmallest(5, "score")

        print(f"\n使用模型：{best_name}  (CV IC={best['mean_ic']:+.4f})")
        print(f"\nTop 20 看多股票：")
        print(f"{'排名':>4} {'代码':<14} {'预测分':>8} {'收盘价':>8}")
        print("-" * 40)
        for i, (_, r) in enumerate(top.iterrows()):
            print(f"{i+1:>4} {r['instrument']:<14} {r['score']:>+8.4f} {r['close']:>8.2f}")

        print(f"\nBottom 5 看空股票：")
        for i, (_, r) in enumerate(btm.iterrows()):
            print(f"  {i+1:>2}. {r['instrument']:<14} 预测分={r['score']:+.4f} 收盘={r['close']:.2f}")


if __name__ == "__main__":
    main()
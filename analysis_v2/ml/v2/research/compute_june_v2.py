"""重新跑 June — 修复 double shift 问题，看 6月真实表现

数据中 pchg 已经是 forward return (下周收盘/本周收盘-1)，
不再需要手动 shift(-1)。
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path("/Users/fengzhi/Downloads/git2/QuantGPT/output/v2_factors_weekly")
OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent.parent / "output" / "research" / "june_v2"

from analysis_v2.ml.v2.data.pit_panel import build_pit_panel
from analysis_v2.ml.v2.preprocessing.factor_preprocessor import (
    impute_factors, standardize_factors, winsorize_cross_section,
)
from analysis_v2.ml.v2.synthesis.cross_family import CrossFamilyModel
from scipy import stats

FACTOR_NAMES = [
    "资金流_2000_20d", "换手质量_300_20d", "量价_300_5d", "均价信号_500_60d",
    "质量防御_300_5d", "量能_300_60d", "MACD趋势_300_5d", "动量_300_20d",
    "偏度峰度_300_60d", "低波_300_5d", "布林带_300_20d", "价格结构_1000_5d",
    "对抗Beta_1000_20d", "反转_300_20d", "质量组合_300_5d",
]


def rolling_select_factors(df, factors, train_dates, lookback=12):
    train_sorted = sorted(train_dates)
    recent = train_sorted[-lookback:] if len(train_sorted) > lookback else train_sorted
    recent_df = df[df['date'].isin(recent)]
    ics = {}
    for f in factors:
        vals = []
        for date, grp in recent_df.groupby('date'):
            valid = grp[[f]].dropna()
            if len(valid) < 10:
                continue
            corr, _ = stats.spearmanr(grp[f], grp['pchg'])
            if not np.isnan(corr):
                vals.append(corr)
        ics[f] = float(np.mean(vals)) if vals else 0.0
    selected = [f for f in factors if ics.get(f, 0) > 0]
    return selected if selected else factors


def walk_forward(df_rank, factors, lookback=12):
    # pchg 已经是 forward return，不需要 shift
    y = df_rank.set_index(["date", "stock_id"])["pchg"]
    S = df_rank.set_index(["date", "stock_id"])[factors]
    
    common = S.index.intersection(y.index)
    S = S.loc[common]
    y = y.loc[common]

    all_dates = sorted(y.index.get_level_values("date").unique())
    n_dates = len(all_dates)
    min_train = min(200, int(n_dates * 0.6))
    test_block = max(10, int(n_dates * 0.05))
    step = max(4, test_block // 3)

    oof_preds = {}
    train_end = min_train - 1
    n_folds = 0

    while True:
        test_start = train_end + 2  # embargo=1
        test_end = test_start + test_block - 1
        if test_end >= n_dates:
            break

        train_dates = all_dates[:train_end + 1]
        test_dates = all_dates[test_start:test_end + 1]

        train_mask = S.index.get_level_values("date").isin(train_dates)
        test_mask = S.index.get_level_values("date").isin(test_dates)

        S_train_raw = S[train_mask]
        y_train = y[y.index.isin(S_train_raw.index)]
        S_test = S[test_mask]

        if len(S_train_raw) < 50:
            train_end += step
            continue

        train_df = df_rank[df_rank['date'].isin(train_dates)]
        active = rolling_select_factors(train_df, factors, train_dates, lookback=lookback)

        S_train = S_train_raw[active]
        S_test_scaled = S_test[active]

        try:
            model = CrossFamilyModel()
            model.fit(S_train, y_train, best_alpha=1.0, best_l1_ratio=0.0)
            for key, val in model.predict(S_test_scaled).items():
                if key not in oof_preds:
                    oof_preds[key] = val
            n_folds += 1
        except Exception:
            pass

        train_end += step

    logger.info("  %d folds, %d OOF preds, 截面数=%d", n_folds, len(oof_preds), n_dates)
    return oof_preds, y


def ann_metrics(ret):
    r = ret.dropna()
    if len(r) < 4:
        return {}
    eq = (1 + r.fillna(0)).cumprod()
    ann_ret = eq.iloc[-1] ** (52 / len(r)) - 1
    ann_std = r.std() * np.sqrt(52)
    sharpe = ann_ret / ann_std if ann_std > 0 else 0
    mdd = (eq / eq.expanding().max() - 1).min()
    downside = r[r < 0].std()
    sortino = (r.mean() * 52) / (downside * np.sqrt(52)) if downside > 0 else 0
    return {"ann_ret%": round(ann_ret*100,2), "sharpe": round(sharpe,2), "mdd%": round(mdd*100,2), "cum": round(eq.iloc[-1],4)}


def run():
    logger.info("=" * 70)
    logger.info("June v2: 修复 double shift，看6月真实表现")
    logger.info("=" * 70)

    panel = build_pit_panel(DATA_DIR)
    df = panel.df
    tradable = panel.tradable_mask
    if not tradable.empty:
        tradable = tradable.reindex(df.index, fill_value=False)
        df = df.loc[tradable].copy()

    factors = [c for c in FACTOR_NAMES if c in df.columns]
    logger.info("因子: %d, 股票: %d, 行: %d, 日期: %d", len(factors), panel.n_stocks, len(df), panel.n_dates)

    # 查看 pchg 的日期覆盖
    last_pchg = df[df['pchg'].notna()]['date'].max()
    logger.info("pchg 最后有值日期: %s", last_pchg)
    logger.info("数据最后日期: %s", df['date'].max())

    df_w = winsorize_cross_section(df, factors, mad_multiplier=5.0)
    df_i, _ = impute_factors(df_w, factors, missing_rate_threshold=0.50)
    df_r, _ = standardize_factors(df_i, factors)

    oof_preds, y_true = walk_forward(df_r, factors, lookback=12)

    if not oof_preds:
        logger.error("无 OOF 预测")
        return

    keys, vals = list(oof_preds.keys()), list(oof_preds.values())
    idx = pd.MultiIndex.from_tuples(keys, names=["date", "stock_id"])
    oof = pd.Series(vals, index=idx, name="oof")

    # IC
    common = oof.index.intersection(y_true.index)
    ic_list = []
    ic_dates = []
    for date in sorted(common.get_level_values("date").unique()):
        a = oof.xs(date, level="date")
        l = y_true.xs(date, level="date")
        both = a.index.intersection(l.index)
        if len(both) < 5:
            continue
        corr, _ = stats.spearmanr(a.loc[both], l.loc[both])
        if not np.isnan(corr):
            ic_list.append(corr)
            ic_dates.append(date)
    mean_ic = float(np.mean(ic_list)) if ic_list else 0
    logger.info("OOF IC: %.4f (%d 周)", mean_ic, len(ic_list))
    logger.info("IC 最后日期: %s", max(ic_dates) if ic_dates else "无")

    def top_n(oof, y, n):
        rets = {}
        for date in sorted(y.index.get_level_values("date").unique()):
            try:
                a = oof.xs(date, level="date").dropna()
                l = y.xs(date, level="date")
                both = a.index.intersection(l.index)
                if len(both) < 5:
                    continue
                top = a.loc[both].sort_values(ascending=False).head(min(n, len(both))).index
                rets[date] = l.loc[top].mean()
            except Exception:
                continue
        s = pd.Series(rets).sort_index()
        s.index = pd.to_datetime(s.index)
        return s

    top50 = top_n(oof, y_true, 50)
    top20 = top_n(oof, y_true, 20)
    bl = y_true.groupby(level="date").mean()

    # 6月明细
    print("\n=== 2026年6月周收益 ===")
    for name, s in [("Top-50", top50), ("Top-20", top20), ("基准", bl)]:
        print(f"  {name}:")
        june = s[s.index >= "2026-06-01"]
        print(f"    总周数: {len(june.dropna())}")
        for i in range(len(june)):
            d = june.index[i].date()
            r = june.iloc[i]
            if pd.isna(r):
                print(f"    {d}: NaN")
            else:
                print(f"    {d}: {r*100:+.2f}%")

    # 月度明细
    print("\n=== 2026年月度 ===")
    for name, s in [("Top-50", top50), ("Top-20", top20), ("基准", bl)]:
        print(f"  {name}:")
        yr26 = s[s.index.year == 2026]
        for ym, grp in yr26.groupby(yr26.index.to_period("M")):
            r = grp.dropna()
            if len(r) == 0:
                print(f"    {ym}: 无数据")
                continue
            cum = (1 + r).prod() - 1
            print(f"    {ym}: {cum*100:+7.2f}%  ({len(r)}周)")

    # 保存
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"top50": top50, "top20": top20, "baseline": bl}).to_csv(OUTPUT_DIR / "returns.csv")
    pd.Series(ic_list, index=pd.to_datetime(ic_dates)).to_csv(OUTPUT_DIR / "ic.csv")

    summary = {
        "ic": round(mean_ic, 4),
        "last_ic_date": str(max(ic_dates)) if ic_dates else None,
        "n_weeks_ic": len(ic_list),
        "top50": ann_metrics(top50),
        "top20": ann_metrics(top20),
        "baseline": ann_metrics(bl),
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n结果: {OUTPUT_DIR}")


if __name__ == "__main__":
    run()

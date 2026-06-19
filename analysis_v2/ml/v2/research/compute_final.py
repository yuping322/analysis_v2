"""最终版: 30因子 + rolling_select + 强制评估最新周

关键修正:
  1. pchg 已经是 forward return，不 shift
  2. 过滤 <50 只股票的截面
  3. walk-forward 强制最后一批 test 包含最新有 pchg 的日期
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
OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent.parent / "output" / "research" / "final"

from analysis_v2.ml.v2.data.pit_panel import build_pit_panel
from analysis_v2.ml.v2.preprocessing.factor_preprocessor import (
    impute_factors, standardize_factors, winsorize_cross_section,
)
from analysis_v2.ml.v2.synthesis.cross_family import CrossFamilyModel
from scipy import stats

FACTOR_NAMES = [
    "资金流质量_h20", "跨资产信号_h20", "量价换手_h5", "RSI反转_h60",
    "基本面防御_h60", "低波防御_h20", "OBV能量潮_h20", "低波动60日_LowVol60",
    "低波防御_h5", "量能动力学_h60", "对抗市场_h20", "量价波动_VwapVol",
    "技术趋势_h20", "价格结构_h5", "行业中性波动_IndCross",
    "成交额自相关_h5", "价量相关10日_CorrCV10",
    "质量组合_h20", "对抗市场_h5", "偏度反转_h5", "布林带_h20",
    "成交量波动_AmountStd", "长期动量_Mom60", "收益量相关性_VolCorr",
    "动量趋势_h20", "动量趋势_h5", "反转事件_h5", "均价信号_h5",
    "自相关反转_h5", "动量10日_Mom10",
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
    y = df_rank.set_index(["date", "stock_id"])["pchg"]  # 已经是 forward
    S_base = df_rank.set_index(["date", "stock_id"])[factors]

    # 过滤小截面
    date_counts = y.groupby(level="date").count()
    valid_dates = date_counts[date_counts >= 50].index
    y = y[y.index.get_level_values("date").isin(valid_dates)]
    S_base = S_base[S_base.index.isin(y.index)]

    all_dates = sorted(y.index.get_level_values("date").unique())
    n_dates = len(all_dates)
    last_pchg_date = all_dates[-1]  # 最新有 pchg 的日期

    min_train = min(200, int(n_dates * 0.6))
    test_block = max(10, int(n_dates * 0.05))
    step = max(4, test_block // 3)

    oof_preds = {}
    train_end = min_train - 1
    n_folds = 0

    while True:
        test_start = train_end + 2
        test_end = test_start + test_block - 1

        # 强制最后一批覆盖最新日期
        if test_start + test_block >= n_dates:
            test_end = n_dates - 1
            test_dates = all_dates[test_start:test_end + 1]
            # 也保留最后一批后还有 train 扩展机会
            do_break = True
        else:
            test_dates = all_dates[test_start:test_end + 1]
            do_break = False

        if test_end >= n_dates:
            break

        train_dates = all_dates[:train_end + 1]

        train_mask = S_base.index.get_level_values("date").isin(train_dates)
        test_mask = S_base.index.get_level_values("date").isin(test_dates)

        S_train_raw = S_base[train_mask]
        y_train = y[y.index.isin(S_train_raw.index)]
        S_test = S_base[test_mask]

        if len(S_train_raw) < 50:
            train_end += step
            continue

        train_df = df_rank[df_rank['date'].isin(train_dates)]
        active = rolling_select_factors(train_df, factors, train_dates, lookback=lookback)

        try:
            model = CrossFamilyModel()
            model.fit(S_train_raw[active], y_train, best_alpha=1.0, best_l1_ratio=0.0)
            for key, val in model.predict(S_test[active]).items():
                if key not in oof_preds:
                    oof_preds[key] = val
            n_folds += 1
        except Exception:
            pass

        if do_break:
            break
        train_end += step

    logger.info("  %d folds, %d OOF preds, 截止: %s, 最新pchg日期: %s",
                n_folds, len(oof_preds), all_dates[n_dates-1], last_pchg_date)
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
    win_rate = (r > 0).mean()
    calmar = ann_ret / abs(mdd) if mdd != 0 else 0
    monthly = r.resample('ME').apply(lambda x: (1 + x).prod() - 1)
    return {"ann_ret%": round(ann_ret*100,2), "sharpe": round(sharpe,2), "sortino": round(sortino,2),
            "mdd%": round(mdd*100,2), "calmar": round(calmar,2), "win_rate%": round(win_rate*100,1),
            "cum": round(eq.iloc[-1],4), "month_win%": round((monthly>0).mean()*100,1)}


def run():
    logger.info("=" * 70)
    logger.info("最终版: 30因子 + rolling_select + 强制覆盖最新周")
    logger.info("=" * 70)

    panel = build_pit_panel(DATA_DIR)
    df = panel.df
    tradable = panel.tradable_mask
    if not tradable.empty:
        tradable = tradable.reindex(df.index, fill_value=False)
        df = df.loc[tradable].copy()

    factors = [c for c in FACTOR_NAMES if c in df.columns]
    logger.info("因子: %d, 股票: %d, 行: %d, 日期: %d", len(factors), panel.n_stocks, len(df), panel.n_dates)

    last_pchg = df[df['pchg'].notna()]['date'].max()
    logger.info("pchg 最后有值: %s, 数据最后日期: %s", last_pchg, df['date'].max())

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
    ic_list, ic_dates = [], []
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
    logger.info("OOF IC: %.4f (%d 周), 最后日期: %s", mean_ic, len(ic_list), max(ic_dates) if ic_dates else "无")

    logger.info("IC 最后5周:")
    for d, ic in list(zip(ic_dates, ic_list))[-5:]:
        logger.info("  %s: %.4f", d, ic)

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
        return pd.Series(rets).sort_index()

    top50 = top_n(oof, y_true, 50)
    top50.index = pd.to_datetime(top50.index)
    top20 = top_n(oof, y_true, 20)
    top20.index = pd.to_datetime(top20.index)
    bl = y_true.groupby(level="date").mean()
    bl.index = pd.to_datetime(bl.index)

    # 最新明细
    print("\n=== 最近12周收益明细 ===")
    for name, s in [("Top-50", top50), ("Top-20", top20), ("基准", bl)]:
        recent = s.tail(12)
        print(f"  {name}:")
        for d, r in recent.items():
            bl_r = bl.reindex([d]).iloc[0] if d in bl.index else 0
            marker = " ✅" if r > 0 else " ❌"
            excess = r - bl_r if name != "基准" else 0
            base_str = f" 超额={excess*100:+.2f}%" if name != "基准" else ""
            print(f"    {d.date()}: {r*100:+7.2f}%{marker}{base_str}")

    print("\n=== 2026年月度 ===")
    for name, s in [("Top-50", top50), ("Top-20", top20), ("基准", bl)]:
        print(f"  {name}:")
        yr26 = s[s.index.year == 2026]
        for ym, grp in yr26.groupby(yr26.index.to_period("M")):
            r = grp.dropna()
            if len(r) == 0:
                print(f"    {ym}: 无数据"); continue
            print(f"    {ym}: {(1+r).prod()-1:+.2%}  ({len(r)}周)")

    # 最终周度数据打印
    print("\n=== 2026年完整周收益明细 ===")
    yr26 = pd.date_range("2026-01-01", "2026-12-31", freq="W-FRI")
    for d in yr26:
        t50 = top50.reindex([d]).iloc[0] if d in top50.index else None
        t20 = top20.reindex([d]).iloc[0] if d in top20.index else None
        b = bl.reindex([d]).iloc[0] if d in bl.index else None
        if pd.isna(t50) and pd.isna(t20) and pd.isna(b):
            continue
        t50s = f"{t50*100:+7.2f}%" if pd.notna(t50) else "   N/A  "
        t20s = f"{t20*100:+7.2f}%" if pd.notna(t20) else "   N/A  "
        bs  = f"{b*100:+7.2f}%"  if pd.notna(b)  else "   N/A  "
        print(f"  {d.date()}:  Top50={t50s}  Top20={t20s}  基准={bs}")

    # 全周期绩效
    print("\n=== 全周期绩效 ===")
    for name, s in [("Top-50", top50), ("Top-20", top20), ("基准", bl)]:
        m = ann_metrics(s)
        print(f"  {name}: 年化{m['ann_ret%']}%  Sharpe={m['sharpe']}  MDD={m['mdd%']}%  Calmar={m['calmar']}")

    # 保存
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"top50": top50, "top20": top20, "baseline": bl}).to_csv(OUTPUT_DIR / "returns.csv")
    pd.DataFrame({"ic": ic_list}, index=pd.to_datetime(ic_dates)).to_csv(OUTPUT_DIR / "ic.csv")

    summary = {
        "ic": round(mean_ic, 4), "ic_weeks": len(ic_list), "last_ic_date": str(max(ic_dates)) if ic_dates else None,
        "n_factors": len(factors), "top50": ann_metrics(top50), "top20": ann_metrics(top20), "baseline": ann_metrics(bl),
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n结果: {OUTPUT_DIR}")


if __name__ == "__main__":
    run()

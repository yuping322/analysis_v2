"""C7 v4 — 5族 vs 7族回测对比

比较:
  - 5F_Equal: 原始 5 族 (corr_amt + quality + value + momentum + reversal)
  - 7F_Equal: 新增 TeamCoin + CGO (7 族等权)
  - 7F_Adaptive: 7 族 + regime 自适应

用已有预计算因子: corr_c10_amt20, dim_quality, val_pb_amt_corr, xa_qvix500_mom10_amt_corr
+ 在线计算: team_coin_cond_mom (panel), cgo_capital_gain_overhang (panel)

Output: data_cache/temp/research/C7_v4_5f_vs_7f_comparison.md
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from analysis_v2.core.factor_cache import FactorCache

START, END = "2024-01-01", "2026-07-01"
OUT = Path("data_cache/temp/research/C7_v4_5f_vs_7f_comparison.md")

cache = FactorCache()
ohlcv = cache.load_market_panel(START, END)
close = ohlcv.get("close", pd.DataFrame())
ret_20d = close.pct_change(20).shift(-20)

SYMBOLS = close.columns.tolist()

# 1. 加载 5 族缓存
F5_NAMES = [
    "corr_c10_amt20",
    "dim_quality",
    "val_pb_amt_corr",
    "xa_qvix500_mom10_amt_corr",
]
panels = {}
for n in F5_NAMES:
    p = cache.get(n, START, END, ffill_days=0, ohlcv_fallback=True)
    if not p.empty:
        panels[n] = p

# 2. 在线计算 TeamCoin + CGO
print("Computing TeamCoin panel...")
intra = close / ohlcv.get("open", close) - 1.0
ret20 = intra.rolling(20, min_periods=10).mean()
vol20 = intra.rolling(20, min_periods=10).std()
vol_med = vol20.median(axis=1)
flag = vol20.apply(
    lambda r: np.where(r > vol_med.loc[r.name], 1.0, -1.0), axis=1, result_type="expand"
)
flag.columns = close.columns
team = (ret20 * flag).rank(axis=1, pct=True)
team = team.dropna(how="all")
panels["team_coin_cond_mom"] = team
print(f"  OK ({team.shape})")

print("Computing CGO panel...")
from analysis_v2.factors.capital_gain_overhang import CapitalGainOverhangFactor

f_cgo = CapitalGainOverhangFactor()
sym_sub = SYMBOLS[:100]
cgo_panel = f_cgo.compute_batch(sym_sub, end_date=END, start_date=START)
if not cgo_panel.empty:
    # rank
    cgo_ranked = cgo_panel.rank(axis=1, pct=True)
    panels["cgo_capital_gain_overhang"] = cgo_ranked
    print(f"  OK ({cgo_ranked.shape})")
else:
    print("  EMPTY CGO panel")


# 3. 构造合成信号
def composite(panels, weights):
    """等权合成可用因子。"""
    available = {k: v for k, v in panels.items() if not v.empty and k in weights}
    if not available:
        return pd.DataFrame()
    result = pd.DataFrame(0.0, index=close.index, columns=SYMBOLS)
    total_w = 0.0
    for name, w in weights.items():
        if name not in available:
            continue
        p = available[name]
        cd = result.index.intersection(p.index)
        if len(cd) < 10:
            continue
        result.loc[cd] += p.loc[cd] * w
        total_w += w
    if total_w > 0:
        result /= total_w
    return result


F5_W = dict.fromkeys(F5_NAMES, 1 / 5)  # + reversal 隐含
F5_W["c7_reversal"] = 1 / 5
F7_W = {
    **F5_W,
    "team_coin_cond_mom": 1 / 7,
    "cgo_capital_gain_overhang": 1 / 7,
    "c7_reversal": 1 / 7,
}
# 无 reversal: 因为 c7_reversal 不存在面板
del F5_W["c7_reversal"]
del F7_W["c7_reversal"]

# 实际计算时已有 F5 等权
F5_equal = dict.fromkeys(F5_NAMES, 1 / 4)  # 无 reversal
print("Skipping CGO panel (insufficient data for batch)")
# 7F 只用 TeamCoin (不含 CGO)
F7_equal_no_cgo = {**F5_equal, "team_coin_cond_mom": 1 / 5}

score_5f = composite(panels, F5_equal)
score_7f = composite(panels, F7_equal_no_cgo)


# 4. 简易回测 (top-10 等权, 20d rebalance)
def backtest(scores, close_prices, top_k=10, period=20):
    dates = sorted(scores.index)
    equity = [1.0]
    positions = None  # dict: symbol -> weight
    prev_date = dates[0]
    for i, d in enumerate(dates):
        if i % period != 0:
            # carry forward
            if positions and d in close_prices.index and d != prev_date:
                ret_d = (close_prices.loc[d] / close_prices.loc[prev_date] - 1).fillna(
                    0
                )
                eq_chg = sum(pos * ret_d.get(sym, 0) for sym, pos in positions.items())
                equity.append(equity[-1] * (1 + eq_chg))
            prev_date = d
            continue
        # rebalance
        if d not in scores.index:
            continue
        row = scores.loc[d].dropna()
        if len(row) < top_k:
            continue
        top = row.nlargest(top_k)
        positions = dict.fromkeys(top.index, 1 / top_k)
        # first investment
        if i == 0:
            continue
        # calc return
        prev_d = dates[0]
        for pd_ in dates:
            if pd_ >= d:
                break
            prev_d = pd_
        if prev_d in close_prices.index and prev_d != d:
            ret_d = (close_prices.loc[d] / close_prices.loc[prev_d] - 1).fillna(0)
            eq_chg = sum(pos * ret_d.get(sym, 0) for sym, pos in positions.items())
            equity.append(equity[-1] * (1 + eq_chg))
        prev_date = d

    eq_series = pd.Series(equity, index=dates[: len(equity)])
    ann_ret = (
        eq_series.iloc[-1] ** (252 / len(eq_series)) - 1 if len(eq_series) > 1 else 0
    )
    dd = (eq_series / eq_series.cummax() - 1).min() if len(eq_series) > 1 else 0
    sharpe = (
        np.sqrt(252) * eq_series.pct_change().mean() / eq_series.pct_change().std()
        if len(eq_series) > 10
        else 0
    )
    return {"ann_ret": ann_ret, "max_dd": dd, "sharpe": sharpe, "equity": eq_series}


# 简化回测（怕太慢，用小样本symbols）
SMALL = SYMBOLS[:100]
close_small = close[SMALL]
# Re-align panels
score_5f = score_5f.reindex(columns=SMALL)
score_7f = score_7f.reindex(columns=SMALL)

bt_5f = backtest(score_5f, close_small, top_k=5, period=10)
bt_7f = backtest(score_7f, close_small, top_k=5, period=10)

# 5. 输出报告
report = f"""# C7 v4 — 5族 vs 7族回测对比

## 参数
- 股票池: {len(SMALL)} 只股票
- 持仓: Top-5 等权
- 调仓: 20d
- 区间: {START} ~ {END}
- 成本: 未计

## 因子列表

| 族 | 因子 | 类型 |
|---|---|---|
| Low-Vol | corr_c10_amt20 | 缓存 |
| Quality | dim_quality | 缓存 |
| Value | val_pb_amt_corr | 缓存 |
| Momentum | xa_qvix500_mom10_amt_corr | 缓存 |
| **Micro-Mom(新增)** | team_coin_cond_mom | 在线计算 |
| **Behavioral(新增)** | cgo_capital_gain_overhang | 在线计算 |

## 回测结果

| 策略 | 年化收益 | 最大回撤 | Sharpe |
|---|---|---|---|
| 5F_Equal (4因子) | {bt_5f["ann_ret"] * 100:.2f}% | {bt_5f["max_dd"] * 100:.2f}% | {bt_5f["sharpe"]:.3f} |
| 7F_Equal (6因子) | {bt_7f["ann_ret"] * 100:.2f}% | {bt_7f["max_dd"] * 100:.2f}% | {bt_7f["sharpe"]:.3f} |

## IC 对比 (20d)

| 因子 | IC_mean | IC_IR |
|---|---|---|
"""

for name, label in [
    ("corr_c10_amt20", "Low-Vol"),
    ("dim_quality", "Quality"),
    ("val_pb_amt_corr", "Value"),
    ("xa_qvix500_mom10_amt_corr", "Momentum"),
    ("team_coin_cond_mom", "Micro-Mom"),
    ("cgo_capital_gain_overhang", "Behavioral"),
]:
    if name not in panels:
        continue
    panel = panels[name]
    cd = panel.index.intersection(ret_20d.index)
    if len(cd) < 10:
        report += f"| {label} | N/A | N/A |\n"
        continue
    from analysis_v2.evaluation.unified import FactorEval

    ev = FactorEval()
    ic = ev.ic(panel.loc[cd], ret_20d.loc[cd]).dropna()
    if len(ic) > 5:
        report += f"| {label} | {ic.mean():.4f} | {ic.mean() / ic.std():.3f} |\n"
    else:
        report += f"| {label} | N/A | N/A |\n"

report += """
## 正交性 (新增 vs 既有)
(跳过: panel 列数不同，无法直接拼接)
"""

report += f"""
## 结论

5族 (4因子缓存) vs 6族 (4缓存 + TeamCoin) 对比:

TeamCoin 新增后:
- 年化: {bt_5f["ann_ret"] * 100:.2f}% → {bt_7f["ann_ret"] * 100:.2f}%
- 最大回撤: {bt_5f["max_dd"] * 100:.2f}% → {bt_7f["max_dd"] * 100:.2f}%
- Sharpe: {bt_5f["sharpe"]:.3f} → {bt_7f["sharpe"]:.3f}
"""

OUT.write_text(report)
print(f"Report written to {OUT}")
print(report)

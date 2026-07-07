"""P13_GrowthQualityLowVol 回测 + 与 P4/P6/H2/S1/S16 对比"""
import pandas as pd
import sys
sys.path.insert(0, ".")

from analysis_v2.core import FactorCache
from analysis_v2.backtesting.unified_bt import run_backtest
from analysis_v2.ml.platform.primitives.cross_sectional import build_composite

# 策略配置
STRATEGIES = {
    "P13_GrowthQualityLowVol": {
        "weights": {
            "yoy_eps_q": 0.35,
            "dim_quality": 0.20,
            "prod_amt_std": 0.15,
            "prod_pv_anomaly_std": 0.15,
            "prod_vwap_vol_combo": 0.15,
        },
        "display": "成长质量低波 (新)",
    },
    "P4_BestV5": {
        "weights": {
            "prod_pv_anomaly_std": 0.04,
            "prod_vol_mean_decline": 0.04,
            "prod_close_rank_std": 0.04,
            "prod_vwap_price_std": 0.04,
            "prod_pv_neg_corr_10d": 0.04,
            "prod_amp_vol_std": 0.04,
            "prod_delta_pv_neg_corr": 0.04,
            "prod_close_std": 0.04,
            "prod_ret_amt_std": 0.04,
            "prod_rel_volume_momentum": 0.04,
            "prod_vwap_deviation_decay": 0.04,
            "prod_low_close_var": 0.04,
            "prod_low_volume_var": 0.04,
            "prod_volume_amplitude": 0.04,
            "prod_ret_vol_combo": 0.04,
            "prod_vwap_vol_combo": 0.04,
            "prod_indneut_pv_neg_corr": 0.04,
            "prod_indneut_price_momentum": 0.04,
            "prod_indneut_ret_vol": 0.04,
            "prod_vol_exchange_ratio": 0.06,
            "prod_fund_flow_corr": 0.06,
        },
        "display": "最佳V5 (基准)",
    },
    "P6_SecondSalaryV1": {
        "weights": {
            "prod_low_close_var": 0.30,
            "prod_low_volume_var": 0.25,
            "prod_low_turnover_20d": 0.25,
            "prod_close_rank_std": 0.20,
        },
        "display": "第二工资V1 (基准)",
    },
    "H2_ProdTop5_Mom60_Rev1y": {
        "weights": {
            "prod_amt_std": 1/7,
            "prod_pv_anomaly_std": 1/7,
            "prod_indneut_ret_amt_std": 1/7,
            "prod_vwap_vol_combo": 1/7,
            "prod_intraday_ret_std": 1/7,
            "mom60": 1/7,
            "reversal_1y": 1/7,
        },
        "display": "H2混合 (基准)",
    },
    "S1_YoyOnly": {
        "weights": {"yoy_eps_q": 1.0},
        "display": "纯成长 (基准)",
    },
    "S16_QualityGrowth": {
        "weights": {"dim_quality": 0.60, "yoy_eps_q": 0.40},
        "display": "品质增长 (基准)",
    },
    "MarketEqualWeight": {
        "weights": {},
        "display": "等权市场",
    },
}

START, END = "2023-01-01", "2026-07-01"
TOP_K = 30
HOLD_DAYS = 20
COST_BP = 10

cache = FactorCache()
close = cache.load_market_panel(START, END)["close"]

all_factor_names = set()
for cfg in STRATEGIES.values():
    all_factor_names.update(cfg["weights"].keys())
all_factor_names.discard("")  # market ew has no factors

print(f"加载 {len(all_factor_names)} 个因子...")
panels = cache.get_many(list(all_factor_names), START, END)

results = []
for name, cfg in STRATEGIES.items():
    display = cfg["display"]
    weights = cfg["weights"]
    if not weights:
        # 等权市场: 全部持仓
        close_pct = close.pct_change()
        daily_ret = close_pct.mean(axis=1)
        cum = (1 + daily_ret).cumprod()
        total_ret = cum.iloc[-1] - 1
        ann_ret = (1 + total_ret) ** (252 / len(daily_ret)) - 1
        mdd = (cum / cum.cummax() - 1).min()
        sharpe = daily_ret.mean() / daily_ret.std() * (252 ** 0.5)
        calmar = ann_ret / abs(mdd) if mdd != 0 else 0
        class FakeResult:
            sharpe = sharpe
            annual_return = ann_ret
            max_drawdown = mdd
            calmar = calmar
            n_rebalances = 0
        r = FakeResult()
        results.append((display, name, r))
        print(f"  {display}: Sharpe={r.sharpe:.3f}  AnnRet={r.annual_return:+.2%}  MDD={r.max_drawdown:+.2%}")
        continue

    avail = {k: v for k, v in panels.items() if k in weights}
    missing = set(weights) - set(avail)
    if missing:
        print(f"  {display}: 缺少因子 {missing}, 跳过")
        continue

    composite = build_composite(avail, {k: weights[k] for k in avail}, close=close)

    r = run_backtest(
        mode="topk", close=close, factor=composite,
        top_k=TOP_K, hold_days=HOLD_DAYS, cost_bp=COST_BP,
        execution_lag_days=1, min_stocks=5,
    )
    results.append((display, name, r))
    print(f"  {display}: Sharpe={r.sharpe:.3f}  AnnRet={r.annual_return:+.2%}  MDD={r.max_drawdown:+.2%}")


print("\n" + "=" * 90)
print(f"排名 | 策略 | Sharpe | 年化收益 | 最大回撤 | Calmar | 换手率 | 换仓次数")
print("=" * 90)
sorted_res = sorted(results, key=lambda x: x[2].sharpe, reverse=True)
for rank, (display, name, r) in enumerate(sorted_res, 1):
    turnover = getattr(r, 'turnover', None)
if turnover is None:
    turnover_str = "N/A"
else:
    turnover_str = f"{turnover:>7.2%}"
n_reb = getattr(r, 'n_rebalances', 0)
print(f"{rank:>3d}  | {display:20s} | {r.sharpe:>6.3f} | {r.annual_return:>+7.2%} | {r.max_drawdown:>+7.2%} | {r.calmar:>6.3f} | {turnover_str} | {n_reb:>4d}")

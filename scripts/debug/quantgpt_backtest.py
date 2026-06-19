"""QuantGPT 最强因子组合回测脚本

策略: 
  1. 从 factor_ic.csv 选择 csi500 中 IC > 0.015 的因子
  2. 每周按因子等权合成 alpha score
  3. Top 50 多头等权持仓，周频调仓
  4. 自主研发计算，不依赖 vectorbt（避免依赖冲突）
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

QUANTGPT_OUTPUT = Path("/Users/fengzhi/Downloads/git2/QuantGPT/output")
POOL = "csi500"
DATA_DIR = QUANTGPT_OUTPUT / f"v2_factors_weekly_{POOL}"
OUTPUT_DIR = PROJECT_ROOT / "output" / "research" / "quantgpt_backtest"
N_TOP = 50
COMMISSION = 0.0003
INITIAL_CAPITAL = 1_000_000
IC_THRESHOLD = 0.015

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================================
# Step 1: Load data
# =====================================================================
logger.info("=" * 60)
logger.info("[1/5] 加载 csi500 因子数据")
logger.info("=" * 60)

chunks = []
for f in sorted(DATA_DIR.iterdir()):
    if not f.name.endswith(".csv") or "manifest" in f.name:
        continue
    df = pd.read_csv(f)
    if "stock_id" not in df.columns and "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "stock_id"})
    df["stock_id"] = df["stock_id"].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    chunks.append(df)

full = pd.concat(chunks, ignore_index=True)
full = full.drop_duplicates(subset=["stock_id", "date"], keep="last")
full = full.sort_values(["date", "stock_id"]).reset_index(drop=True)

meta = {"stock_id", "date", "pchg", "open", "high", "low", "close", "volume", "amount"}
factor_cols_all = sorted(set(full.columns) - meta)
logger.info(" 原始因子: %d 个, 数据: %d 行, %d 股票, %d 周",
            len(factor_cols_all), len(full),
            full["stock_id"].nunique(), full["date"].nunique())

# =====================================================================
# Step 2: 筛选最强因子
# =====================================================================
logger.info("")
logger.info("=" * 60)
logger.info("[2/5] 计算因子 IC 并筛选 (IC ≥ %.3f)", IC_THRESHOLD)
logger.info("=" * 60)

good_cols = [fc for fc in factor_cols_all if full[fc].isna().mean() < 0.50]
logger.info(" 缺失率 < 50%%: %d 个", len(good_cols))

ic_data = []
for fc in good_cols:
    ic_list = []
    for date, g in full.groupby("date", sort=True):
        c = g[[fc, "pchg"]].dropna()
        if len(c) < 10:
            continue
        r, _ = stats.spearmanr(c[fc], c["pchg"])
        if not np.isnan(r):
            ic_list.append(r)
    ic_mean = float(np.mean(ic_list)) if ic_list else 0.0
    ic_data.append({"factor": fc, "ic_mean": ic_mean})

ic_df = pd.DataFrame(ic_data).sort_values("ic_mean", ascending=False)
selected = ic_df[ic_df["ic_mean"] >= IC_THRESHOLD].copy()
selected_cols = selected["factor"].tolist()
logger.info("  IC ≥ %.3f: %d 个因子", IC_THRESHOLD, len(selected_cols))
for _, r in selected.iterrows():
    logger.info("    [%.4f] %s", r["ic_mean"], r["factor"])

# =====================================================================
# Step 3: 构建 alpha score
# =====================================================================
logger.info("")
logger.info("=" * 60)
logger.info("[3/5] 构建 alpha score（等权截面排名合成）")
logger.info("=" * 60)

rank_list = []
for fc in selected_cols:
    rank_list.append(full.groupby("date", sort=True)[fc].rank(pct=True).fillna(0.5))
full["alpha"] = sum(rank_list) / len(rank_list)

# =====================================================================
# Step 4: 手动回测
# =====================================================================
logger.info("")
logger.info("=" * 60)
logger.info("[4/5] 手动回测 (Top-%d 等权周频调仓)", N_TOP)
logger.info("=" * 60)

# 构建 pivot
alpha_wide = full.pivot_table(index="date", columns="stock_id", values="alpha", aggfunc="first")
close_wide = full.pivot_table(index="date", columns="stock_id", values="close", aggfunc="first")

# 确保 close 有值
close_wide = close_wide.ffill().dropna(axis=1, how="all")

common = close_wide.columns.intersection(alpha_wide.columns)
close_wide = close_wide[common]
alpha_wide = alpha_wide[common]
common_idx = close_wide.index.intersection(alpha_wide.index)
close_wide = close_wide.loc[common_idx]
alpha_wide = alpha_wide.loc[common_idx]

portfolio_values = [INITIAL_CAPITAL]
dates_list = [common_idx[0]]
holdings_list = []

for i in range(1, len(common_idx)):
    prev_date = common_idx[i - 1]
    curr_date = common_idx[i]
    
    # 上周五的 alpha 信号决定本周持仓
    prev_alpha = alpha_wide.loc[prev_date]
    top_stocks = prev_alpha.dropna().sort_values(ascending=False).head(N_TOP).index.tolist()
    
    if not top_stocks:
        portfolio_values.append(portfolio_values[-1])
        holdings_list.append([])
        dates_list.append(curr_date)
        continue
    
    # 本周收益 = 持仓股票本周收益的等权平均
    prev_prices = close_wide.loc[prev_date, top_stocks]
    curr_prices = close_wide.loc[curr_date, top_stocks]
    
    # 有些股票本周可能没有价格
    valid = prev_prices.notna() & curr_prices.notna()
    valid_stocks = prev_prices[valid].index.tolist()
    
    if not valid_stocks:
        portfolio_values.append(portfolio_values[-1])
        holdings_list.append([])
        dates_list.append(curr_date)
        continue
    
    p_prev = prev_prices[valid_stocks].values.astype(float)
    p_curr = curr_prices[valid_stocks].values.astype(float)
    stock_returns = p_curr / p_prev - 1
    
    # 扣除佣金（双边：买入 + 卖出，每周换手一次）
    turnover_cost = COMMISSION * 2
    portfolio_return = np.mean(stock_returns) - turnover_cost
    
    new_value = portfolio_values[-1] * (1 + portfolio_return)
    portfolio_values.append(new_value)
    holdings_list.append(valid_stocks)
    dates_list.append(curr_date)

# =====================================================================
# Step 5: 业绩分析
# =====================================================================
logger.info("")
logger.info("=" * 60)
logger.info("[5/5] 业绩分析")
logger.info("=" * 60)

returns = pd.Series(
    [portfolio_values[i] / portfolio_values[i-1] - 1 for i in range(1, len(portfolio_values))],
    index=dates_list[1:],
    name="strategy_return"
)

# 基准: CSI500 等权
benchmark_cols = close_wide.columns
benchmark_ret = close_wide.pct_change().mean(axis=1).fillna(0)
benchmark_ret = benchmark_ret.loc[returns.index]
benchmark_ret.name = "benchmark_return"

# 超额收益
excess = returns - benchmark_ret

# ---- 关键指标 ----
total_return = portfolio_values[-1] / portfolio_values[0] - 1
n_years = len(returns) / 52
annual_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0
volatility = returns.std() * np.sqrt(52)
sharpe = (returns.mean() * 52) / volatility if volatility > 0 else 0

# 最大回撤
cum_max = np.maximum.accumulate(portfolio_values)
drawdowns = portfolio_values / cum_max - 1
max_dd = drawdowns.min()

# Calmar
calmar = annual_return / abs(max_dd) if max_dd != 0 else 0

# 胜率
win_rate = (returns > 0).mean()

# 年化 Alpha / Beta / IR
# 回归: strategy_ret = alpha + beta * benchmark_ret
from scipy import stats as sp_stats
slope, intercept, r_value, p_value, std_err = sp_stats.linregress(benchmark_ret.dropna(), returns.loc[benchmark_ret.dropna().index])
beta = slope
alpha_annual = intercept * 52  # 周化 alpha 转年化
tracking_error = excess.std() * np.sqrt(52)
info_ratio = (excess.mean() * 52) / tracking_error if tracking_error > 0 else 0

# 逐年收益
returns_df = returns.to_frame("strategy")
returns_df["benchmark"] = benchmark_ret
returns_df["excess"] = excess
returns_df["year"] = returns.index.year
yearly = returns_df.groupby("year").agg(
    strategy=("strategy", lambda x: (x + 1).prod() - 1),
    benchmark=("benchmark", lambda x: (x + 1).prod() - 1),
    excess=("excess", lambda x: (x + 1).prod() - 1),
)

logger.info("")
logger.info("=" * 60)
logger.info("最终回测结果")
logger.info("=" * 60)
logger.info("  总收益率:          %.2f%%", total_return * 100)
logger.info("  年化收益率:        %.2f%%", annual_return * 100)
logger.info("  年化波动率:        %.2f%%", volatility * 100)
logger.info("  夏普比率:          %.2f", sharpe)
logger.info("  最大回撤:          %.2f%%", abs(max_dd) * 100)
logger.info("  Calmar比率:        %.2f", calmar)
logger.info("  胜率:              %.2f%%", win_rate * 100)
logger.info("  Alpha (年化):      %.2f%%", alpha_annual * 100)
logger.info("  Beta:              %.2f", beta)
logger.info("  信息比率:          %.2f", info_ratio)
logger.info("  跟踪误差:          %.2f%%", tracking_error * 100)
logger.info("")

logger.info("逐年收益:")
for yr, row in yearly.iterrows():
    logger.info("  %d: 策略=%.2f%%, 基准=%.2f%%, 超额=%.2f%%",
                yr, row["strategy"] * 100, row["benchmark"] * 100, row["excess"] * 100)

# =====================================================================
# 保存
# =====================================================================
pd.DataFrame({"portfolio_value": portfolio_values, "date": [d.date() for d in dates_list]}).to_csv(
    OUTPUT_DIR / "equity_curve.csv", index=False)
returns.to_csv(OUTPUT_DIR / "weekly_returns.csv")
benchmark_ret.to_csv(OUTPUT_DIR / "benchmark_returns.csv")
excess.to_csv(OUTPUT_DIR / "excess_returns.csv")
yearly.to_csv(OUTPUT_DIR / "yearly_returns.csv")
selected.to_csv(OUTPUT_DIR / "selected_factors.csv", index=False)

summary = {
    "pool": POOL,
    "n_factors_used": len(selected_cols),
    "n_stocks_avg": int(full["stock_id"].nunique()),
    "n_trading_weeks": len(returns),
    "top_n": N_TOP,
    "commission": COMMISSION,
    "ic_threshold": IC_THRESHOLD,
    "total_return_pct": round(total_return * 100, 2),
    "annual_return_pct": round(annual_return * 100, 2),
    "annual_volatility_pct": round(volatility * 100, 2),
    "sharpe_ratio": round(sharpe, 4),
    "max_drawdown_pct": round(abs(max_dd) * 100, 2),
    "calmar_ratio": round(calmar, 4),
    "win_rate_pct": round(win_rate * 100, 2),
    "alpha_annual_pct": round(alpha_annual * 100, 2),
    "beta": round(beta, 4),
    "information_ratio": round(info_ratio, 4),
    "tracking_error_pct": round(tracking_error * 100, 2),
    "factors": selected_cols,
}
with open(OUTPUT_DIR / "backtest_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

logger.info("")
logger.info("回测结果已保存至: %s", OUTPUT_DIR)

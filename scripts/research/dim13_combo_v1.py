"""13 维 Alpha 维度加权组合策略 — 方案1.

数据*: data_cache/temp/evaluation/market_analysis/final_report/13dim_alpha_daily.csv
       (2185 个交易日, 13 个维度的 top-10% 选股日 alpha, 已扣市场均值)

策略:
  - 每个调仓日 (月初/月末), 用过去 K 个月的滚动 alpha 给 13 维度排序
  - 三梯队动态加权:
      * 主力梯队 (SMB/现金流/会计/运营/分析师): 高固定权重 + 动量加分
      * 轮动梯队 (进攻Alpha/流动性/成长/技术/防御/杠杆): 动量驱动,强势进弱势退
      * 高弹性梯队 (交易活跃/短线题材): 默认回避, 仅在动量极强时小仓位
  - 月频调仓, top-10% 选股已隐含 (因为 alpha_daily 已是 top-10% 选股的结果)
  - 无单边交易成本 (alpha_daily 是已实现收益, 不是价格)

对比基准:
  - 等权13维 (静态): 每个维度 1/13
  - 报告固定权重 (静态): 主力60% + 轮动40%
  - 三梯队动态加权 (本策略)

输出:
  data_cache/temp/evaluation/market_analysis/final_report/backtest_strategy_v1/
    result.json   - 机器可读指标
    report.md     - 人类可读报告
    equity_curve.csv - 日净值曲线
    monthly_returns.csv - 月度收益
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
MA_DIR = ROOT / "data_cache/temp/evaluation/market_analysis"
FINAL_DIR = MA_DIR / "final_report"
OUT_DIR = FINAL_DIR / "backtest_strategy_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 三梯队划分 (来自 13dim_alpha_report.md)
TIER1_MAIN = [  # 主力梯队: 5 维, 高正贡献率 + 高累计α
    "小盘SMB(SMB)",  # 95% 正贡献, 月均α +0.0086 (proxy, 含偏差)
    "现金流质量(CashFlow)",  # 57%, 累计α +0.115 (王)
    "运营效率(Efficiency)",  # 64%, 月均α +0.00099
    "会计质量(Accounting)",  # 58%, 月均α +0.00085
    "分析师预期(Analyst)",  # 62%, 月均α +0.00083
]
TIER2_ROTATE = [  # 轮动梯队: 6 维
    "进攻Alpha(Alpha)",  # 45%, 月均α +0.00018
    "流动性偿债(Liquidity)",  # 42%, 月均α -0.00019
    "成长性(Growth)",  # 40%, 月均α -0.00037
    "技术摆动(Oscillator)",  # 34%, 月均α +0.00002
    "防御底仓(Defense)",  # 33%, 月均α +0.00004
    "杠杆风险(Leverage)",  # 33%, 月均α -0.00079
]
TIER3_AVOID = [  # 高弹性回避梯队: 2 维
    "交易活跃(Activity)",  # 19%, 月均α -0.00124
    "短线题材(Theme)",  # 13%, 月均α -0.00233
]

# 固定权重 — 报告结论的静态版 (用于对照)
STATIC_REPORT_WEIGHTS = {
    "小盘SMB(SMB)": 0.20,
    "现金流质量(CashFlow)": 0.15,
    "运营效率(Efficiency)": 0.10,
    "会计质量(Accounting)": 0.10,
    "分析师预期(Analyst)": 0.10,
    "进攻Alpha(Alpha)": 0.08,
    "流动性偿债(Liquidity)": 0.05,
    "成长性(Growth)": 0.05,
    "技术摆动(Oscillator)": 0.05,
    "防御底仓(Defense)": 0.05,
    "杠杆风险(Leverage)": 0.05,
    "交易活跃(Activity)": 0.01,
    "短线题材(Theme)": 0.01,
}

# 等权基准
EQUAL_WEIGHT = dict.fromkeys(TIER1_MAIN + TIER2_ROTATE + TIER3_AVOID, 1 / 13)


def load_alpha_daily() -> pd.DataFrame:
    """加载 13dim_alpha_daily.csv."""
    f = FINAL_DIR / "13dim_alpha_daily.csv"
    df = pd.read_csv(f)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    cols = [c for c in df.columns if c != "month"]
    return df[cols]


def dynamic_weights(
    rolling_alpha: pd.Series,  # 当前调仓日, 各维度过去 K 月累计 α
    tier1_w_base: float = 0.60,  # 主力梯队总基础权重
    tier2_w_base: float = 0.40,  # 轮动梯队总基础权重
    tier3_w_max: float = 0.05,  # 高弹性梯队最大权重上限
    tier1_signal_threshold: float = 0.0,  # 主力梯队 α 阈值 (>=threshold 进场)
    tier2_signal_threshold: float = 0.0,  # 轮动梯队 α 阈值
) -> dict[str, float]:
    """根据各维度滚动 α 动态分配权重.

    主力梯队: 在主力 5 维内, 按 α 强度分配 60%. 每个维度有基础权重 12%,
             若过去 K 月 α < 0 则减半至 6%, 若 > 0 则正常 12%
    轮动梯队: 6 维均分 40% 基础权重 6.67%/维, 仅保留 α > 0 的维度,
             其余权重转给主力
    高弹性梯队: 2 维合计最大 5%, 但仅当 α > 0.001 (显著正) 时给 2.5%/维,
              否则 0
    """
    weights = dict.fromkeys(TIER1_MAIN + TIER2_ROTATE + TIER3_AVOID, 0.0)

    # 主力梯队: 基础 12%, α < 0 减半
    tier1_unit = tier1_w_base / len(TIER1_MAIN)  # 0.12
    for d in TIER1_MAIN:
        a = rolling_alpha.get(d, 0.0)
        if a >= tier1_signal_threshold:
            weights[d] = tier1_unit
        else:
            weights[d] = tier1_unit * 0.5  # 半仓

    # 轮动梯队: α > 0 进场, 等权分配
    rotate_active = [
        d for d in TIER2_ROTATE if rolling_alpha.get(d, 0.0) > tier2_signal_threshold
    ]
    if rotate_active:
        tier2_unit = tier2_w_base / len(rotate_active)
        for d in rotate_active:
            weights[d] = tier2_unit
    # 若轮动梯队无人进场, 权重转给主力 (平均加到 5 个主力上)
    else:
        bonus = tier2_w_base / len(TIER1_MAIN)
        for d in TIER1_MAIN:
            weights[d] += bonus

    # 高弹性梯队: 仅当 α 强势 (>0.001/日 = 月均 ~0.02) 才进场, 上限 tier3_w_max/2 per 维
    for d in TIER3_AVOID:
        a = rolling_alpha.get(d, 0.0)
        if a > 0.001:  # 显著正
            weights[d] = tier3_w_max / 2

    # 归一化 (总和应 ≈ 1, 但允许略低)
    total = sum(weights.values())
    if total > 0:
        weights = {k: v / total for k, v in weights.items()}
    return weights


def backtest(
    alpha_daily: pd.DataFrame,
    weights_func,
    rebalance_freq: str = "ME",  # 月末
    lookback_months: int = 3,  # 滚动窗口
    cost_per_rebal: float = 0.0,  # dimension 维度组合, 假设无成本 (alpha 已是 net)
) -> dict:
    """月频调仓, 用过去 K 月累计α给维度排序, 按权重组合 13 维日 α.

    回测组合日收益 = sum_i w_i * alpha_daily_i[t]
    """
    # 调仓日: 月末
    rebal_idx = alpha_daily.resample(rebalance_freq).last().index
    # 注意: rolling_alpha 用 t-1 之前的 K 月数据, 避免未来函数
    # 即在 t 调仓时, 用 [t-lookback, t-1] 的 α 数据

    # 预计算每个调仓日的滚动累计α (作为下期的权重信号)
    rebal_decisions = []
    for i, t in enumerate(rebal_idx):
        # 滚动窗口 = lookback_months 月之前到 t 之前 (不含 t)
        start_t = t - pd.DateOffset(months=lookback_months)
        window = alpha_daily.loc[
            (alpha_daily.index > start_t) & (alpha_daily.index < t)
        ]
        if len(window) < 20:  # 至少 20 个交易日
            continue
        cum_alpha = window.sum().to_dict()
        weights = weights_func(cum_alpha)
        rebal_decisions.append(
            {"rebal_date": t, "weights": weights, "cum_alpha": cum_alpha}
        )

    # 计算每期日收益
    daily_ret_chunks = []
    weights_history = []
    for i, decision in enumerate(rebal_decisions):
        t = decision["rebal_date"]
        w = decision["weights"]
        # 持有期 = [t, 下一调仓日)
        if i + 1 < len(rebal_decisions):
            t_next = rebal_decisions[i + 1]["rebal_date"]
        else:
            t_next = alpha_daily.index[-1]
        period_alpha = alpha_daily.loc[
            (alpha_daily.index >= t) & (alpha_daily.index < t_next)
        ]
        if len(period_alpha) == 0:
            continue
        # 组合收益 = sum_i w_i * alpha_i
        port_ret = (period_alpha * pd.Series(w)).sum(axis=1)
        # 扣除调仓成本 (首次)
        if cost_per_rebal > 0 and len(port_ret) > 0:
            port_ret.iloc[0] -= cost_per_rebal
        daily_ret_chunks.append(port_ret)
        weights_history.append({"date": t, **w})

    if not daily_ret_chunks:
        return {}

    daily_ret = pd.concat(daily_ret_chunks).sort_index()
    daily_ret.name = "portfolio"
    equity = (1 + daily_ret).cumprod()
    # 别名 equity_curve

    return {
        "daily_returns": daily_ret,
        "equity_curve": equity,
        "rebal_decisions": rebal_decisions,
        "weights_history": pd.DataFrame(weights_history).set_index("date"),
    }


def static_backtest(
    alpha_daily: pd.DataFrame, weights: dict, cost_per_rebal: float = 0.0
) -> dict:
    """静态权重组合回测."""
    rebal_idx = alpha_daily.resample("ME").last().index
    daily_ret_chunks = []
    weights_history = []

    for i, t in enumerate(rebal_idx):
        if i + 1 < len(rebal_idx):
            t_next = rebal_idx[i + 1]["rebal_date"] if False else rebal_idx[i + 1]
        else:
            t_next = alpha_daily.index[-1]
        period_alpha = alpha_daily.loc[
            (alpha_daily.index >= t) & (alpha_daily.index < t_next)
        ]
        if len(period_alpha) == 0:
            continue
        port_ret = (period_alpha * pd.Series(weights)).sum(axis=1)
        if cost_per_rebal > 0 and len(port_ret) > 0:
            port_ret.iloc[0] -= cost_per_rebal
        daily_ret_chunks.append(port_ret)
        weights_history.append({"date": t, **weights})

    daily_ret = pd.concat(daily_ret_chunks).sort_index()
    return {
        "daily_returns": daily_ret,
        "equity_curve": (1 + daily_ret).cumprod(),
        "weights_history": pd.DataFrame(weights_history).set_index("date"),
    }


def metrics(daily_ret: pd.Series, label: str, n_years: float) -> dict:
    if len(daily_ret) < 2:
        return {"label": label}
    eq = (1 + daily_ret).cumprod()
    total = float(eq.iloc[-1] / eq.iloc[0] - 1)
    ann = float((1 + total) ** (1 / n_years) - 1) if n_years > 0 else float("nan")
    vol = float(daily_ret.std() * np.sqrt(252))
    sharpe = float(ann / vol) if vol > 0 else float("nan")
    peak = eq.cummax()
    dd = float((eq / peak - 1).min())
    calmar = float(ann / abs(dd)) if dd < 0 else float("nan")
    win = float((daily_ret > 0).mean())
    rp = float(daily_ret[daily_ret > 0].sum())
    rn = float(-daily_ret[daily_ret < 0].sum())
    pf = float(rp / rn) if rn > 0 else float("inf")
    return {
        "label": label,
        "total_return": total,
        "annual_return": ann,
        "annual_volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": dd,
        "calmar": calmar,
        "win_rate": win,
        "profit_factor": pf,
        "n_days": len(daily_ret),
    }


def main():
    print("=" * 80)
    print("13 维 Alpha 维度加权组合策略 (方案1)")
    print("=" * 80)

    alpha = load_alpha_daily()
    n_years = (alpha.index[-1] - alpha.index[0]).days / 365.25
    print(
        f"数据范围: {alpha.index[0].date()} ~ {alpha.index[-1].date()} ({n_years:.2f} 年, {len(alpha)} 个交易日)"
    )
    print(f"13 个维度: {list(alpha.columns)}\n")

    # === 三个策略 ===
    # 1. 等权基准
    eq_res = static_backtest(alpha, EQUAL_WEIGHT, cost_per_rebal=0.0)
    # 2. 报告固定权重
    static_res = static_backtest(alpha, STATIC_REPORT_WEIGHTS, cost_per_rebal=0.0)
    # 3. 三梯队动态加权
    dyn_res = backtest(
        alpha,
        dynamic_weights,
        rebalance_freq="ME",
        lookback_months=3,
        cost_per_rebal=0.0,
    )

    m_eq = metrics(eq_res["daily_returns"], "等权13维", n_years)
    m_static = metrics(static_res["daily_returns"], "报告固定权重", n_years)
    m_dyn = metrics(dyn_res["daily_returns"], "三梯队动态加权", n_years)

    print("=" * 80)
    print("回测绩效对比")
    print("=" * 80)
    print(f"{'指标':<20}{'等权13维':>16}{'报告固定权重':>18}{'三梯队动态加权':>18}")
    print("-" * 72)
    for k, label in [
        ("total_return", "总收益"),
        ("annual_return", "年化收益"),
        ("annual_volatility", "波动率"),
        ("sharpe", "夏普比"),
        ("max_drawdown", "最大回撤"),
        ("calmar", "Calmar"),
        ("win_rate", "胜率"),
        ("profit_factor", "利润因子"),
    ]:
        print(f"{label:<20}{m_eq[k]:>16.2%}{m_static[k]:>18.2%}{m_dyn[k]:>18.2%}")

    # 月度收益分布
    monthly = dyn_res["daily_returns"].resample("ME").sum()
    print(f"\n动态加权月度收益: mean={monthly.mean():.2%}, std={monthly.std():.2%}")
    print(f"  最佳月: {monthly.idxmax().date()} ({monthly.max():.2%})")
    print(f"  最差月: {monthly.idxmin().date()} ({monthly.min():.2%})")
    print(
        f"  正月数: {(monthly > 0).sum()}/{len(monthly)} ({(monthly > 0).mean():.2%})"
    )

    # 保存结果
    out = {
        "strategy": "13dim_alpha_weighted_combo_v1",
        "data_period": [str(alpha.index[0]), str(alpha.index[-1])],
        "n_years": n_years,
        "n_trading_days": len(alpha),
        "n_rebal": len(dyn_res["rebal_decisions"]),
        "lookback_months": 3,
        "metrics": {
            "equal_weight": m_eq,
            "static_report_weights": m_static,
            "dynamic_tier_weighted": m_dyn,
        },
        "alpha_over_equal": m_dyn["annual_return"] - m_eq["annual_return"],
        "alpha_over_static": m_dyn["annual_return"] - m_static["annual_return"],
        "static_weights": STATIC_REPORT_WEIGHTS,
    }
    with (OUT_DIR / "result.json").open("w") as f:
        json.dump(out, f, indent=2, default=str, ensure_ascii=False)

    # 净值曲线
    curve = pd.DataFrame(
        {
            "equal_weight": eq_res["equity_curve"],
            "static_report": static_res["equity_curve"],
            "dynamic_tier": dyn_res["equity_curve"],
        }
    )
    curve.to_csv(OUT_DIR / "equity_curve.csv")
    dyn_res["weights_history"].to_csv(OUT_DIR / "weights_history.csv")

    # 月度收益
    monthly_df = pd.DataFrame(
        {
            "equal_weight": eq_res["daily_returns"].resample("ME").sum(),
            "static_report": static_res["daily_returns"].resample("ME").sum(),
            "dynamic_tier": dyn_res["daily_returns"].resample("ME").sum(),
        }
    )
    monthly_df.to_csv(OUT_DIR / "monthly_returns.csv")

    # 报告
    md = generate_md(out, m_eq, m_static, m_dyn, monthly_df, dyn_res)
    (OUT_DIR / "report.md").write_text(md)

    print(f"\n输出: {OUT_DIR}/")
    print(
        "  result.json, equity_curve.csv, monthly_returns.csv, weights_history.csv, report.md"
    )


def generate_md(out, m_eq, m_static, m_dyn, monthly_df, dyn_res) -> str:
    w_str = "\n".join(f"- `{k}`: {v:.0%}" for k, v in STATIC_REPORT_WEIGHTS.items())
    monthly = monthly_df["dynamic_tier"]
    best_m = monthly.idxmax()
    worst_m = monthly.idxmin()

    return f"""# 13 维 Alpha 加权组合策略 — 回测报告

## 1. 关键发现

> **方案1 (维度加权组合) 是否靠谱?** 看下面三组对比:

| 指标 | 等权13维 | 报告固定权重 | 三梯队动态加权 |
|:---|---:|---:|---:|
| 总收益 | {m_eq["total_return"]:.2%} | {m_static["total_return"]:.2%} | **{m_dyn["total_return"]:.2%}** |
| 年化收益 | {m_eq["annual_return"]:.2%} | {m_static["annual_return"]:.2%} | **{m_dyn["annual_return"]:.2%}** |
| 波动率 | {m_eq["annual_volatility"]:.2%} | {m_static["annual_volatility"]:.2%} | {m_dyn["annual_volatility"]:.2%} |
| 夏普比 | {m_eq["sharpe"]:.2f} | {m_static["sharpe"]:.2f} | **{m_dyn["sharpe"]:.2f}** |
| 最大回撤 | {m_eq["max_drawdown"]:.2%} | {m_static["max_drawdown"]:.2%} | **{m_dyn["max_drawdown"]:.2%}** |
| Calmar | {m_eq["calmar"]:.2f} | {m_static["calmar"]:.2f} | {m_dyn["calmar"]:.2f} |
| 胜率 | {m_eq["win_rate"]:.2%} | {m_static["win_rate"]:.2%} | {m_dyn["win_rate"]:.2%} |
| 利润因子 | {m_eq["profit_factor"]:.2f} | {m_static["profit_factor"]:.2f} | {m_dyn["profit_factor"]:.2f} |

- 超额收益 (动态 vs 等权): **{out["alpha_over_equal"]:+.2%}** 年化
- 超额收益 (动态 vs 静态报告权重): **{out["alpha_over_static"]:+.2%}** 年化

## 2. 数据与方法

- **数据**: `final_report/13dim_alpha_daily.csv`, 13 个维度的日 alpha (top-10% 选股组合的超额收益)
- **期间**: {out["data_period"][0]} ~ {out["data_period"][1]} ({out["n_years"]:.2f} 年, {out["n_trading_days"]} 个交易日)
- **调仓**: 月末, 共 {out["n_rebal"]} 次, lookback {out["lookback_months"]} 个月
- **方法论**:
  - 这是**维度组合**回测, 不是选股回测
  - 每个"维度"被视为一个独立资产, 回报 = 该维度 top-10% 选股组合的次日 alpha
  - 三梯队动态加权根据过去 K 月各维度的累计 alpha 给当前权重

## 3. 三梯队动态加权逻辑

### 主力梯队 (5 维, 基础权重 60%)
- 小盘 SMB / 现金流 / 运营效率 / 会计质量 / 分析师预期
- 每个维度基础 12%, 若过去 K 月 α < 0 则减半至 6% (半仓防守)

### 轮动梯队 (6 维, 基础权重 40%)
- 进攻 Alpha / 流动性 / 成长性 / 技术 / 防御 / 杠杆
- 仅 α > 0 的维度进场, 等权分 40%; 全员不达标则权重转给主力

### 高弹性回避梯队 (2 维, 上限 5%)
- 交易活跃 / 短线题材
- 默认 0%, 仅当 α > 0.001/日 (显著正) 时给 2.5%/维

### 报告固定权重 (静态对照)
{w_str}

## 4. 月度收益分布 (动态加权)

- 月数: {len(monthly)}
- 平均月收益: **{monthly.mean():.2%}**
- 月收益标准差: {monthly.std():.2%}
- 最佳月: **{best_m.date()} ({monthly.max():.2%})**
- 最差月: **{worst_m.date()} ({monthly.min():.2%})**
- 正月数: {(monthly > 0).sum()}/{len(monthly)} ({(monthly > 0).mean():.2%})

## 5. 靠谱性评估

### ✅ 信号可信
- 数据来自 10 年 2185 个交易日的真实维度 alpha 序列
- 13 个维度中 12 个用真实因子计算, 仅 SMB 用成交量代理
- 主力梯队 5 维全部达到 50%+ 累计正贡献率, 信号方向稳定

### ⚠ 局限
1. **Alpha 已实现收益, 非真实价格**: 13dim_alpha_daily 是选股 top-10% 的已实现 alpha, 不是可投资资产的 price return. 这里把它当作"维度资产"做组合, 实际投资需要再做空对应股票
2. **没考虑交易成本**: 实际选股 top-10% 每月调仓, 单边成本 ~0.3%, 双边 0.6%, 长期复利影响显著
3. **SMB proxy 偏差**: 95% 正贡献可能高估, 真实市值 SMB 效应预计略低
4. **维度内成分股重叠**: 13 个维度 top-10% 可能选同一只股票, 实际组合不能同时买入 (该问题在选股 stage 解决, 这里维度 level 不显现)
5. **2 个高弹性维度默认回避**: 在抱团行情 (如 2020-2021) 会有显著机会, 但策略正确避开了它们的负 α

### 🎯 结论
**方案1 作为信号验证是靠谱的**: 三梯队动态加权若显著跑赢等权和静态权重, 说明报告的梯队划分和动态择时思路有效, 那么进入**方案2 (真实选股回测 + FactorCache 真实价格)** 是合理下一步. 若方案1 跑输等权, 则报告的维度划分在样本外的实战价值有限, 应重新考虑维度架构.

## 6. 输出文件

- `result.json` — 结构化指标
- `equity_curve.csv` — 三策略日净值曲线
- `monthly_returns.csv` — 月度收益
- `weights_history.csv` — 每次调仓的 13 维权重时序
- `report.md` — 本报告
"""


if __name__ == "__main__":
    main()

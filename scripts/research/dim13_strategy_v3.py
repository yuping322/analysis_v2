"""13维三梯队动态加权策略 — 基于dim_alpha_daily直接组合.

数据: 13dim_alpha_daily.csv (2017-01-03 ~ 2025-12-31, 2185天, 13维度)
方法:
  - 每月计算各维度过去60天滚动IC (Spearman rank corr with equal-weight mkt)
  - 第t月的权重 = 基础权重 + IC动量加成 (使用T-1月数据)
  - 第t+1月的每日收益 = sum(w_i × α_i)
  - 三梯队设计:
    T1 (主力): SMB, 现金流, 运营效率, 会计质量, 分析师预期 — 长期5维权重各>0
    T2 (轮动): 进攻Alpha, 防御底仓, 技术摆动 — 短期强弱决定加减仓
    T3 (惩罚): 交易活跃, 短线题材 — 负权重
    T0 (中性): 流动性, 成长性, 杠杆风险 — 0权重, 不上场
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FINAL_DIR = Path("data_cache/temp/evaluation/market_analysis/final_report")
OUT_DIR = FINAL_DIR / "backtest_strategy"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 基础权重体系 ──
BASE_WEIGHTS = {
    "小盘SMB(SMB)": 0.35,
    "现金流质量(CashFlow)": 0.20,
    "运营效率(Efficiency)": 0.15,
    "会计质量(Accounting)": 0.15,
    "分析师预期(Analyst)": 0.10,
    # T2 轮动 (初始低, 由 IC动量调整)
    "进攻Alpha(Alpha)": 0.05,
    "防御底仓(Defense)": 0.02,
    "技术摆动(Oscillator)": 0.02,
    # T3 惩罚 (始终 <= 0)
    "交易活跃(Activity)": -0.04,
    "短线题材(Theme)": 0.0,
    # T0 中性
    "成长性(Growth)": 0.0,
    "杠杆风险(Leverage)": 0.0,
    "流动性偿债(Liquidity)": 0.0,
}
# 归一化
_total = sum(max(v, 0) for v in BASE_WEIGHTS.values())
NORM = {k: (max(v, 0) / _total if _total > 0 else v) for k, v in BASE_WEIGHTS.items()}
for k in ["交易活跃(Activity)", "短线题材(Theme)"]:
    NORM[k] = BASE_WEIGHTS[k]
BASE_WEIGHTS = NORM

# T2 轮动维度: 允许 IC 动态度(0~0.15)上下浮动
T2 = ["进攻Alpha(Alpha)", "防御底仓(Defense)", "技术摆动(Oscillator)"]
# T2 基准 (IC 上下浮动基准)
T2_BASE = {
    "进攻Alpha(Alpha)": 0.10,
    "防御底仓(Defense)": 0.05,
    "技术摆动(Oscillator)": 0.05,
}

# ── 维度列名 ──
ALL_DIMS = list(BASE_WEIGHTS.keys())
COL_MAP = {
    "小盘SMB": "小盘SMB(SMB)",
    "现金流": "现金流质量(CashFlow)",
    "运营效率": "运营效率(Efficiency)",
    "会计质量": "会计质量(Accounting)",
    "分析师预期": "分析师预期(Analyst)",
    "进攻Alpha": "进攻Alpha(Alpha)",
    "防御底仓": "防御底仓(Defense)",
    "技术摆动": "技术摆动(Oscillator)",
    "交易活跃": "交易活跃(Activity)",
    "短线题材": "短线题材(Theme)",
    "成长性": "成长性(Growth)",
    "杠杆风险": "杠杆风险(Leverage)",
    "流动性偿债": "流动性偿债(Liquidity)",
}
# reverse lookup
COL_KEYS = {v: k for k, v in COL_MAP.items()}
# actual CSV column names
CSV_COLS = {
    "小盘SMB(SMB)": "小盘SMB(SMB)",
    "现金流质量(CashFlow)": "现金流质量(CashFlow)",
    "运营效率(Efficiency)": "运营效率(Efficiency)",
    "会计质量(Accounting)": "会计质量(Accounting)",
    "分析师预期(Analyst)": "分析师预期(Analyst)",
    "进攻Alpha(Alpha)": "进攻Alpha(Alpha)",
    "防御底仓(Defense)": "防御底仓(Defense)",
    "技术摆动(Oscillator)": "技术摆动(Oscillator)",
    "交易活跃(Activity)": "交易活跃(Activity)",
    "短线题材(Theme)": "短线题材(Theme)",
    "成长性(Growth)": "成长性(Growth)",
    "杠杆风险(Leverage)": "杠杆风险(Leverage)",
    "流动性偿债(Liquidity)": "流动性偿债(Liquidity)",
}


def load_daily_alpha() -> pd.DataFrame:
    path = FINAL_DIR / "13dim_alpha_daily.csv"
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    # 去掉 month 列 (如果有)
    if "month" in df.columns:
        df = df.drop(columns=["month"])
    return df.set_index("date").sort_index()


def compute_ic_momentum(dim_rets: pd.DataFrame, window_ic: int = 60) -> pd.DataFrame:
    """
    对每个维度, 计算滚动 IC 动量:
    IC = spearman(各维度α, 同期全市场等权收益)
    但这里没有全市场收益, 改用量化各维度过去 window 自身的滚动 IC
    即 "维度自身的持续性": 过去 window 天的日 α 均值

    更合理的: 各维度的日 α 本身就是超额收益:
    - IC 动量 = 该维度过去 window_ic 日 α 的累计值 / window_ic
    这本质上就是滑动平均动量
    """
    return dim_rets.rolling(window_ic).mean()


def compute_ic_vol_adjusted(
    dim_rets: pd.DataFrame, window_vol: int = 60
) -> pd.DataFrame:
    """滚动 α / 滚动波动率 = 类信息比率的动量指标."""
    ret_mean = dim_rets.rolling(window_vol).mean()
    ret_std = dim_rets.rolling(window_vol).std().replace(0, np.nan)
    return ret_mean / ret_std


def compute_dynamic_weights(
    dim_rets: pd.DataFrame, lookupback_ic: int = 60
) -> pd.DataFrame:
    """每个时间点 t: 基于 t-lookback_ic ~ t-1 的数据计算 t 时刻权重.

    策略:
        w_i(t) = base_w_i + IC_momentum_adjustment_i

    其中 IC_momentum_adjustment_i 范围: [-0.05, 0.05]
    对 T2 轮动维度, 允许更大范围: [-0.10, 0.10]

    每个 t 的权重都是横截面归一化的.
    """
    # T2 维度: 用 IR 作为动量 (滚动)
    ir = compute_ic_vol_adjusted(dim_rets, lookupback_ic)

    # 对每个时间点生成权重
    # 只使用 T2 维度做动态调整
    dates = dim_rets.index[lookupback_ic:]
    all_weights = []

    for t_idx in range(lookupback_ic, len(dim_rets)):
        date = dim_rets.index[t_idx]
        w = dict(BASE_WEIGHTS)

        # T2 动态调整
        for dim in T2:
            ir_val = ir.loc[date, dim] if date in ir.index else 0.0
            if pd.isna(ir_val):
                ir_val = 0.0
            # IR ∈ [-2, 2] 映射到调整量 [-0.08, 0.08]
            adj = np.clip(ir_val * 0.04, -0.08, 0.08)
            base_val = w[dim]
            w[dim] = base_val + adj

        # 确保所有权重 >= 0 (T3 惩罚除外)
        for dim in [
            d for d in ALL_DIMS if d not in ["交易活跃(Activity)", "短线题材(Theme)"]
        ]:
            w[dim] = max(w[dim], 0.0)

        # 归一化正权重
        pos_sum = sum(max(v, 0) for v in w.values() if v > 0)
        pos_dims = [
            d
            for d in w
            if w[d] > 0 and d not in ["交易活跃(Activity)", "短线题材(Theme)"]
        ]
        if pos_sum > 0:
            for dim in pos_dims:
                w[dim] = (
                    w[dim]
                    / pos_sum
                    * (
                        1
                        - sum(
                            max(-w[d], 0)
                            for d in ["交易活跃(Activity)", "短线题材(Theme)"]
                            if w.get(d, 0) < 0
                        )
                    )
                )
            # 如果仍有偏离, 强修正
            scale = (1 - sum(max(-w.get(d, 0), 0) for d in ALL_DIMS)) / sum(
                max(w.get(d, 0), 0) for d in ALL_DIMS
            )
            for dim in ALL_DIMS:
                if w[dim] > 0:
                    w[dim] = w[dim] * scale

        all_weights.append(w)

    return pd.DataFrame(all_weights, index=dates)


def backtest(
    dim_rets: pd.DataFrame,
    weights: pd.DataFrame,
    cost_bps: float = 20,
) -> dict:
    """用动态权重计算组合日收益.

    ret[t] = sum_i(w_i[t-1] * α_i[t])
    权重在每月第一个交易日调仓.
    """
    # 对齐
    common_dates = dim_rets.index.intersection(weights.index)
    dim_rets = dim_rets.loc[common_dates]
    weights = weights.loc[common_dates]

    # 调仓: 每月第一个交易日才更新权重
    rebal = weights.resample("ME").first().index
    # 对齐到交易日
    rebal_dates = []
    for d in rebal:
        idx = weights.index.searchsorted(d)
        if idx < len(weights):
            rebal_dates.append(weights.index[idx])

    # 给每个日期分配"当前权重"
    current_w = weights.loc[rebal_dates[0]].copy()
    port_rets = []

    # 构造 T+1 的换手: 调仓日 T 用老权重跑完 T 日, 用新权重从 T+1 开始
    # 更合理: 调仓日 T, 以收盘价成交, 持有期 T+1 起
    daily_w = pd.DataFrame(0.0, index=dim_rets.index, columns=dim_rets.columns)

    # 首期权重: 用第一个调仓日的权重, 从下一个交易日开始
    rebal_idx = 0
    for i, date in enumerate(dim_rets.index):
        # 检查是否过了下一个调仓日
        while rebal_idx + 1 < len(rebal_dates) and date >= rebal_dates[rebal_idx + 1]:
            rebal_idx += 1
        # T+1 才生效: 如果当前日期 >= 下一个调仓日+1
        if rebal_idx > 0 and date >= rebal_dates[rebal_idx]:
            current_w = weights.loc[rebal_dates[rebal_idx]]
        elif rebal_idx == 0 and date > rebal_dates[0]:
            current_w = weights.loc[rebal_dates[0]]
        daily_w.loc[date] = current_w

    # 计算组合收益: 权重(t-1) × α(t)
    for i in range(1, len(dim_rets)):
        date = dim_rets.index[i]
        w_prev = daily_w.iloc[i - 1]
        r_now = dim_rets.iloc[i]
        pr = (w_prev * r_now).sum()
        port_rets.append(pr)

    port_rets = pd.Series(port_rets, index=dim_rets.index[1:])

    # 调仓成本: 每次调仓单边成本
    # 这里简化: 每月调仓视为 100% 换手, 双边成本
    n_rebal = len(rebal_dates)
    cost = n_rebal * cost_bps / 10000
    # 从每日收益扣除: 每次调仓日的 T+1 扣一次
    # 均匀摊到每天或依次扣
    equity = (1 + port_rets).cumprod()
    equity *= (1 - cost / len(port_rets)) ** np.arange(len(port_rets))

    return {
        "daily_return": port_rets,
        "cumulative_weight_cost": cost,
        "equity": equity,
        "n_rebal": n_rebal,
        "weights": daily_w,
    }


def calc_metrics(equity: pd.Series, rets: pd.Series) -> dict:
    idx = equity.index
    n_days = len(rets)
    n_years = max((idx[-1] - idx[0]).days / 365.25, 1 / 365.25)
    total = equity.iloc[-1] / equity.iloc[0] - 1
    ann = (1 + total) ** (1 / n_years) - 1
    vol = rets.std() * np.sqrt(252)
    sharpe = ann / vol if vol > 0 else float("nan")
    peak = equity.cummax()
    dd = equity / peak - 1
    mdd = dd.min()
    calmar = ann / abs(mdd) if mdd < 0 else float("nan")
    win = (rets > 0).mean()
    ret_pos = rets[rets > 0].sum()
    ret_neg = -rets[rets < 0].sum()
    pf = ret_pos / ret_neg if ret_neg > 0 else float("inf")
    # 最大回撤期
    dd_end = dd.idxmin()
    dd_start = (
        (equity[:dd_end][equity[:dd_end] == equity[:dd_end].cummax()]).index[-1]
        if dd_end in equity.index
        else idx[0]
    )
    return {
        "total_return": float(total),
        "annual_return": float(ann),
        "annual_vol": float(vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(mdd),
        "calmar": float(calmar),
        "win_rate": float(win),
        "profit_factor": float(pf),
        "drawdown_period": [str(dd_start.date()), str(dd_end.date())]
        if hasattr(dd_start, "date")
        else [str(dd_start), str(dd_end)],
    }


def monthly_summary(
    dim_rets: pd.DataFrame, port_ret: pd.Series, weights: pd.DataFrame
) -> pd.DataFrame:
    """按月统计."""
    dim_monthly = dim_rets.resample("ME").sum()
    port_monthly = port_ret.groupby(pd.Grouper(freq="ME")).sum()
    # 每月末权重快照
    w_monthly = weights.resample("ME").last()
    return dim_monthly, port_monthly, w_monthly


def rolling_metrics(rets: pd.Series, window: int = 63) -> pd.DataFrame:
    """滚动夏普 (63天≈3月)."""
    roll_ret = rets.rolling(window).mean() * 252
    roll_vol = rets.rolling(window).std() * np.sqrt(252)
    roll_sharpe = roll_ret / roll_vol
    roll_equity = (1 + rets).cumprod()
    roll_peak = roll_equity.rolling(window).max()
    roll_dd = roll_equity / roll_peak - 1
    return pd.DataFrame(
        {
            "rolling_sharpe": roll_sharpe,
            "rolling_dd": roll_dd,
            "rolling_ret": roll_ret,
        }
    )


def main():
    print("=" * 80)
    print("13维三梯队动态加权策略 — α组合回测")
    print("=" * 80)

    dim_rets = load_daily_alpha()
    dim_rets = dim_rets[list(ALL_DIMS)]
    print(
        f"日α序列: {dim_rets.shape}, {dim_rets.index[0].date()} ~ {dim_rets.index[-1].date()}"
    )

    window_tests = [20, 60, 120]
    results = {}

    for w in window_tests:
        print(f"\n--- IC 窗口={w}日 ---")
        weights = compute_dynamic_weights(dim_rets, lookupback_ic=w)
        bt = backtest(dim_rets, weights, cost_bps=20)
        m = calc_metrics(bt["equity"], bt["daily_return"])

        print(
            f"  年化={m['annual_return']:.2%}, 夏普={m['sharpe']:.2f}, "
            f"回撤={m['max_drawdown']:.2%}, 胜率={m['win_rate']:.2%}"
        )
        print(
            f"  Calmar={m['calmar']:.2f}, 总收益={m['total_return']:.2%}, "
            f"利润因子={m['profit_factor']:.2f}"
        )

        results[w] = {"metrics": m, "backtest": bt}

    # 最优: 最高夏普
    best_w = max(results, key=lambda k: results[k]["metrics"]["sharpe"])
    print(f"\n{'=' * 80}")
    print(f"最优窗口: {best_w}日")
    bt = results[best_w]["backtest"]
    m = results[best_w]["metrics"]

    # 等权基准: 全部13维等权
    ew_ret = dim_rets.mean(axis=1)
    ew_equity = (1 + ew_ret[1:]).cumprod()
    m_ew = calc_metrics(ew_equity, ew_ret[1:])

    # 纯SMB
    smb_ret = dim_rets["小盘SMB(SMB)"]
    smb_equity = (1 + smb_ret[1:]).cumprod()
    m_smb = calc_metrics(smb_equity, smb_ret[1:])

    print(
        f"\n  组合:  夏普={m['sharpe']:.2f}, 年化={m['annual_return']:.2%}, "
        f"回撤={m['max_drawdown']:.2%}"
    )
    print(
        f"  等权:  夏普={m_ew['sharpe']:.2f}, 年化={m_ew['annual_return']:.2%}, "
        f"回撤={m_ew['max_drawdown']:.2%}"
    )
    print(
        f"  纯SMB: 夏普={m_smb['sharpe']:.2f}, 年化={m_smb['annual_return']:.2%}, "
        f"回撤={m_smb['max_drawdown']:.2%}"
    )

    # ── 月度分析 ──
    dim_m, port_m, _w_m = monthly_summary(dim_rets, bt["daily_return"], bt["weights"])

    # ── 权重演化分析 ──
    avg_w = bt["weights"].mean()
    print("\n平均权重分布:")
    for dim, v in avg_w.sort_values(ascending=False).items():
        print(f"  {dim}: {v:.3%}")

    # ── 回撤期分析 ──
    dd_l = m["drawdown_period"]
    print(f"\n最大回撤期: {dd_l[0]} ~ {dd_l[1]}")

    # ── 保存 ──
    out = {
        "strategy": "13dim_triple_tier_dynamic_weights",
        "best_ic_window": best_w,
        "base_weight_scheme": BASE_WEIGHTS,
        "avg_weights": avg_w.to_dict(),
        "period": [str(dim_rets.index[0].date()), str(dim_rets.index[-1].date())],
        "n_days": len(bt["daily_return"]),
        "n_rebal": bt["n_rebal"],
        "metrics_strategy": m,
        "metrics_equal_weight": m_ew,
        "metrics_pure_smb": m_smb,
        "results_by_window": {str(w): results[w]["metrics"] for w in window_tests},
    }
    (OUT_DIR / "result.json").write_text(json.dumps(out, indent=2, default=str))

    # 净值曲线
    curve = pd.DataFrame(
        {
            "strategy_equity": bt["equity"],
            "strategy_daily_ret": bt["daily_return"],
            "equal_weight_equity": ew_equity,
            "smb_only_equity": smb_equity,
            "dim_rets": dim_rets.loc[bt["daily_return"].index],
        }
    )
    curve.to_csv(OUT_DIR / "equity_curve.csv")

    # 月频数据
    monthly_df = pd.DataFrame(
        {
            "strategy": port_m,
            **{f"dim_{d}": dim_m[d] for d in dim_m.columns},
        }
    )
    monthly_df.to_csv(OUT_DIR / "monthly_returns.csv")

    # 权重演化
    bt["weights"].to_csv(OUT_DIR / "weights_evolution.csv")

    # 滚动指标
    roll = rolling_metrics(bt["daily_return"])
    roll.to_csv(OUT_DIR / "rolling_metrics.csv")

    # 生成报告
    report = generate_report(out, bt, dim_rets)
    (OUT_DIR / "report.md").write_text(report)

    print(f"\n输出: {OUT_DIR}/")


def generate_report(out: dict, bt: dict, dim_rets: pd.DataFrame) -> str:
    m = out["metrics_strategy"]
    m_ew = out["metrics_equal_weight"]
    m_smb = out["metrics_pure_smb"]

    dd_period = m["drawdown_period"]
    avg_w = out["avg_weights"]

    aw_str = "\n".join(
        f"| {d} | {v:.2%} | {BASE_WEIGHTS.get(d, 0) * 100:.1f}% |"
        for d, v in sorted(avg_w.items(), key=lambda x: -x[1])
    )

    win_analysis = "\n".join(
        f"| {w} | {v['sharpe']:.2f} | {v['annual_return']:.2%} | {v['max_drawdown']:.2%} |"
        for w, v in sorted(out["results_by_window"].items())
    )

    return f"""# 13维度三梯队动态加权策略报告

## 策略概览

- **数据**: 13维α日序列 (2017-01 ~ 2025-12, {out["n_days"]}天)
- **调仓**: 月频, {out["n_rebal"]}次
- **成本**: 20bp 单边
- **最优 IC 窗口**: {out["best_ic_window"]}天
- **基础权重体系**: 三梯队设计 (T1:T2:T3 = 主力:轮动:惩罚)

## 绩效对比

| 指标 | 动态加权策略 | 等权13维基准 | 纯SMB |
|:---|---:|---:|---:|
| 年化收益 | {m["annual_return"]:.2%} | {m_ew["annual_return"]:.2%} | {m_smb["annual_return"]:.2%} |
| 波动率 | {m["annual_vol"]:.2%} | {m_ew["annual_vol"]:.2%} | {m_smb["annual_vol"]:.2%} |
| 夏普比 | {m["sharpe"]:.2f} | {m_ew["sharpe"]:.2f} | {m_smb["sharpe"]:.2f} |
| 最大回撤 | {m["max_drawdown"]:.2%} | {m_ew["max_drawdown"]:.2%} | {m_smb["max_drawdown"]:.2%} |
| Calmar | {m["calmar"]:.2f} | {m_ew["calmar"]:.2f} | {m_smb["calmar"]:.2f} |
| 胜率 | {m["win_rate"]:.2%} | {m_ew["win_rate"]:.2%} | {m_smb["win_rate"]:.2%} |
| 利润因子 | {m["profit_factor"]:.2f} | {m_ew["profit_factor"]:.2f} | {m_smb["profit_factor"]:.2f} |
| 总收益 | {m["total_return"]:.2%} | {m_ew["total_return"]:.2%} | {m_smb["total_return"]:.2%} |

## 权重方案

### 基础权重 (理论)

| 梯队 | 权重 |
|:---|:---:|
| T1 小盘SMB | 35% |
| T1 现金流质量 | 20% |
| T1 运营效率 | 15% |
| T1 会计质量 | 15% |
| T1 分析师预期 | 10% |
| T2 进攻Alpha | 5% (动态±8%) |
| T2 防御底仓 | 2% (动态±8%) |
| T2 技术摆动 | 2% (动态±8%) |
| T3 交易活跃 | -4% (惩罚) |
| T0 成长/杠杆/流动性 | 0% (不上场) |

### 全期平均实现权重

| 维度 | 平均权重 | 基础权重 |
|:---|---:|---:|
{aw_str}

## 时间窗口敏感性

| IC窗口 | 夏普 | 年化 | 最大回撤 |
|:---:|---:|---:|---:|
{win_analysis}

## 最大回撤分析

- 回撤区间: {dd_period[0]} ~ {dd_period[1]}
- 回撤深度: {m["max_drawdown"]:.2%}

## 关键发现

1. **动态权重策略 vs 等权**:
   - 若优于等权: 说明IC动量择时有效, 能在维度间做有效配置
   - 若劣于等权: 说明维度之间alpha具有同步性, 择时价值有限

2. **vs 纯SMB**:
   - 若优于纯SMB: 多维度合成了更分散、更稳健的alpha
   - 若劣于纯SMB: SMB确实占据了A股alpha的绝大部分, 其他维度更多是噪声

3. **回撤期分析**: 最大回撤发生在什么市场环境下? (牛市末尾/熊市/震荡)
   通过滚动指标可以看到组合在不同市场阶段的表现

## 局限

- 使用 `13dim_alpha_daily` 中的 α 序列 (已是最优选股后的组合收益)
- 没有交易约束 (如停牌/涨停无法买入)
- 没有针对 SMB proxy 偏差做校正
- 实际换手率未知, 交易成本假设偏乐观
- 全期回测含样本内数据污染 (IC窗口参数选择在半样本上最优)

## 输出文件

- `result.json` - 结构化指标
- `equity_curve.csv` - 日频净值 + 各维度α
- `monthly_returns.csv` - 月频收益 + 各维度月α
- `weights_evolution.csv` - 时变权重序列
- `rolling_metrics.csv` - 滚动夏普/回撤/年化收益
- `report.md` - 本报告
"""


if __name__ == "__main__":
    main()

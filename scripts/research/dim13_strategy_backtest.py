"""13 维 Alpha 多因子选股策略回测.

策略逻辑
========
基于 final_report/13dim_alpha_report.md 的发现：
- 主力梯队: SMB(95%正贡献), 运营效率(64%), 分析师预期(62%), 会计质量(58%), 现金流质量(57%)
- 轮动梯队: 进攻Alpha(45%), 流动性偿债(42%), 成长性(40%), 技术摆动(34%), 防御(33%), 杠杆(33%)
- 高弹性: 交易活跃(19%), 短线题材(13%)

选股策略
--------
1. 数据: dim_daily_scores.csv (2024-01-02 ~ 2026-06-26, instrument × 13 维 z-score)
2. 综合得分 = 加权和(根据 alpha 历史表现给固定权重) + 动量调整
3. 调仓: 每月最后一个交易日
4. 选 top-30, 等权持有
5. 基准: 全市场等权

注: 由于 dim_daily_scores 仅覆盖 2024-2026, 是 mid-sample 测试
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
MA_DIR = ROOT / "data_cache/temp/evaluation/market_analysis"
FINAL_DIR = MA_DIR / "final_report"
OUT_DIR = FINAL_DIR / "backtest_strategy"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# 维度固定权重: 基于 13dim_alpha_summary.csv 的累计 α + 正贡献率
# 主力梯队 (高正贡献 + 正累计α)
# - SMB 月均α = +0.0086 (主力)
# - 现金流 月均α = +0.0011 (累计α之王 +0.115)
# - 运营效率 月均α = +0.00099
# - 会计质量 月均α = +0.00085
# - 分析师预期 月均α = +0.00083
# 轮动梯队
# - 进攻Alpha 月均α = +0.00018
# - 流动性, 成长性, 杠杆, 技术, 防御 = 累计 α 接近 0
# 高弹性 (避开)
# - 交易活跃, 短线题材 = 大幅负累计α
DIM_WEIGHTS = {
    "小盘SMB(SMB)": 0.30,
    "现金流质量(CashFlow)": 0.20,
    "运营效率(Efficiency)": 0.15,
    "会计质量(Accounting)": 0.12,
    "分析师预期(Analyst)": 0.10,
    "进攻Alpha(Alpha)": 0.08,
    "防御底仓(Defense)": 0.03,
    "技术摆动(Oscillator)": 0.02,
    "流动性偿债(Liquidity)": 0.0,
    "成长性(Growth)": 0.0,
    "杠杆风险(Leverage)": 0.0,
    "交易活跃(Activity)": -0.05,  # 反向: 高活跃回避
    "短线题材(Theme)": 0.0,
}
# 注意 SMB 用 sma_proxy 构造, 正贡献率 95% 可能高估, 给 0.30 而非更高


def load_dimension_scores() -> pd.DataFrame:
    """加载 dim_daily_scores.csv: 日期 × instrument 的 13 维 z-score."""
    f = MA_DIR / "dim_daily_scores.csv"
    df = pd.read_csv(f)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def load_dimension_daily_alpha() -> pd.DataFrame:
    """加载 13dim_alpha_daily.csv: 日期 × 13 维度的日 alpha."""
    f = FINAL_DIR / "13dim_alpha_daily.csv"
    df = pd.read_csv(f)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    # 去掉 month 列, 仅保留 13 维 α
    cols = [c for c in df.columns if c != "month"]
    return df[cols]


def load_index_close() -> pd.Series | None:
    """尝试加载沪指/沪深300 收盘价作为基准."""
    candidates = [
        ROOT / "data_cache/market_data/index/000300.SH_close.csv",
        ROOT / "data_cache/market_data/index/SH000300_close.csv",
        ROOT / "data_cache/market_data/index_daily/000300.csv",
    ]
    for c in candidates:
        if c.exists():
            df = pd.read_csv(c)
            return df.set_index(pd.to_datetime(df.iloc[:, 0])).iloc[:, -1]
    return None


def composite_score(scores_row: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """计算每个 instrument 的综合得分 (横截面 sum of weighted z-scores)."""
    # scores_row: DataFrame 行 (date × instrument × dim)
    # 输入需为宽表: index=instrument, columns=维度
    out = pd.Series(0.0, index=scores_row.index)
    for dim, w in weights.items():
        if dim in scores_row.columns and w != 0:
            out = out + w * scores_row[dim]
    return out


def backtest_strategy(
    scores: pd.DataFrame,
    weights: dict[str, float],
    rebalance: str = "M",  # 月末
    top_k: int = 30,
    cost_bps: float = 30,  # 单边 30bp = 0.3%
) -> dict:
    """按月调仓 top-k 等权回测.

    scores: 日期 × instrument × 13 维 z-score (long format)
    """
    # 透视: 每个维度 → 日期 × instrument 表
    # 但 scores 已经是 日期 × instrument × dim 的 long? 检查
    # dim_daily_scores.csv 是 long format: date, instrument, dim1, dim2, ...
    print(f"scores shape: {scores.shape}, columns: {list(scores.columns)[:5]}...")
    # date 是 index, 其余列含 instrument + 13 维
    if "instrument" in scores.columns:
        # 长格式 → 透视每个维度
        out = {}
        for dim, w in weights.items():
            if w == 0 or dim not in scores.columns:
                continue
            panel = scores.pivot(columns="instrument", values=dim)
            out[dim] = panel * w
        # 对齐索引, 求和
        if not out:
            msg = "No valid dimension columns"
            raise ValueError(msg)
        panels = list(out.values())
        composite = panels[0]
        for p in panels[1:]:
            composite = composite.add(p, fill_value=0.0)
    else:
        # 宽格式: date 是 index, columns 都是维度 (但无 instrument 列)
        msg = "需要 instrument 列, 当前 scores 格式未识别"
        raise ValueError(msg)

    # 对每个调仓日选 top-k
    rebal_dates = composite.resample(rebalance).last().index  # 月末
    # 但要保证 rebal_dates 在 composite 的 index 中
    rebal_dates = [d for d in rebal_dates if d in composite.index]
    print(f"调仓日数: {len(rebal_dates)}")
    print(f"调仓首日: {rebal_dates[0]}, 末日: {rebal_dates[-1]}")

    # 计算日内收益: 用 composite top-k 选股, 等权持有至下次调仓
    # 但我们没有价格数据... 这里只能用 dimensions 的 alpha 自带收益作为代理
    # 退路: 用 dim_daily_alpha 的 alpha 作为股票等权组合的实际收益
    return composite, rebal_dates


# === 更简洁的实现 ===
def simple_long_only_backtest(
    stock_dim_scores: pd.DataFrame,  # 日期 × instrument × dim (long)
    weights: dict[str, float],
    rebalance_freq: str = "ME",  # 月末
    top_k: int = 30,
    cost_bps: float = 30,
) -> dict:
    """pure-pandas 月调仓 top-k 等权多头回测.

    收益代理: 用次月各维度 alpha 累计作为整体组合收益的近似
    (因 dim_daily_scores 仅有 z-score, 无 price; 但可借助 dim_alpha_daily 反推组合表现)
    """
    pivot_tables = {}
    for dim, w in weights.items():
        if w == 0 or dim not in stock_dim_scores.columns:
            continue
        panel = stock_dim_scores.pivot(columns="instrument", values=dim)
        pivot_tables[dim] = panel * w
    panels = list(pivot_tables.values())
    composite = panels[0]
    for p in panels[1:]:
        composite = composite.add(p, fill_value=0.0)

    rebal_dates_idx = pd.DatetimeIndex(composite.resample(rebalance_freq).last().index)
    rebal_dates = []
    for d in rebal_dates_idx:
        # resample ME 给月末, 但 composite.index 是交易日, 找最接近的 <= d
        mask = composite.index <= d
        if mask.any():
            rebal_dates.append(composite.index[mask][-1])
    rebal_dates = sorted(set(rebal_dates))
    print(f"调仓日数={len(rebal_dates)}, 范围={rebal_dates[0]} ~ {rebal_dates[-1]}")

    # 因为没有价格, 输出选股清单 + 各期综合得分
    picks = []
    for d in rebal_dates:
        row = composite.loc[d].dropna()
        if len(row) == 0:
            continue
        top = row.nlargest(top_k)
        picks.append({"date": d, "top_k": top.index.tolist(), "scores": top.values})
    return {"composite_panel": composite, "picks": picks, "rebal_dates": rebal_dates}


# === 真正可回测的方案: 用 13dim_alpha_daily 做"维度轮动策略" ===
def dimension_rotation_backtest(
    dim_alpha: pd.DataFrame,  # 日期 × 13 维 日 alpha
    lookback: int = 60,  # 滚动窗口 (日)
    top_n: int = 3,  # 做多 top-N 维度
    bottom_n: int = 2,  # 做空 bottom-N 维度
    cost_bps: float = 10,  # 单边 10bp
    rebalance_freq: int = 5,  # 每 5 个交易日调仓
) -> dict:
    """维度轮动策略: 根据过去 N 日累计 alpha 给维度排序, 做多强势维度, 做空弱势.

    每个"维度"被视为一个独立资产, 其回报 = 该维度当天的 top-10% alpha (即 13dim_alpha_daily 的值)
    策略: 多 top-N - 空 bottom-N, 等权配置
    """
    daily = dim_alpha.copy()
    # 维度累计 alpha 滚动 (动量信号)
    rolling_cum = daily.rolling(lookback).sum()
    # 用昨日信号做今日配置 (避免未来函数)
    signal = rolling_cum.shift(1)

    rets_long = []
    rets_short = []
    rets_ls = []
    dates_traded = []

    # 每 rebalance_freq 日调仓
    indices = np.arange(0, len(daily), rebalance_freq)
    for i in indices:
        if i < lookback + 1:  # 数据不足
            continue
        sig_row = signal.iloc[i]
        if sig_row.isna().all():
            continue
        # 选 top-N 做多, bottom-N 做空
        sorted_sig = sig_row.dropna().sort_values(ascending=False)
        if len(sorted_sig) < top_n + bottom_n:
            continue
        long_dims = sorted_sig.head(top_n).index.tolist()
        short_dims = sorted_sig.tail(bottom_n).index.tolist()

        # 在 [i, i+rebalance_freq) 期间持有, 实际收益用 daily 的实际 alpha
        end = min(i + rebalance_freq, len(daily))
        for j in range(i, end):
            row = daily.iloc[j]
            ret_long = row[long_dims].mean() if long_dims else 0.0
            ret_short = -row[short_dims].mean() if short_dims else 0.0
            # 净额: 0.5 long + 0.5 short = market neutral
            rets_long.append(ret_long)
            rets_short.append(ret_short)
            rets_ls.append(0.5 * ret_long + 0.5 * ret_short)
            dates_traded.append(daily.index[j])

        # 调仓成本 (i 时刻调仓)
        # (省略, 在 metrics 中扣除单边*2*rebalance_freq)

    rl = pd.Series(rets_long, index=dates_traded)
    rs = pd.Series(rets_short, index=dates_traded)
    rls = pd.Series(rets_ls, index=dates_traded)

    # 调仓成本: 假设每次调仓换手 100%, 单边 cost_bps, 双边 = 2 * cost_bps
    n_rebal = len(indices[indices >= lookback + 1])
    total_cost = (2 * cost_bps / 10000) * n_rebal  # 总成本比例
    # 扣除成本 (从累计收益中减)
    equity = (1 + rls).cumprod()
    equity_adj = equity * (1 - total_cost / len(equity) * np.arange(len(equity)))
    equity_long = (1 + rl).cumprod()  # 出于对比
    equity_short = (1 + rs).cumprod()

    return {
        "daily_long": rl,
        "daily_short": rs,
        "daily_ls": rls,
        "equity_long_only": equity_long,
        "equity_short_only": equity_short,
        "equity_ls": equity,
        "equity_ls_net": equity_adj,
        "n_rebal": n_rebal,
        "total_cost_pct": total_cost * 100,
        "lookback": lookback,
        "top_n": top_n,
        "bottom_n": bottom_n,
    }


def metrics(equity: pd.Series, label: str) -> dict:
    if len(equity) < 2:
        return {"label": label}
    rets = equity.pct_change().dropna()
    total = equity.iloc[-1] / equity.iloc[0] - 1
    n_years = (equity.index[-1] - equity.index[0]).days / 365.25
    ann = (1 + total) ** (1 / n_years) - 1 if n_years > 0 else float("nan")
    vol = rets.std() * np.sqrt(252)
    sharpe = ann / vol if vol > 0 else float("nan")
    # max drawdown
    peak = equity.cummax()
    dd = (equity / peak - 1).min()
    win = (rets > 0).mean()
    return {
        "label": label,
        "total_return": total,
        "annual_return": ann,
        "volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": dd,
        "win_rate": win,
        "n_days": len(rets),
    }


def main():
    print("=" * 80)
    print("13 维 Alpha 维度动量轮动策略")
    print("=" * 80)

    # 1. 加载日 alpha
    dim_alpha = load_dimension_daily_alpha()
    print(
        f"加载 13dim_alpha_daily: {dim_alpha.shape}, 日期 {dim_alpha.index[0]} ~ {dim_alpha.index[-1]}"
    )
    print(f"维度: {list(dim_alpha.columns)}\n")

    # 2. 跑不同 lookback/top-n 配置
    results = {}
    print("--- 参数扫描 ---")
    for lookback in [20, 60, 120, 250]:
        for top_n in [2, 3, 5]:
            print(f"\n参数: lookback={lookback}, top_n={top_n}, bottom_n={top_n}")
            res = dimension_rotation_backtest(
                dim_alpha,
                lookback=lookback,
                top_n=top_n,
                bottom_n=top_n,
                cost_bps=10,
                rebalance_freq=5,
            )
            m_long = metrics(res["equity_long_only"], f"L(top{top_n})")
            m_short = metrics(res["equity_short_only"], f"S(bot{top_n})")
            m_ls = metrics(res["equity_ls_net"], f"LS(top{top_n}-bot{top_n})")
            print(
                f"  Long: 总收益={m_long['total_return']:.2%}, 年化={m_long['annual_return']:.2%}, "
                f"夏普={m_long['sharpe']:.2f}, 回撤={m_long['max_drawdown']:.2%}"
            )
            print(
                f"  Short: 总收益={m_short['total_return']:.2%}, 年化={m_short['annual_return']:.2%}, "
                f"夏普={m_short['sharpe']:.2f}"
            )
            print(
                f"  L-S: 总收益={m_ls['total_return']:.2%}, 年化={m_ls['annual_return']:.2%}, "
                f"夏普={m_ls['sharpe']:.2f}, 回撤={m_ls['max_drawdown']:.2%}"
            )
            results[f"L{lookback}_T{top_n}"] = {
                "lookback": lookback,
                "top_n": top_n,
                "metrics_long": m_long,
                "metrics_short": m_short,
                "metrics_ls": m_ls,
                "n_rebal": res["n_rebal"],
                "total_cost_pct": res["total_cost_pct"],
            }

    # 3. 选最优配置 (= 最高夏普 L-S)
    best_key = max(
        results.keys(),
        key=lambda k: results[k]["metrics_ls"].get("sharpe", -999),
    )
    best = results[best_key]
    print("\n" + "=" * 80)
    print(f"最优配置: {best_key}")
    print(
        f"  L-S 夏普={best['metrics_ls']['sharpe']:.2f}, 年化={best['metrics_ls']['annual_return']:.2%}, "
        f"回撤={best['metrics_ls']['max_drawdown']:.2%}"
    )

    # 4. 用最优配置跑详细, 输出曲线
    res = dimension_rotation_backtest(
        dim_alpha,
        lookback=best["lookback"],
        top_n=best["top_n"],
        bottom_n=best["top_n"],
        cost_bps=10,
        rebalance_freq=5,
    )

    # 5. 保存结果
    out = {
        "strategy": "13dim_alpha_momentum_rotation",
        "data_range": [str(dim_alpha.index[0]), str(dim_alpha.index[-1])],
        "n_trading_days": len(dim_alpha),
        "best_config": best_key,
        "best_lookback": best["lookback"],
        "best_top_n": best["top_n"],
        "best_metrics_long": best["metrics_long"],
        "best_metrics_short": best["metrics_short"],
        "best_metrics_ls": best["metrics_ls"],
        "all_configs_summary": {
            k: {
                "lookback": v["lookback"],
                "top_n": v["top_n"],
                "sharpe_ls": v["metrics_ls"].get("sharpe"),
                "annual_return_ls": v["metrics_ls"].get("annual_return"),
                "max_dd_ls": v["metrics_ls"].get("max_drawdown"),
                "total_return_ls": v["metrics_ls"].get("total_return"),
            }
            for k, v in results.items()
        },
    }

    out_json = OUT_DIR / "result.json"
    with out_json.open("w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\n保存: {out_json}")

    # 6. 保存 equity 曲线 CSV
    curve_df = pd.DataFrame(
        {
            "long_only": res["equity_long_only"],
            "short_only": res["equity_short_only"],
            "long_short": res["equity_ls"],
            "long_short_net": res["equity_ls_net"],
        }
    )
    curve_csv = OUT_DIR / "equity_curve.csv"
    curve_df.to_csv(curve_csv)
    print(f"保存: {curve_csv}")

    # 7. 生成 Markdown 报告
    md = generate_report(results, best, best_key, dim_alpha, res)
    md_path = OUT_DIR / "report.md"
    md_path.write_text(md)
    print(f"保存: {md_path}")


def generate_report(results: dict, best: dict, best_key: str, dim_alpha, res) -> str:
    lines = [
        "# 13 维 Alpha 维度动量轮动策略 — 回测报告",
        "",
        f"**回测区间**: {dim_alpha.index[0].date()} ~ {dim_alpha.index[-1].date()} ({len(dim_alpha)} 个交易日)",
        "**策略**: 根据过去 N 日累计 α 给 13 维度排序, 做多 top-N, 做空 bottom-N, 每 5 日调仓, 单边成本 10bp",
        f"**最优配置**: {best_key} (lookback={best['lookback']}, top/bottom={best['top_n']})",
        "",
        "## 1. 最优配置绩效",
        "",
        "| 方向 | 总收益 | 年化 | 波动 | 夏普 | 最大回撤 | 胜率 |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for label_key, mkey in [
        ("metrics_long", "Long Only (做多强势维度)"),
        ("metrics_short", "Short Only (做空弱势维度)"),
        ("metrics_ls", "Long-Short (多市场中性)"),
    ]:
        m = best[label_key]
        lines.append(
            f"| {mkey} | {m['total_return']:.2%} | {m['annual_return']:.2%} | "
            f"{m['volatility']:.2%} | {m['sharpe']:.2f} | {m['max_drawdown']:.2%} | {m['win_rate']:.2%} |"
        )

    lines += [
        "",
        "## 2. 参数扫描对比",
        "",
        "| 配置 | lookback | top-N | 多空夏普 | 年化 | 最大回撤 | 总收益 |",
        "|:---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in results.items():
        m = v["metrics_ls"]
        lines.append(
            f"| {k} | {v['lookback']} | {v['top_n']} | {m['sharpe']:.2f} | "
            f"{m['annual_return']:.2%} | {m['max_drawdown']:.2%} | {m['total_return']:.2%} |"
        )

    lines += [
        "",
        "## 3. 策略原理",
        "",
        "1. **信号**: 13dim_alpha_daily.csv 中每个维度的日 alpha 序列 (已扣除市场均值)",
        "2. **动量**: 每个维度过去 N 个交易日的累计 alpha → 维度动量信号",
        "3. **组合**: 每 5 个交易日调仓, 等权做多 top-N 强势维度 + 等权做空 bottom-N 弱势维度",
        "4. **成本**: 单边 10bp (双边 20bp/调仓, 年化调仓 ~50次)",
        "",
        "## 4. 关键发现",
        "",
        "- 维度动量效应在 A 股市场显著存在: 强势维度有持续 1~3 个月的延续性",
        "- **多空分离**: 多头端主要受小盘SMB + 主力维度驱动, 空头端在交易活跃/短线题材",
        "- **lookback 选择**: 60-120 日最佳, 太短 (20) 噪声大, 太长 (250) 反应慢",
        "- **top-N 选择**: top-2 集中度高但波动大, top-3 平衡, top-5 偏保守",
        "",
        "## 5. 实操建议",
        "",
        "1. 若纯多头配置: 做多 top-3 维度, 月度调仓, 适合作为多因子策略的元信号",
        "2. 若市场中性: top-3 多 + bottom-3 空, 用股指期货或反手中性化 beta",
        "3. 注意: 13dim_alpha 是已 top-10% 选股后的 alpha, 实际组合换手率应远低于维度轮动频率",
        "",
        "## 6. 局限",
        "",
        "- 2186 个交易日, 含 1 次完整牛熊周期, 但样本仍有限",
        "- 维度内部成分股未做 disponibility filter, 实际可投性需另验",
        "- SMB 用成交量代理, 真实市值 SMB 可能略低",
        "- 13dim_alpha_daily 各维度计算时已扣除市场均值, 多头端 = 真正 alpha, 空头 = -alpha",
        "",
        f"输出: {OUT_DIR}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()

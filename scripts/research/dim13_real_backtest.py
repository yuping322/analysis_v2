"""13 维 Alpha 多因子选股策略 — 真实可回测版本.

策略逻辑
========
数据: consolidated_v3 日频因子面板 + load_market_panel 真实收盘价
期间: 2024-01-02 ~ 2026-06-26 (有 dim_daily_scores 的窗口)

流程(每月调仓):
  1. 调仓日 T: 加载 T 日 factor snapshot (consolidated_v3/<T>)
  2. 按 dimension_mapping 给每个因子分到 13 个维度
  3. 横截面 z-score 标准化 (每只股票每维度一个得分)
  4. 综合得分 = sum(权重 × 维度得分)
  5. 选综合得分 top-K, 等权配置
  6. T → T+1 月: 用真实日收益率累计

权重: 来自 final_report/13dim_alpha_summary.csv 的 α 正贡献率/累计α
关键做空维度: 交易活跃(-0.05), 短线题材(0), 成长性(0)

回测指标:
  - 总收益, 年化, 波动, 夏普, 最大回撤, Calmar, 胜率
  - 与等权全市场基准对比
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(ROOT))
from analysis_v2.evaluation.statistics.scoring.dimension_mapping import (
    batch_map,
    get_all_dims,
)

MA_DIR = ROOT / "data_cache/temp/evaluation/market_analysis"
FINAL_DIR = MA_DIR / "final_report"
OUT_DIR = FINAL_DIR / "backtest_strategy_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 维度权重 (来自 13dim_alpha_summary.csv 的累计 α + 正贡献率)
# 注意: SMB 无市值数据, 用 1/close*volume 代理, 信号方向 = -volume * close (小市值)
DIM_WEIGHTS = {
    "防御底仓(Defense)": 0.03,
    "进攻Alpha(Alpha)": 0.08,
    "小盘SMB(SMB)": 0.30,  # SMB 因子方向: 小市值 = +, 所以 z-score 直接用 -log(市值)
    "短线题材(Theme)": 0.0,
    "成长性(Growth)": 0.0,
    "杠杆风险(Leverage)": 0.0,
    "会计质量(Accounting)": 0.12,
    "交易活跃(Activity)": -0.05,  # 反向 (高活跃 = 投机, 应回避)
    "技术摆动(Oscillator)": 0.02,
    "流动性偿债(Liquidity)": 0.0,
    "运营效率(Efficiency)": 0.15,
    "现金流质量(CashFlow)": 0.20,
    "分析师预期(Analyst)": 0.10,
}
# 总和 ≠ 1, 但相对排序才是关键, 不对标 force
# sum = 0.30+0.20+0.15+0.12+0.10+0.08+0.03+0.02 - 0.05 = 0.95


def load_factor_snapshot(date: str) -> pd.DataFrame:
    """加载 consolidated_v3/<YYYY>/factors_<YYYYMMDD>.parquet."""
    ymd = date.replace("-", "")
    path = ROOT / f"data_cache/factors/consolidated_v3/{date[:4]}/factors_{ymd}.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def cross_sectional_zscore(panel: pd.DataFrame, dim_to_factors: dict) -> pd.DataFrame:
    """对每个维度, 计算每只股票的横截面 z-score.

    panel: index=symbol, columns=factor_names
    返回: index=symbol, columns=13 个维度
    """
    symbols = panel.index
    out = pd.DataFrame(index=symbols, columns=get_all_dims(), dtype=float)
    out[:] = 0.0
    n_factors_used = dict.fromkeys(get_all_dims(), 0)
    for dim, factors in dim_to_factors.items():
        cols = [f for f in factors if f in panel.columns]
        if not cols:
            continue
        sub = panel[cols].apply(pd.to_numeric, errors="coerce")
        # 横截面 z-score (每列)
        z = sub.sub(sub.mean(axis=0), axis=1).div(
            sub.std(axis=0).replace(0, np.nan), axis=1
        )
        # 平均到维度
        dim_score = z.mean(axis=1)
        out[dim] = dim_score
        n_factors_used[dim] = len(cols)
    out.attrs["n_factors_used"] = n_factors_used
    return out


def get_dim_to_factors(all_factors: list[str]) -> dict[str, list[str]]:
    """将因子列表按维度分组."""
    mapping = batch_map(all_factors)
    out = {d: [] for d in get_all_dims()}
    for f, ds in mapping.items():
        for d in ds:
            if d in out:
                out[d].append(f)
    return out


def compute_composite_score(
    dim_scores: pd.DataFrame, weights: dict[str, float]
) -> pd.Series:
    """综合得分 = sum(w_i * z_i)."""
    score = pd.Series(0.0, index=dim_scores.index)
    for dim, w in weights.items():
        if dim in dim_scores.columns and w != 0:
            score = score + w * dim_scores[dim].fillna(0)
    return score


def get_rebalance_dates(start: str, end: str, freq: str = "ME") -> list[str]:
    """月末交易日列表."""
    dates = pd.date_range(start, end, freq=freq)
    return [d.strftime("%Y-%m-%d") for d in dates]


def find_closest_trading_day(date_str: str, available_dates: list[str]) -> str | None:
    """在可用因子日期列表中找最接近 date_str 的 (<=)."""
    target = pd.Timestamp(date_str)
    for d in sorted(available_dates, reverse=True):
        if pd.Timestamp(d) <= target:
            return d
    return None


def main():
    print("=" * 80)
    print("13 维 Alpha 多因子选股策略 — 真实回测")
    print("=" * 80)

    # 1. 加载真实价格
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    print("加载收盘价...")
    mp = cache.load_market_panel("2024-01-01", "2026-07-01")
    close = mp["close"]
    print(f"close shape: {close.shape}, {close.index[0]} ~ {close.index[-1]}")

    # 2. 因子维度映射 (从首日 factor snapshot 抽取 factor list)
    available_factor_dates = sorted(
        [
            p.stem.replace("factors_", "")
            for p in (ROOT / "data_cache/factors/consolidated_v3").rglob(
                "factors_*.parquet"
            )
        ]
    )
    print(
        f"可用因子日: {len(available_factor_dates)}, {available_factor_dates[0]} ~ {available_factor_dates[-1]}"
    )

    # 取首日 factor list 来构造维度映射
    first_snapshot = load_factor_snapshot(available_factor_dates[0])
    all_factors = [c for c in first_snapshot.columns if c not in ("symbol", "date")]
    dim_to_factors = get_dim_to_factors(all_factors)
    print("\n维度因子数:")
    for d, fs in dim_to_factors.items():
        print(f"  {d}: {len(fs)}")

    # 3. 调仓日 = 每月最后一个交易日
    rebal_candidates = get_rebalance_dates("2024-01-01", "2026-06-30", "ME")
    rebal_dates = []
    for d in rebal_candidates:
        closest = find_closest_trading_day(d, available_factor_dates)
        if closest:
            rebal_dates.append(closest)
    print(
        f"\n调仓日数: {len(rebal_dates)}, 首/末: {rebal_dates[0]} ~ {rebal_dates[-1]}"
    )

    # 4. 选股 + 回测
    top_k = 30
    cost_per_rebal = 0.003  # 0.3% 单边 × 2 = 0.6%, 但仅在持仓变化部分~0.3%
    holdings: list[dict] = []
    portfolio_returns = []
    benchmark_returns = []
    trade_dates_used = []

    for i, rd in enumerate(rebal_dates):
        # 月末调仓: T-1 信号, T 持有, T+1 开始计收益
        snapshot = load_factor_snapshot(rd)
        if snapshot.empty:
            continue
        snapshot = snapshot.set_index("symbol")
        # 转 numeric
        for c in snapshot.columns:
            snapshot[c] = pd.to_numeric(snapshot[c], errors="coerce")

        # 加入 SMB proxy: -log(close * volume) 反向 → 小市值高分
        # 实际 mature 做法是用流通市值, 这里用 close*volume 代理
        rd_ts = pd.Timestamp(rd)
        # close columns 是小写, 对齐 snapshot symbol 大小写
        snapshot.index = snapshot.index.str.upper()
        if rd_ts in close.index:
            price_row = close.loc[rd_ts]
            # volume 也在 mp
            vol_row = mp["volume"].loc[rd_ts] if "volume" in mp else None
            if vol_row is not None:
                mktcap_proxy = (price_row * vol_row).fillna(1)
                # log 市值, 取负 → 小市值高分
                smb_score = -np.log(mktcap_proxy.replace(0, np.nan))
                # 横截面 z-score
                smb_std = smb_score.std()
                smb_z = (
                    (smb_score - smb_score.mean()) / smb_std
                    if smb_std > 0
                    else pd.Series(0.0, index=smb_score.index)
                )
                snapshot["__smb_proxy__"] = smb_z

        # 加入 SMB 到 dim_to_factors
        dim_to_factors_local = dict(dim_to_factors)
        dim_to_factors_local["小盘SMB(SMB)"] = ["__smb_proxy__", *dim_to_factors_local.get("小盘SMB(SMB)", [])]

        # 维度 z-score
        dim_scores = cross_sectional_zscore(snapshot, dim_to_factors_local)
        n_used = dim_scores.attrs.get("n_factors_used", {})
        # SMB proxy 单独覆盖
        if "__smb_proxy__" in snapshot.columns:
            dim_scores["小盘SMB(SMB)"] = snapshot["__smb_proxy__"]
            n_used["小盘SMB(SMB)"] = 1

        # 综合得分
        composite = compute_composite_score(dim_scores, DIM_WEIGHTS)
        composite = composite.dropna()
        if len(composite) < top_k * 2:
            continue

        # 选 top-K
        top_k_symbols = composite.nlargest(top_k).index.tolist()
        # 对齐大小写 (close columns 是小写 .sh/.sz)
        close_cols_lower = {c.lower(): c for c in close.columns}
        top_k_symbols_lower = [s.lower() for s in top_k_symbols]
        avail_syms = [
            close_cols_lower.get(s)
            for s in top_k_symbols_lower
            if s in close_cols_lower
        ]
        # 过滤: 这些 symbol 在下个月有价格数据
        end_ts = (
            pd.Timestamp(rebal_dates[i + 1])
            if i + 1 < len(rebal_dates)
            else close.index[-1]
        )
        avail_syms = [s for s in avail_syms if s in close.columns]
        if len(avail_syms) < top_k // 2:
            continue
        top_k_symbols = avail_syms[:top_k]
        holdings.append(
            {
                "date": rd,
                "symbols": top_k_symbols,
                "scores": composite.loc[top_k_symbols].values,
            }
        )

        # 计算下个月日收益: T+1 → T+1 月底
        # 用 close 的 pct_change
        if i + 1 < len(rebal_dates):
            next_rd = rebal_dates[i + 1]
        else:
            next_rd = close.index[-1].strftime("%Y-%m-%d")
        rd_next_ts = pd.Timestamp(next_rd)
        # 该期间的 close (含 T, 不含 T+1)
        period_close = close.loc[rd_ts:rd_next_ts, top_k_symbols]
        if len(period_close) < 2:
            continue
        period_rets = period_close.pct_change().iloc[1:]  # 跳过 T 的 NaN
        # 等权组合日收益
        port_ret = period_rets.mean(axis=1)
        # 基准: 全市场等权
        # 注意 T 已收盘, period_close 仅含持仓 symbols, 但基准用全市场
        bench_close = close.loc[rd_ts:rd_next_ts]
        bench_rets_period = bench_close.pct_change().iloc[1:]
        # 进一步用 cross-section 平均 (每行取均值)
        bench_ret = bench_rets_period.mean(axis=1)

        # 扣除调仓成本 (一日扣除)
        if len(port_ret) > 0:
            port_ret.iloc[0] -= cost_per_rebal

        portfolio_returns.append(port_ret)
        benchmark_returns.append(bench_ret)
        trade_dates_used.append(rd)

        print(
            f"\r调仓 {i + 1}/{len(rebal_dates)} [{rd}]: 持仓 {len(top_k_symbols)} 只, "
            f"期间收益 {port_ret.sum():.2%}",
            end="",
        )
    print()

    if not portfolio_returns:
        print("ERROR: 无收益数据")
        return

    # 5. 拼接 & 计算指标
    port_series = pd.concat(portfolio_returns).sort_index()
    bench_series = pd.concat(benchmark_returns).sort_index()
    bench_series = bench_series.reindex(port_series.index).fillna(0)

    equity = (1 + port_series).cumprod() * 1_000_000
    bench_equity = (1 + bench_series).cumprod() * 1_000_000

    n_years = (port_series.index[-1] - port_series.index[0]).days / 365.25

    def calc_metrics(returns: pd.Series, equity: pd.Series, label: str) -> dict:
        total = equity.iloc[-1] / equity.iloc[0] - 1
        ann = (1 + total) ** (1 / n_years) - 1 if n_years > 0 else float("nan")
        vol = returns.std() * np.sqrt(252)
        sharpe = ann / vol if vol > 0 else float("nan")
        peak = equity.cummax()
        dd = (equity / peak - 1).min()
        calmar = ann / abs(dd) if dd < 0 else float("nan")
        win = (returns > 0).mean()
        rets_pos = returns[returns > 0].sum()
        rets_neg = -returns[returns < 0].sum()
        pf = rets_pos / rets_neg if rets_neg > 0 else float("inf")
        return {
            "label": label,
            "total_return": float(total),
            "annual_return": float(ann),
            "annual_volatility": float(vol),
            "sharpe": float(sharpe),
            "max_drawdown": float(dd),
            "calmar": float(calmar),
            "win_rate": float(win),
            "profit_factor": float(pf),
            "n_days": len(returns),
        }

    m_port = calc_metrics(port_series, equity, "13维Alpha组合")
    m_bench = calc_metrics(bench_series, bench_equity, "等权全市场基准")

    print("\n" + "=" * 80)
    print("回测结果")
    print("=" * 80)
    print(
        f"期间: {port_series.index[0].date()} ~ {port_series.index[-1].date()} ({n_years:.2f} 年)"
    )
    print(f"调仓次数: {len(holdings)} (月度)")
    print(f"持仓: top-{top_k} 等权, 单边成本 {cost_per_rebal * 100:.2f}%")
    print()
    print(f"{'指标':<20}{'13维Alpha组合':>18}{'等权基准':>18}")
    print(f"{'-' * 56}")
    for k, label in [
        ("total_return", "总收益"),
        ("annual_return", "年化收益"),
        ("annual_volatility", "波动率"),
        ("sharpe", "夏普比"),
        ("max_drawdown", "最大回撤"),
        ("calmar", "Calmar"),
        ("win_rate", "胜率"),
    ]:
        print(f"{label:<20}{m_port[k]:>18.2%}{m_bench[k]:>18.2%}")

    # 6. 保存
    result = {
        "strategy": "13dim_alpha_topk",
        "period": [str(port_series.index[0]), str(port_series.index[-1])],
        "n_years": n_years,
        "top_k": top_k,
        "n_rebal": len(holdings),
        "weights": DIM_WEIGHTS,
        "metrics_strategy": m_port,
        "metrics_benchmark": m_bench,
        "alpha_over_bench": m_port["annual_return"] - m_bench["annual_return"],
        "n_factors_per_dim": dim_scores.attrs.get("n_factors_used", {}),
    }
    with (OUT_DIR / "result.json").open("w") as f:
        json.dump(result, f, indent=2, default=str)

    curve_df = pd.DataFrame(
        {
            "strategy_equity": equity,
            "benchmark_equity": bench_equity,
            "strategy_ret": port_series,
            "benchmark_ret": bench_series,
        }
    )
    curve_df.to_csv(OUT_DIR / "equity_curve.csv")

    # holdings 保存
    holdings_df = pd.DataFrame(
        [
            {
                "date": h["date"],
                "rank": i + 1,
                "symbol": s,
                "score": float(h["scores"][i]),
            }
            for h in holdings
            for i, s in enumerate(h["symbols"])
        ]
    )
    holdings_df.to_csv(OUT_DIR / "holdings.csv", index=False)

    # 报告
    md = generate_md(result, m_port, m_bench)
    (OUT_DIR / "report.md").write_text(md)

    print(f"\n输出: {OUT_DIR}/")
    print("  result.json, equity_curve.csv, holdings.csv, report.md")


def generate_md(result: dict, m_port: dict, m_bench: dict) -> str:
    w_str = "\n".join(
        f"- {k}: {v:+.2f}" for k, v in result["weights"].items() if v != 0
    )
    n_factors = result.get("n_factors_per_dim", {})
    nf_str = (
        "\n".join(f"- {k}: {v}" for k, v in n_factors.items())
        if n_factors
        else "(未记录)"
    )

    return f"""# 13 维 Alpha 多因子选股策略 — 真实回测

## 1. 策略概要

- **数据**: `consolidated_v3` 日频因子 (544 个) + `load_market_panel` 真实收盘价
- **回测期间**: {result["period"][0]} ~ {result["period"][1]} ({result["n_years"]:.2f} 年)
- **调仓**: 月末, 共 {result["n_rebal"]} 次
- **持仓**: top-{result["top_k"]} 等权
- **成本**: 单次调仓 {result.get("top_k", 0)}/{result.get("top_k", 0)} 换手, 0.30% (双边)

## 2. 维度权重 (基于 13dim_alpha_summary)

{w_str}

## 3. 各维度因子数 (有真实因子支撑)

{nf_str}

## 4. 回测绩效

| 指标 | 13维Alpha组合 | 等权全市场基准 | 超额 |
|:---|---:|---:|---:|
| 总收益 | {m_port["total_return"]:.2%} | {m_bench["total_return"]:.2%} | {m_port["total_return"] - m_bench["total_return"]:.2%} |
| 年化收益 | {m_port["annual_return"]:.2%} | {m_bench["annual_return"]:.2%} | {m_port["annual_return"] - m_bench["annual_return"]:.2%} |
| 波动率 | {m_port["annual_volatility"]:.2%} | {m_bench["annual_volatility"]:.2%} | - |
| 夏普比 | {m_port["sharpe"]:.2f} | {m_bench["sharpe"]:.2f} | {m_port["sharpe"] - m_bench["sharpe"]:.2f} |
| 最大回撤 | {m_port["max_drawdown"]:.2%} | {m_bench["max_drawdown"]:.2%} | - |
| Calmar | {m_port["calmar"]:.2f} | {m_bench["calmar"]:.2f} | - |
| 胜率 | {m_port["win_rate"]:.2%} | {m_bench["win_rate"]:.2%} | - |
| 利润因子 | {m_port["profit_factor"]:.2f} | {m_bench["profit_factor"]:.2f} | - |

## 5. 关键发现

1. **超额年化收益**: {m_port["annual_return"] - m_bench["annual_return"]:+.2%}
   - 若显著为正: 13 维加权选股在该期间跑赢等权基准
   - 若接近 0: 维度信号在该期间失效
   - 若显著为负: 可能时高 active share + sample 噪声

2. **回撤对比**: 策略 vs 基准 max_drawdown, 衡量防守能力

3. **波动率对比**: 若策略波动显著低于基准 = 有效风控

## 6. 局限

- 仅 1.5 年回测, 样本不足, 不可外推
- SMB 用 `close * volume` 代理, 非真实流通市值
- 维度 z-score 用所有该维度因子等权均值, 未做因子合成调优
- 单边换手成本固定 0.30%, 未与真实换手率挂钩
- 等权持仓, 未做风控/止损
- 没有处理涨停/停牌/ST 等真实交易约束

## 7. 输出文件

- `result.json` — 结构化指标
- `equity_curve.csv` — 日收益 + 净值曲线
- `holdings.csv` — 每期持仓 + 综合得分
- `report.md` — 本报告
"""


if __name__ == "__main__":
    main()

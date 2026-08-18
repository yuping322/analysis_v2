"""全量真实选股回测 — 月频调仓 top-K.

使用 PRECISE_MAP 映射 + FactorCache 真实价格.
对比等权13维 vs P6基准.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(ROOT))

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.statistics.scoring.dimension_mapping import (
    batch_map_precise,
    get_all_dims,
)

FACTORS_DIR = ROOT / "data_cache/ml_data/factors_all"
OUT_DIR = (
    ROOT / "data_cache/temp/evaluation/market_analysis/final_report/backtest_final"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

DIMS = get_all_dims()

# 等权13维权重
EQ_WEIGHTS = dict.fromkeys(DIMS, 1 / 13)

# P6 参考: 年化 28.21%, Sharpe 1.30, 回撤 -38.57% (2018-2025)
P6_REF = {"annual_return": 0.2821, "sharpe": 1.30, "max_drawdown": -0.3857}
# ML-Ridge 参考: 年化 28.76%, Sharpe 1.54, 回撤 -13.26% (仅9个月)
ML_REF = {"annual_return": 0.2876, "sharpe": 1.54, "max_drawdown": -0.1326}


def load_factor(date_str: str) -> pd.DataFrame:
    year = date_str[:4]
    path = FACTORS_DIR / year / f"factors_{date_str.replace('-', '')}.parquet"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def load_dim_scores_from_cache(date_str: str) -> pd.DataFrame | None:
    """从 DimScoreCache 读取缓存, 用 PRECISE_MAP 算维度得分."""
    f = load_factor(date_str)
    if f.empty:
        return None
    f.index = f["symbol"].astype(str).str.lower() if "symbol" in f.columns else f.index

    factor_names = [c for c in f.columns if c not in ("symbol", "date")]
    mapping = batch_map_precise(factor_names)
    dim_to_factors: dict[str, list[str]] = {d: [] for d in DIMS}
    for fn, ds in mapping.items():
        for d in ds:
            if d in dim_to_factors:
                dim_to_factors[d].append(fn)

    result = pd.DataFrame(index=f.index, columns=DIMS, dtype=float)
    result[:] = 0.0
    for dim in DIMS:
        cols = [c for c in dim_to_factors[dim] if c in f.columns]
        if not cols:
            continue
        sub = f[cols].apply(pd.to_numeric, errors="coerce")
        z = (
            sub.sub(sub.mean(axis=0), axis=1)
            .div(sub.std(axis=0).replace(0, float("nan")), axis=1)
            .clip(-3, 3)
        )
        result[dim] = z.mean(axis=1)
    return result.fillna(0)


def get_rebalance_dates() -> list[str]:
    """获取所有可以利用的月末交易日 (因子存在)."""
    dates = []
    for y in range(2017, 2027):
        d = FACTORS_DIR / str(y)
        if not d.exists():
            continue
        for p in sorted(d.glob("factors_*.parquet")):
            ds = p.stem.replace("factors_", "")
            dates.append(f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}")
    df = pd.DataFrame({"date": pd.to_datetime(dates)})
    df["month"] = df["date"].dt.to_period("M")
    last = df.groupby("month")["date"].max().reset_index()
    return [d.strftime("%Y-%m-%d") for d in sorted(last["date"])]


def backtest(
    close: pd.DataFrame,
    rebal_dates: list[str],
    scheme: dict[str, float] | str,
    top_k: int = 30,
    cost: float = 0.003,
) -> dict:
    """月频调仓 top-K 等权回测.

    scheme: dict = 自定义权重, "equal" = 等权13维, "smb" = 单一SMB
    """
    if scheme == "equal":
        scheme = EQ_WEIGHTS

    daily_rets = []
    holdings = []

    for i, rd in enumerate(rebal_dates):
        scores = load_dim_scores_from_cache(rd)
        if scores is None:
            continue

        cscore = pd.Series(0.0, index=scores.index)
        for d, w in scheme.items():
            if d in scores.columns:
                cscore += w * scores[d]
        cscore = cscore.dropna()
        if len(cscore) < top_k * 2:
            continue

        top_syms = cscore.nlargest(top_k).index.tolist()
        close_syms = [s for s in top_syms if s in close.columns]
        if not close_syms:
            continue

        rd_ts = pd.Timestamp(rd)
        if i + 1 < len(rebal_dates):
            next_ts = pd.Timestamp(rebal_dates[i + 1])
        else:
            next_ts = close.index[-1]

        period_close = close.loc[rd_ts:next_ts, close_syms]
        if len(period_close) < 2:
            continue
        period_rets = period_close.pct_change().iloc[1:]
        if period_rets.empty:
            continue

        port = period_rets.mean(axis=1)
        port.iloc[0] -= cost
        daily_rets.append(port)
        holdings.append(len(close_syms))

    if not daily_rets:
        return {"daily_ret": pd.Series(dtype=float), "equity": pd.Series(dtype=float)}

    ret = pd.concat(daily_rets).sort_index()
    eq = (1 + ret).cumprod()
    return {"daily_ret": ret, "equity": eq, "holdings": holdings}


def metrics(equity: pd.Series, rets: pd.Series) -> dict:
    if len(rets) < 10:
        return {}
    n_years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / 365)
    total = equity.iloc[-1] / equity.iloc[0] - 1
    ann = (1 + total) ** (1 / n_years) - 1
    vol = rets.std() * np.sqrt(252)
    sharpe = ann / vol if vol > 0 else 0.0
    peak = equity.cummax()
    dd = (equity / peak - 1).min()
    calmar = ann / abs(dd) if dd < 0 else 0.0
    wins = (rets > 0).sum()
    win_rate = wins / len(rets)
    rp = rets[rets > 0].sum()
    rn = -rets[rets < 0].sum()
    pf = rp / rn if rn > 0 else float("inf")
    return {
        "total_return": float(total),
        "annual_return": float(ann),
        "annual_volatility": float(vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(dd),
        "calmar": float(calmar),
        "win_rate": float(win_rate),
        "profit_factor": float(pf),
        "n_days": len(rets),
        "n_years": float(n_years),
    }


def main():
    print("=" * 80)
    print("13维Alpha真实选股回测 — 全量")
    print("=" * 80)

    cache = FactorCache()
    print("加载收盘价...")
    mp = cache.load_market_panel("2017-01-01", "2026-07-07")
    close = mp["close"]
    close.columns = [c.lower() for c in close.columns]
    print(f"收盘价: {close.shape}, {close.index[0].date()} ~ {close.index[-1].date()}")

    rebal = get_rebalance_dates()
    print(f"调仓日: {len(rebal)} 个")

    # 参数扫描
    top_k_values = [20, 30, 50]
    cost_bps = 0.003  # 0.3%

    results = {}

    for tk in top_k_values:
        print(f"\n=== top-{tk} ===")
        res = backtest(close, rebal, "equal", top_k=tk, cost=cost_bps)
        m = metrics(res["equity"], res["daily_ret"])
        results[f"eq13_top{tk}"] = m
        print(
            f"  年化={m['annual_return']:.2%} 夏普={m['sharpe']:.2f} 回撤={m['max_drawdown']:.2%} 胜率={m['win_rate']:.2%}"
        )

    # top-30 也用三梯队固定权重
    scheme_a = {
        "小盘SMB(SMB)": 0.30,
        "现金流质量(CashFlow)": 0.20,
        "运营效率(Efficiency)": 0.15,
        "会计质量(Accounting)": 0.12,
        "分析师预期(Analyst)": 0.10,
        "进攻Alpha(Alpha)": 0.08,
        "防御底仓(Defense)": 0.03,
        "技术摆动(Oscillator)": 0.02,
        "交易活跃(Activity)": -0.05,
        "成长性(Growth)": 0.0,
        "杠杆风险(Leverage)": 0.0,
        "流动性偿债(Liquidity)": 0.0,
        "短线题材(Theme)": 0.0,
    }
    print("\n=== 三梯队固定 (top-30) ===")
    res = backtest(close, rebal, scheme_a, top_k=30, cost=cost_bps)
    m = metrics(res["equity"], res["daily_ret"])
    results["tier3_top30"] = m
    print(
        f"  年化={m['annual_return']:.2%} 夏普={m['sharpe']:.2f} 回撤={m['max_drawdown']:.2%}"
    )

    # 等权全市场基准 (从策略首日起)
    first_date = None
    for tk in top_k_values:
        r = results.get(f"eq13_top{tk}", {})
        if r.get("n_days", 0) > 0:
            first_date = pd.Timestamp(r.get("first_date", "2017-01-01"))
    ret_all = close.pct_change().dropna()
    # 用同一区间的全市场等权
    bench_rets = []
    for i, rd in enumerate(rebal):
        rd_ts = pd.Timestamp(rd)
        next_ts = pd.Timestamp(rebal[i + 1]) if i + 1 < len(rebal) else close.index[-1]
        period = close.loc[rd_ts:next_ts]
        if len(period) < 2:
            continue
        rets_p = period.pct_change().iloc[1:]
        if rets_p.empty:
            continue
        bench_rets.append(rets_p.mean(axis=1))

    if bench_rets:
        bench = pd.concat(bench_rets).sort_index()
        bench_eq = (1 + bench).cumprod()
        m_bench = metrics(bench_eq, bench)
        results["bench_equal_weight"] = m_bench
        print("\n--- 基准: 等权全市场 ---")
        print(
            f"  年化={m_bench['annual_return']:.2%} 夏普={m_bench['sharpe']:.2f} 回撤={m_bench['max_drawdown']:.2%}"
        )

    # 输出汇总
    print("\n" + "=" * 80)
    print("最终对比")
    print(f"{'策略':<30}{'年化':>10}{'夏普':>8}{'回撤':>10}{'胜率':>8}{'Calmar':>8}")
    print("-" * 74)
    for name, m in sorted(results.items()):
        print(
            f"{name:<30}{m.get('annual_return', 0):>10.2%}{m.get('sharpe', 0):>8.2f}{m.get('max_drawdown', 0):>10.2%}{m.get('win_rate', 0):>8.2%}{m.get('calmar', 0):>8.2f}"
        )
    print(
        f"{'P6 第二工资V1':<30}{'28.21%':>10}{'1.30':>8}{'-38.57%':>10}{'-':>8}{'-':>8}"
    )
    print(
        f"{'ML-Ridge (9mo)':<30}{'28.76%':>10}{'1.54':>8}{'-13.26%':>10}{'-':>8}{'-':>8}"
    )

    # 保存
    with (OUT_DIR / "result.json").open("w") as f:
        json.dump(results, f, indent=2, default=str, ensure_ascii=False)
    print(f"\n输出: {OUT_DIR}/result.json")


if __name__ == "__main__":
    main()

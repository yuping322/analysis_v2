"""步骤1c: 用 PRECISE_MAP 跑真实选股回测, 与旧映射对比.

基于 dim13_real_backtest.py, 复制并替换 mapping 逻辑.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(ROOT))
from analysis_v2.evaluation.statistics.scoring.dimension_mapping import get_all_dims
from scripts.research.dim_precise_map import precise_map_factor

FACTORS_DIR = ROOT / "data_cache/ml_data/factors_all"
OUT_DIR = ROOT / "data_cache/temp/evaluation/market_analysis/final_report/backtest_real"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DIMS_ORDER = get_all_dims()

# 三梯队固定权重 (同前)
SCHEME_A: dict[str, float] = {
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
SCHEME_B: dict[str, float] = {
    "小盘SMB(SMB)": 0.25,
    "现金流质量(CashFlow)": 0.18,
    "运营效率(Efficiency)": 0.15,
    "会计质量(Accounting)": 0.12,
    "分析师预期(Analyst)": 0.10,
    "进攻Alpha(Alpha)": 0.08,
    "防御底仓(Defense)": 0.04,
    "技术摆动(Oscillator)": 0.03,
    "流动性偿债(Liquidity)": 0.02,
    "成长性(Growth)": 0.02,
    "杠杆风险(Leverage)": 0.01,
    "交易活跃(Activity)": 0.0,
    "短线题材(Theme)": 0.0,
}
SCHEME_EQ = dict.fromkeys(DIMS_ORDER, 1 / 13)

SCHEMES = {
    "A_precise_三梯队固定": SCHEME_A,
    "B_precise_报告固定权重": SCHEME_B,
    "C_precise_等权13维": SCHEME_EQ,
}


def load_factor(date_str: str) -> pd.DataFrame:
    year = date_str[:4]
    path = FACTORS_DIR / year / f"factors_{date_str.replace('-', '')}.parquet"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def factor_to_dimension_scores_precise(df: pd.DataFrame) -> pd.DataFrame:
    """使用 PRECISE_MAP 做维度映射."""
    factor_names = [c for c in df.columns if c not in ("symbol", "date")]
    # 精确映射: 每个因子最多归属一个维度 (None=丢弃)
    dim_to_factors: dict[str, list[str]] = {d: [] for d in DIMS_ORDER}
    for f in factor_names:
        d = precise_map_factor(f)
        if d and d in dim_to_factors:
            dim_to_factors[d].append(f)

    result = pd.DataFrame(index=df.index, columns=DIMS_ORDER, dtype=float)
    result[:] = 0.0
    for dim in DIMS_ORDER:
        cols = [c for c in dim_to_factors[dim] if c in df.columns]
        if not cols:
            continue
        sub = df[cols].apply(pd.to_numeric, errors="coerce")
        z = sub.sub(sub.mean(axis=0), axis=1).div(
            sub.std(axis=0).replace(0, float("nan")), axis=1
        )
        z = z.clip(-3, 3)
        result[dim] = z.mean(axis=1)
    return result.fillna(0)


def composite_score(dim_scores: pd.DataFrame, weights: dict) -> pd.Series:
    score = pd.Series(0.0, index=dim_scores.index)
    for d, w in weights.items():
        if d in dim_scores.columns:
            score = score + w * dim_scores[d]
    return score


def backtest(
    close_panel: pd.DataFrame,
    rebal_dates: list[str],
    scheme: dict,
    top_k: int = 30,
    cost: float = 0.003,
) -> dict:
    daily_rets = []
    holdings_rec = []
    n_rebal = 0
    for i, rd_str in enumerate(rebal_dates):
        factor_df = load_factor(rd_str)
        if factor_df.empty:
            continue
        factor_df.index = (
            factor_df["symbol"].astype(str).str.lower()
            if "symbol" in factor_df.columns
            else factor_df.index
        )

        dim_scores = factor_to_dimension_scores_precise(factor_df)
        cscore = composite_score(dim_scores, scheme).dropna()
        if len(cscore) < top_k * 2:
            continue
        top_syms = cscore.nlargest(top_k).index.tolist()
        close_syms = [s for s in top_syms if s in close_panel.columns]
        if not close_syms:
            continue

        rd_ts = pd.Timestamp(rd_str)
        if i + 1 < len(rebal_dates):
            next_ts = pd.Timestamp(rebal_dates[i + 1])
        else:
            next_ts = close_panel.index[-1]
        period_close = close_panel.loc[rd_ts:next_ts, close_syms]
        if len(period_close) < 2:
            continue
        period_rets = period_close.pct_change().iloc[1:]
        if period_rets.empty:
            continue
        port_ret = period_rets.mean(axis=1)
        port_ret.iloc[0] -= cost
        daily_rets.append(port_ret)
        holdings_rec.append({"date": rd_str, "n": len(close_syms)})
        n_rebal += 1

    if not daily_rets:
        return {
            "daily_ret": pd.Series(dtype=float),
            "equity": pd.Series(dtype=float),
            "n_rebal": 0,
        }
    ret = pd.concat(daily_rets).sort_index()
    return {"daily_ret": ret, "equity": (1 + ret).cumprod(), "n_rebal": n_rebal}


def get_rebalance_dates() -> list[str]:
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


def calc_metrics(equity: pd.Series, rets: pd.Series, label: str) -> dict:
    if len(rets) < 10:
        return {"label": label}
    n_years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / 365)
    total = equity.iloc[-1] / equity.iloc[0] - 1
    ann = (1 + total) ** (1 / n_years) - 1 if n_years > 0 else float("nan")
    vol = rets.std() * np.sqrt(252)
    sharpe = ann / vol if vol > 0 else float("nan")
    peak = equity.cummax()
    dd = (equity / peak - 1).min()
    calmar = ann / abs(dd) if dd < 0 else float("nan")
    win = (rets > 0).mean()
    rp = rets[rets > 0].sum()
    rn = -rets[rets < 0].sum()
    pf = rp / rn if rn > 0 else float("inf")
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
        "n_days": len(rets),
        "n_years": float(n_years),
    }


def load_close() -> pd.DataFrame:
    from analysis_v2.core import FactorCache

    c = FactorCache()
    mp = c.load_market_panel("2017-01-01", "2026-07-07")
    close = mp["close"]
    close.columns = [col.lower() for col in close.columns]
    return close


def main():
    print("=" * 80)
    print("PRECISE_MAP 选股回测 — vs 旧映射")
    print("=" * 80)

    close = load_close()
    print(f"收盘价: {close.shape}, {close.index[0].date()} ~ {close.index[-1].date()}")
    rebal_dates = get_rebalance_dates()
    print(f"调仓日: {len(rebal_dates)}")

    top_k = 30
    results = {}
    for name, scheme in SCHEMES.items():
        print(f"\n--- {name} ---")
        res = backtest(close, rebal_dates, scheme, top_k=top_k, cost=0.003)
        if res["n_rebal"] == 0:
            print("  SKIP")
            continue
        m = calc_metrics(res["equity"], res["daily_ret"], name)
        print(
            f"  调仓={res['n_rebal']}次  年化={m['annual_return']:>7.2%}  夏普={m['sharpe']:>5.2f}  回撤={m['max_drawdown']:>7.2%}  胜率={m['win_rate']:>5.2%}"
        )
        results[name] = {"metrics": m, "equity": res["equity"]}

    # 旧映射数据 (从之前运行的结果读取或硬编码)
    old_metrics = {
        "A_三梯队固定(旧)": {
            "annual_return": 0.0858,
            "sharpe": 0.34,
            "max_drawdown": -0.3466,
            "win_rate": 0.5405,
        },
        "B_报告固定权重(旧)": {
            "annual_return": 0.0949,
            "sharpe": 0.37,
            "max_drawdown": -0.3496,
            "win_rate": 0.5284,
        },
        "C_等权13维(旧)": {
            "annual_return": 0.1566,
            "sharpe": 0.54,
            "max_drawdown": -0.4749,
            "win_rate": 0.5420,
        },
    }

    print("\n" + "=" * 80)
    print("新旧映射对比")
    print("-" * 80)
    print(f"{'策略':<32}{'年化':>8}{'夏普':>8}{'回撤':>10}{'胜率':>8}")
    print("-" * 64)
    for name, r in results.items():
        m = r["metrics"]
        print(
            f"{name:<32}{m['annual_return']:>8.2%}{m['sharpe']:>8.2f}{m['max_drawdown']:>10.2%}{m['win_rate']:>8.2%}"
        )
    for name, m in old_metrics.items():
        print(
            f"{name:<32}{m['annual_return']:>8.2%}{m['sharpe']:>8.2f}{m['max_drawdown']:>10.2%}{m['win_rate']:>8.2%}"
        )
    print(f"{'P6 第二工资V1':<32}{'28.21%':>8}{'1.30':>8}{'-38.57%':>10}{'-':>8}")

    print(f"\n输出: {OUT_DIR}/")


if __name__ == "__main__":
    main()

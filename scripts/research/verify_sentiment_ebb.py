#!/usr/bin/env python3
"""
验证情绪退潮系统在现有数据上的效果。

情绪退潮定义（代理指标）:
  A. 市场宽度：站上MA20个股比例 < 15%
  B. 成交量萎缩：总成交额 / 20日均值 < 0.6
  C. 涨跌比：上涨家数 / 总家数 < 0.25
  综合：≥2个信号触发退潮

叠加到 P6 (SecondSalaryV1) 策略上，对比有无保护的效果。

用法:
  uv run python3 scripts/research/verify_sentiment_ebb.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.cli_output import done, header, print_table, subheader, summary
from analysis_v2.core.factor_cache import FactorCache

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

START = "2024-01-01"
END = "2026-06-01"

P6_WEIGHTS = {
    "prod_low_close_var": 0.30,
    "prod_low_volume_var": 0.25,
    "prod_low_turnover_20d": 0.25,
    "prod_close_rank_std": 0.20,
}
P6_FACTORS = list(P6_WEIGHTS.keys())
TOP_K = 30
REBALANCE_FREQ = 20
MIN_MA20 = 20
MIN_AVG20 = 20


def compute_breadth(close: pd.DataFrame) -> pd.Series:
    """市场宽度：站上MA20的个股比例。"""
    ma20 = close.rolling(MIN_MA20).mean()
    above = close > ma20
    cnt = above.apply(lambda r: r.sum(), axis=1)
    tot = above.apply(lambda r: r.notna().sum(), axis=1)
    return cnt / tot.replace(0, np.nan)


def compute_volume_ratio(amount: pd.DataFrame) -> pd.Series:
    """成交量萎缩比：总成交额 / 20日均值。"""
    total = amount.sum(axis=1)
    avg20 = total.rolling(MIN_AVG20).mean()
    return total / avg20.replace(0, np.nan)


def compute_ad_ratio(close: pd.DataFrame) -> pd.Series:
    """涨跌比：上涨家数 / 总家数。"""
    chg = close.diff()
    up = chg.apply(lambda r: (r > 0).sum(), axis=1)
    tot = chg.apply(lambda r: r.notna().sum(), axis=1)
    return up / tot.replace(0, np.nan)


def compute_metrics(port_returns: pd.Series) -> dict:
    """计算绩效指标。"""
    clean = port_returns.dropna()
    n = len(clean)
    if n < 5:
        return {}
    cum = (1 + clean).cumprod()
    total_ret = float(cum.iloc[-1]) - 1.0
    ann_ret = (1.0 + total_ret) ** (252.0 / n) - 1.0
    ann_vol = float(clean.std() * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 1e-10 else 0.0
    peak = cum.expanding().max()
    dd = (cum - peak) / peak
    max_dd = float(dd.min())
    calmar = ann_ret / abs(max_dd) if max_dd < -1e-10 else 0.0
    win_rate = float((clean > 0).mean())
    return {
        "total_return": round(total_ret, 6),
        "annual_return": round(ann_ret, 6),
        "annual_vol": round(ann_vol, 6),
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(max_dd, 6),
        "calmar": round(calmar, 4),
        "win_rate": round(win_rate, 4),
        "n_days": n,
    }


def run_backtest(
    composite: pd.DataFrame,
    returns: pd.DataFrame,
    ebb_signal: pd.Series | None,
    top_k: int = TOP_K,
    rebalance_freq: int = REBALANCE_FREQ,
) -> pd.Series:
    """简化回测：间隔 rebalance_freq 日调仓，等权持仓 top_k 只股票。

    当 ebb_signal 为 True 时空仓。
    """
    idx = composite.index
    n = len(idx)
    port_ret = pd.Series(0.0, index=idx)

    for r_start in range(0, n, rebalance_freq):
        r_end = min(r_start + rebalance_freq, n)
        hold_dates = idx[r_start:r_end]
        rebal_date = idx[r_start]

        scores = composite.loc[rebal_date].dropna()
        if len(scores) < top_k:
            continue
        top_stocks = scores.sort_values(ascending=False).head(top_k).index

        for dt in hold_dates:
            if ebb_signal is not None and dt in ebb_signal.index and ebb_signal.loc[dt]:
                port_ret.loc[dt] = 0.0
                continue
            if dt not in returns.index:
                continue
            daily_ret = returns.loc[dt]
            avail = top_stocks.intersection(daily_ret.dropna().index)
            if len(avail) > 0:
                port_ret.loc[dt] = float(daily_ret[avail].mean())

    return port_ret


def _pct(s: pd.Series) -> str:
    return f"{s.mean() * 100:.1f}%"


def _fmt_val(v: float) -> str:
    return f"{v * 100:.2f}%"


def load_data(
    cache: FactorCache,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """加载行情数据与日收益率，对齐日期后返回。"""
    subheader("加载行情数据")
    print(f"  范围: {START} → {END}")
    panels = cache.load_market_panel(START, END)
    close = panels.get("close")
    amount = panels.get("amount")
    if close is None:
        print("  ❌ 无法加载 close 数据，退出")
        sys.exit(1)
    print(f"  close:  {close.shape[0]} 天 × {close.shape[1]} 只股票")
    if amount is not None:
        print(f"  amount: {amount.shape[0]} 天 × {amount.shape[1]} 只股票")

    subheader("加载日收益率")
    returns = cache.daily_returns(START, END)
    print(f"  returns: {returns.shape[0]} 天 × {returns.shape[1]} 只股票")

    common = close.index.intersection(returns.index)
    close = close.loc[common]
    returns = returns.loc[common]
    if amount is not None:
        amount = amount.loc[common]
    return close, returns, amount


def compute_signals(
    close: pd.DataFrame,
    amount: pd.DataFrame | None,
) -> dict[str, pd.Series]:
    """计算三个退潮信号及其综合信号。"""
    subheader("计算情绪退潮信号")
    breadth = compute_breadth(close)
    vol_ratio = (
        compute_volume_ratio(amount) if amount is not None else pd.Series(dtype=float)
    )
    ad_ratio = compute_ad_ratio(close)
    sig_a = breadth < 0.15
    sig_b = (
        vol_ratio < 0.6
        if amount is not None
        else pd.Series(index=close.index, dtype=bool)
    )
    sig_c = ad_ratio < 0.25
    combined = sig_a.astype(int) + sig_b.astype(int) + sig_c.astype(int)
    ebb = combined >= 2
    print(f"  A 市场宽度(MA20<15%):    {_pct(sig_a)}  ({sig_a.sum()}/{len(sig_a)})")
    print(f"  B 成交量萎缩(<0.6):      {_pct(sig_b)}  ({sig_b.sum()}/{len(sig_b)})")
    print(f"  C 涨跌比(<0.25):         {_pct(sig_c)}  ({sig_c.sum()}/{len(sig_c)})")
    print(f"  综合信号(≥2个):          {_pct(ebb)}  ({ebb.sum()}/{len(ebb)})")
    return {"a": sig_a, "b": sig_b, "c": sig_c, "combined": ebb}


def build_composite(cache: FactorCache, idx: pd.Index) -> pd.DataFrame | None:
    """加载 P6 因子并合成综合得分。"""
    subheader("加载 P6 因子")
    factors = cache.get_many(P6_FACTORS, START, END, ffill_days=5)
    avail_factors = [k for k in P6_FACTORS if k in factors]
    missing = [k for k in P6_FACTORS if k not in factors]
    if missing:
        print(f"  ⚠ 缺失: {missing}")
    print(f"  可用: {avail_factors}")

    composite = None
    for name in avail_factors:
        w = P6_WEIGHTS[name]
        f = factors[name].reindex(index=idx, columns=None)
        if composite is None:
            composite = pd.DataFrame(0.0, index=f.index, columns=f.columns)
        rank = f.rank(axis=1, pct=True)
        composite += w * rank
    return composite


def run_comparison(
    composite: pd.DataFrame,
    returns: pd.DataFrame,
    ebb: pd.Series,
) -> tuple[dict, dict]:
    """运行有/无退潮保护的回测并返回指标。"""
    subheader("回测对比")
    port_raw = run_backtest(composite, returns, ebb_signal=None)
    port_protected = run_backtest(composite, returns, ebb)
    return compute_metrics(port_raw), compute_metrics(port_protected)


def print_comparison(m_raw: dict, m_protected: dict) -> None:
    """打印策略对比表和保护效果。"""
    rows = []
    for label, m in [("无退潮保护", m_raw), ("有退潮保护", m_protected)]:
        if m:
            rows.append(
                {
                    "策略": label,
                    "年化收益": _fmt_val(m["annual_return"]),
                    "年化波动": _fmt_val(m["annual_vol"]),
                    "夏普比": f"{m['sharpe']:.3f}",
                    "最大回撤": _fmt_val(m["max_drawdown"]),
                    "Calmar": f"{m['calmar']:.3f}",
                    "胜率": _fmt_val(m["win_rate"]),
                }
            )
    print_table(
        pd.DataFrame(rows).set_index("策略"), title="P6 SecondSalaryV1 策略对比"
    )

    if m_raw and m_protected:
        dd_improve = (m_protected["max_drawdown"] - m_raw["max_drawdown"]) * 100
        ret_diff = (m_protected["annual_return"] - m_raw["annual_return"]) * 100
        sharpe_diff = m_protected["sharpe"] - m_raw["sharpe"]
        summary(
            {
                "最大回撤改善": f"{dd_improve:+.2f} 百分点",
                "年化收益变化": f"{ret_diff:+.2f} 百分点",
                "夏普比变化": f"{sharpe_diff:+.3f}",
            },
            title="保护效果",
        )


def save_result(
    signals: dict[str, pd.Series],
    m_raw: dict,
    m_protected: dict,
) -> None:
    """保存结果到 JSON。"""
    out_dir = Path("data_cache/temp/research/sentiment_ebb_verify")
    out_dir.mkdir(parents=True, exist_ok=True)
    sig_a = signals["a"]
    sig_b = signals["b"]
    ebb = signals["combined"]
    result = {
        "signal_triggers": {
            "method_a_breadth_pct": float(sig_a.mean()),
            "method_b_volume_pct": float(sig_b.mean()),
            "method_c_ad_ratio_pct": float(signals["c"].mean()),
            "combined_ebb_pct": float(ebb.mean()),
            "total_days": len(ebb),
            "trigger_days": int(ebb.sum()),
        },
        "no_filter": m_raw,
        "with_filter": m_protected,
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, default=str, ensure_ascii=False),
    )


def print_monthly_ebb(signals: dict[str, pd.Series]) -> None:
    """打印月度退潮概率分布。"""
    subheader("退潮信号时间分布")
    ebb = signals["combined"]
    ebb_df = pd.DataFrame(
        {
            "date": ebb.index,
            "ebb": ebb.values,
            "breadth": signals["a"].values,
            "ad_ratio": signals["c"].values,
        }
    )
    if signals["b"].dtype == bool or not signals["b"].isna().all():
        ebb_df["volume_ratio"] = signals["b"].values
    ebb_df["month"] = ebb_df["date"].to_numpy().astype("datetime64[M]")
    monthly = ebb_df.groupby("month")["ebb"].mean()
    print("  月度退潮概率:")
    for m_val, v in monthly.items():
        bar_count = int(v * 20)
        print(
            f"    {pd.Timestamp(m_val).strftime('%Y-%m')}: {v * 100:5.1f}% {'█' * bar_count}"
        )
    print(f"  总均值:      {ebb.mean() * 100:5.1f}%")


def main() -> None:
    header("情绪退潮系统验证", char="=", width=64)
    cache = FactorCache()
    close, returns, amount = load_data(cache)
    signals = compute_signals(close, amount)
    composite = build_composite(cache, close.index)
    if composite is None:
        print("  ❌ 无可用因子")
        sys.exit(1)
    m_raw, m_protected = run_comparison(composite, returns, signals["combined"])
    print_comparison(m_raw, m_protected)
    save_result(signals, m_raw, m_protected)
    print_monthly_ebb(signals)
    done()


if __name__ == "__main__":
    main()

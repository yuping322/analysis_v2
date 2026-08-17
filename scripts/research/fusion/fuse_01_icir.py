#!/usr/bin/env python3
"""fuse_01 — IC-IR 加权融合 vs 等权 baseline。

核心:
  - 每月滚动: 过去 60 天算每个因子的 mean_IC × IR = ICIR
  - 排除 ICIR < 0 的因子
  - 权重 = ICIR_i / Σ|ICIR_j|
  - 持有期 21 天
  - 对比等权 baseline

因子:
  corr_c10_amt20, bias_20, rsi_14, money_flow_20,
  amt_1m_3m, mom_1y, ma_20, str_salience (从 close 逐日计算)

数据: 2024-01-01 → 2026-06-01

用法:
  uv run python3 scripts/research/fusion/fuse_01_icir.py
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core.cli_output import header, print_table
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.factor_cache import FactorCache

logger = logging.getLogger(__name__)

FACTOR_NAMES = [
    "corr_c10_amt20",
    "bias_20",
    "rsi_14",
    "money_flow_20",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
]
START = "2024-01-01"
END = "2026-06-01"
TRAIN_DAYS = 60
HOLD_DAYS = 21
MIN_STOCKS = 30
TOP_PCT = 0.3


def compute_str_salience(
    close: pd.DataFrame, window: int = 5, delta: float = 1.0
) -> pd.DataFrame:
    """STR = sum(|r_i|^δ × sign(r_i)) / sum(|r_i|^δ)"""
    ret = close.pct_change().dropna(how="all")
    dates = ret.index
    symbols = ret.columns
    result = pd.DataFrame(index=dates, columns=symbols, dtype=float)
    for i in range(window, len(dates)):
        chunk = ret.iloc[i - window : i]
        abs_delta = chunk.abs() ** delta
        numer = (abs_delta * chunk.apply(np.sign)).sum(skipna=True)
        denom = abs_delta.sum(skipna=True)
        result.iloc[i] = numer / denom.replace(0, np.nan)
    return result


def compute_portfolio_return(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    top_pct: float = 0.3,
) -> pd.Series:
    """多空组合日收益 (top/bottom 百分位)."""
    common = factor.index.intersection(returns.index)
    common_syms = factor.columns.intersection(returns.columns)
    f = factor.loc[common, common_syms]
    r = returns.loc[common, common_syms]
    ls_ret = []
    for dt in common:
        f_t = f.loc[dt].dropna().sort_values()
        r_t = r.loc[dt]
        idx = f_t.index.intersection(r_t.index)
        if len(idx) < MIN_STOCKS:
            ls_ret.append(np.nan)
            continue
        f_t, r_t = f_t[idx], r_t[idx]
        n = max(1, int(len(f_t) * top_pct))
        ls_ret.append(float(r_t[f_t.index[-n:]].mean() - r_t[f_t.index[:n]].mean()))
    return pd.Series(index=common, data=ls_ret, name="ls_return")


def compute_metrics(ret: pd.Series) -> dict[str, float]:
    ret = ret.dropna()
    if len(ret) < 5:
        return {"ann_ret": 0, "sharpe": 0, "max_dd": 0, "calmar": 0, "monthly_win": 0}
    ann_ret = float(ret.mean() * 252)
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0
    cum = (1 + ret).cumprod()
    max_dd = float((cum / cum.cummax() - 1).min())
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else np.inf
    monthly = ret.resample("ME").apply(lambda x: x.sum())
    monthly_win = float((monthly > 0).mean())
    return {
        "ann_ret": round(ann_ret, 6),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 6),
        "calmar": round(calmar, 4),
        "monthly_win": round(monthly_win, 4),
    }


def run() -> dict:
    t0 = time.time()
    header("IC-IR Weighted Fusion (fuse_01)")

    # 1. 加载因子
    cache = FactorCache()
    factors, returns = cache.with_returns(FACTOR_NAMES, START, END, ffill_days=5)
    avail = list(factors.keys())
    print(f"  可用因子: {avail}")

    # fallback for money_flow_20
    if "money_flow_20" not in avail:
        print("  money_flow_20 不可用 → 尝试 flow_net_mom_20")
        alt = cache.get("flow_net_mom_20", START, END, ffill_days=5)
        if not alt.empty:
            factors["money_flow_20"] = alt
            avail.append("money_flow_20")
            print("  ✓ 已替代")

    # 2. 计算 str_salience
    print("  计算 str_salience (STR)...")
    try:
        ohlcv = cache.load_market_panel(START, END)
        if "close" in ohlcv:
            close_p = ohlcv["close"]
            common_syms = returns.columns.intersection(close_p.columns)
            close_p = close_p[common_syms]
            str_sal = compute_str_salience(close_p)
            if not str_sal.empty and str_sal.notna().sum().sum() > 1000:
                factors["str_salience"] = str_sal
                avail.append("str_salience")
                print("  ✓ str_salience 已加入")
    except Exception as e:
        print(f"  str_salience 计算失败: {e}")

    print(f"  最终因子: {avail}")
    factor_names = avail

    # 3. 对齐日期
    date_sets = [set(factors[n].index) for n in factor_names] + [set(returns.index)]
    common_dates = sorted(set.intersection(*date_sets))
    if len(common_dates) < TRAIN_DAYS + HOLD_DAYS:
        print(f"  数据不足: {len(common_dates)} d")
        return {}

    returns = returns.loc[common_dates]
    panels = {n: factors[n].loc[common_dates] for n in factor_names}
    n_days = len(common_dates)

    # 4. 等权 baseline
    print(f"\n  等权 baseline ({n_days} 天)...")
    ew_portfolio = pd.Series(0.0, index=common_dates)
    for name in factor_names:
        ls = compute_portfolio_return(panels[name], returns, top_pct=TOP_PCT)
        ew_portfolio = ew_portfolio + ls / len(factor_names)
    ew_metrics = compute_metrics(ew_portfolio)

    # 5. IC-IR 加权 (rolling 60d train, 21d hold)
    print(f"  IC-IR 加权 (train {TRAIN_DAYS}d, hold {HOLD_DAYS}d)...")
    eval_ = FactorEval()
    icir_portfolio = pd.Series(0.0, index=common_dates)

    i = TRAIN_DAYS
    while i + HOLD_DAYS <= n_days:
        train_end = i
        hold_start = i
        hold_end = min(i + HOLD_DAYS, n_days)
        hold_dates = common_dates[hold_start:hold_end]

        icir_vals = {}
        for name in factor_names:
            tf = panels[name].iloc[:train_end]
            tr = returns.iloc[:train_end]
            ic_s = eval_.ic(tf, tr, min_stocks=MIN_STOCKS)
            ic_clean = ic_s.dropna()
            if len(ic_clean) < 10:
                icir_vals[name] = 0.0
                continue
            mean_ic = float(ic_clean.mean())
            std_ic = float(ic_clean.std())
            ir = mean_ic / std_ic * np.sqrt(len(ic_clean)) if std_ic > 0 else 0.0
            icir = mean_ic * ir
            icir_vals[name] = icir if icir > 0 else 0.0

        abs_sum = sum(abs(v) for v in icir_vals.values())
        if abs_sum > 0:
            weights = {k: v / abs_sum for k, v in icir_vals.items()}
        else:
            weights = {k: 1.0 / len(icir_vals) for k in icir_vals}

        for name in factor_names:
            hf = panels[name].loc[hold_dates]
            hr = returns.loc[hold_dates]
            ls = compute_portfolio_return(hf, hr, top_pct=TOP_PCT)
            icir_portfolio.loc[hold_dates] = (
                icir_portfolio.loc[hold_dates].values + ls.values * weights[name]
            )

        i += HOLD_DAYS

    icir_metrics = compute_metrics(icir_portfolio)

    # 6. 打印对比
    cmp = pd.DataFrame(
        {
            "Baseline (等权)": [
                f"{ew_metrics['ann_ret'] * 100:.2f}%",
                f"{ew_metrics['sharpe']:.2f}",
                f"{ew_metrics['max_dd'] * 100:.2f}%",
                f"{ew_metrics['calmar']:.2f}",
                f"{ew_metrics['monthly_win'] * 100:.1f}%",
            ],
            "IC-IR 加权": [
                f"{icir_metrics['ann_ret'] * 100:.2f}%",
                f"{icir_metrics['sharpe']:.2f}",
                f"{icir_metrics['max_dd'] * 100:.2f}%",
                f"{icir_metrics['calmar']:.2f}",
                f"{icir_metrics['monthly_win'] * 100:.1f}%",
            ],
        },
        index=["年化收益", "Sharpe", "最大回撤", "Calmar", "月胜率"],
    )
    print_table(cmp, title="IC-IR 加权融合 vs 等权 Baseline")

    # 7. 保存
    run_id = f"fuse_01_icir_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(CACHE_DIR) / "temp" / "research" / "fusion" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "strategy": icir_metrics,
        "baseline": ew_metrics,
        "params": {
            "factors": factor_names,
            "start": START,
            "end": END,
            "train_days": TRAIN_DAYS,
            "hold_days": HOLD_DAYS,
            "top_pct": TOP_PCT,
        },
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False)
    )
    print(f"\n  结果已保存: {out_dir}/result.json")

    header("Done")
    print(f"  耗时: {time.time() - t0:.1f}s")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
    run()

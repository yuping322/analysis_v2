"""fusion_01 — IC 加权融合 vs 等权 baseline。

使用 sliding window：
- 前 6 个月（~126 个交易日）计算每个因子的历史 IC 均值
- 权重 = abs(IC_i) / sum(abs(IC_all))
- 下 1 个月按该权重持仓，每日滚动前移
- 对比等权 baseline

输出写入 data_cache/temp/research/fusion/fusion_01_ic_weighted_<timestamp>/
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.cli_output import header, print_table
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.evaluation.unified import FactorEval

logger = logging.getLogger(__name__)

# ── 参数 ──────────────────────────────────────────────────────────────────────

FACTOR_NAMES = [
    "corr_c10_amt20",
    "corr_c10_only",
    "bias_20",
    "rsi_14",
    "money_flow_20",  # 可能不可用
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
]
START = "2024-01-01"
END = "2026-06-01"
TRAIN_DAYS = 126  # ~6 个月交易日
HOLD_DAYS = 21  # ~1 个月交易日
MIN_STOCKS = 30
TOP_PCT = 0.3  # 做多 top 30%，做空 bottom 30%


# ── 辅助函数 ──────────────────────────────────────────────────────────────────


def compute_portfolio_return(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    top_pct: float = 0.3,
) -> pd.Series:
    """用 top/bottom 百分位做多空组合，返回日收益序列。"""
    common_dates = factor.index.intersection(returns.index)
    common_symbols = factor.columns.intersection(returns.columns)
    f = factor.loc[common_dates, common_symbols]
    r = returns.loc[common_dates, common_symbols]

    ls_ret = []
    for dt in common_dates:
        f_t = f.loc[dt].dropna().sort_values()
        r_t = r.loc[dt]
        common = f_t.index.intersection(r_t.index)
        if len(common) < MIN_STOCKS:
            ls_ret.append(np.nan)
            continue
        f_t = f_t[common]
        r_t = r_t[common]
        n_top = max(1, int(len(f_t) * top_pct))
        long_idx = f_t.index[-n_top:]
        short_idx = f_t.index[:n_top]
        ls_ret.append(float(r_t[long_idx].mean() - r_t[short_idx].mean()))

    return pd.Series(index=common_dates, data=ls_ret, name="ls_return")


def compute_metrics(ret: pd.Series) -> dict[str, float]:
    """计算年化收益、Sharpe、MDD、Calmar。"""
    ret = ret.dropna()
    if len(ret) < 5:
        return {"ann_ret": 0, "sharpe": 0, "max_dd": 0, "calmar": 0, "monthly_win": 0}
    ann_ret = float(ret.mean() * 252)
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0
    cum = (1 + ret).cumprod()
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max
    max_dd = float(dd.min())
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else np.inf
    # 月胜率
    monthly = ret.resample("ME").apply(lambda x: x.sum())
    monthly_win = float((monthly > 0).mean())
    return {
        "ann_ret": round(ann_ret, 6),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 6),
        "calmar": round(calmar, 4),
        "monthly_win": round(monthly_win, 4),
    }


def compute_str_salience_from_close(
    close: pd.DataFrame,
    window: int = 5,
    delta: float = 1.0,
) -> pd.DataFrame:
    """从 close 面板计算 str_salience 因子。

    STR = sum(|r_i|^δ * sign(r_i)) / sum(|r_i|^δ)   (i = latest `window` days)
    返回 date×symbol DataFrame。
    """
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


# ── 主流程 ────────────────────────────────────────────────────────────────────


def run() -> dict:  # noqa: C901, PLR0912, PLR0915
    t0 = time.time()
    header("IC Weighted Fusion (fusion_01)")

    # 1. 加载因子
    cache = FactorCache()
    factors, returns = cache.with_returns(FACTOR_NAMES, START, END, ffill_days=5)

    avail = list(factors.keys())
    print(f"  可用因子: {avail}")

    # 如果 money_flow_20 不可用，尝试替代
    if "money_flow_20" not in avail:
        print("  money_flow_20 不可用，尝试 flow_net_mom_20...")
        alt_factors = {"money_flow_20": "flow_net_mom_20"}
        for alias, actual in alt_factors.items():
            if alias not in factors:
                alt = cache.get(actual, START, END, ffill_days=5)
                if not alt.empty:
                    factors[alias] = alt
                    print(f"  替代: {alias} ← {actual}")

    # 尝试计算 str_salience
    print("  尝试从 close 计算 str_salience...")
    try:
        ohlcv = cache.load_market_panel(START, END)
        if "close" in ohlcv:
            close_panel = ohlcv["close"]
            # 对齐日期
            common_symbols = returns.columns.intersection(close_panel.columns)
            close_panel = close_panel[common_symbols]
            str_sal = compute_str_salience_from_close(close_panel)
            if not str_sal.empty and str_sal.notna().sum().sum() > 1000:
                factors["str_salience"] = str_sal
                print("  str_salience 已加入")
    except Exception as e:
        print(f"  str_salience 计算失败: {e}")

    print(f"  最终因子: {list(factors.keys())}")

    # 2. 对齐日期
    date_sets = [set(f.index) for f in factors.values()] + [set(returns.index)]
    common_dates = sorted(set.intersection(*date_sets))
    if len(common_dates) < TRAIN_DAYS + HOLD_DAYS:
        print(f"  数据不足: {len(common_dates)} 天 (需要 {TRAIN_DAYS + HOLD_DAYS})")
        return {}

    returns = returns.loc[common_dates]
    for name in factors:
        factors[name] = factors[name].loc[common_dates]

    n = len(common_dates)

    # 3. 等权 baseline
    print(f"\n  计算等权 baseline ({n} 个交易日)...")
    ew_portfolio = pd.Series(0.0, index=common_dates)
    for name in factors:
        ls = compute_portfolio_return(factors[name], returns, top_pct=TOP_PCT)
        ew_portfolio = ew_portfolio + ls / len(factors)
    ew_metrics = compute_metrics(ew_portfolio)

    # 4. IC 加权融合 (sliding window)
    print(f"  计算 IC 加权 (训练 {TRAIN_DAYS}d, 持有 {HOLD_DAYS}d)...")
    eval_ = FactorEval()
    ic_weighted_portfolio = pd.Series(0.0, index=common_dates)

    i = TRAIN_DAYS
    while i + HOLD_DAYS <= n:
        train_end = i
        hold_start = i
        hold_end = min(i + HOLD_DAYS, n)
        hold_dates = common_dates[hold_start:hold_end]

        # Training: compute IC for each factor
        ic_means = {}
        for name, panel in factors.items():
            train_factor = panel.iloc[:train_end]
            train_returns = returns.iloc[:train_end]
            ic_s = eval_.ic(train_factor, train_returns, min_stocks=MIN_STOCKS)
            ic_clean = ic_s.dropna()
            ic_means[name] = float(ic_clean.mean()) if len(ic_clean) > 10 else 0.0

        # Weights from IC
        abs_sum = sum(abs(v) for v in ic_means.values())
        if abs_sum > 0:
            weights = {k: abs(v) / abs_sum for k, v in ic_means.items()}
        else:
            weights = {k: 1.0 / len(ic_means) for k in ic_means}

        # Hold period
        for name, panel in factors.items():
            hold_factor = panel.loc[hold_dates]
            hold_returns = returns.loc[hold_dates]
            ls = compute_portfolio_return(hold_factor, hold_returns, top_pct=TOP_PCT)
            ic_weighted_portfolio.loc[hold_dates] = (
                ic_weighted_portfolio.loc[hold_dates].values + ls.values * weights[name]
            )

        i += HOLD_DAYS

    icw_metrics = compute_metrics(ic_weighted_portfolio)

    # 5. 打印对比
    cmp = pd.DataFrame(
        {
            "等权(Baseline)": [
                f"{ew_metrics['ann_ret'] * 100:.2f}%",
                f"{ew_metrics['sharpe']:.2f}",
                f"{ew_metrics['max_dd'] * 100:.2f}%",
                f"{ew_metrics['calmar']:.2f}",
                f"{ew_metrics['monthly_win'] * 100:.1f}%",
            ],
            "IC加权": [
                f"{icw_metrics['ann_ret'] * 100:.2f}%",
                f"{icw_metrics['sharpe']:.2f}",
                f"{icw_metrics['max_dd'] * 100:.2f}%",
                f"{icw_metrics['calmar']:.2f}",
                f"{icw_metrics['monthly_win'] * 100:.1f}%",
            ],
        },
        index=["年化收益", "Sharpe", "最大回撤", "Calmar", "月胜率"],
    )
    print_table(cmp, title="IC 加权融合 vs 等权 Baseline")

    # 6. 保存结果
    run_id = f"fusion_01_ic_weighted_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(CACHE_DIR) / "temp" / "research" / "fusion" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "strategy": icw_metrics,
        "baseline": ew_metrics,
        "params": {
            "factors": list(factors.keys()),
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
    elapsed = time.time() - t0
    print(f"  耗时: {elapsed:.1f}s")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
    run()

"""fuse_03 — Black-Litterman 融合。
先验等权 + 后验 IC/IR 视图调整，月滚动 60d 训练 → 21d 持有。
对比: 等权 vs BL。

输出写入 data_cache/temp/research/fusion/fuse_03_black_litterman_<timestamp>/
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
    "corr_c10_only",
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
TAU = 0.05
DELTA = 2.5


def compute_str_salience_from_close(
    close: pd.DataFrame,
    window: int = 5,
    delta: float = 1.0,
) -> pd.DataFrame:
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


def black_litterman(
    w_prior: np.ndarray,
    cov: np.ndarray,
    Q: np.ndarray,
    P: np.ndarray,
    tau: float = TAU,
    delta: float = DELTA,
) -> np.ndarray:
    N = len(w_prior)
    pi = delta * cov @ w_prior
    tau_cov = tau * cov
    tau_cov_inv = np.linalg.inv(tau_cov)
    omega = np.diag(np.diag(P @ tau_cov @ P.T)) + 1e-10 * np.eye(N)
    omega_inv = np.linalg.inv(omega)
    M_inv = np.linalg.inv(tau_cov_inv + P.T @ omega_inv @ P)
    w_bl = M_inv @ (tau_cov_inv @ pi + P.T @ omega_inv @ Q)
    w_bl = np.maximum(w_bl, 0)
    total = w_bl.sum()
    return w_bl / total if total > 0 else np.ones(N) / N


def compute_long_short_return(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    top_pct: float = 0.3,
) -> pd.Series:
    """Pre-compute daily long-short return for one factor.
    Returns Series indexed by date.
    """
    common_dates = factor.index.intersection(returns.index)
    common_symbols = factor.columns.intersection(returns.columns)
    f = factor.loc[common_dates, common_symbols]
    r = returns.loc[common_dates, common_symbols]

    ls = pd.Series(0.0, index=common_dates, dtype=float)
    for dt in common_dates:
        f_t = f.loc[dt].dropna().sort_values()
        if len(f_t) < MIN_STOCKS:
            ls[dt] = np.nan
            continue
        r_t = r.loc[dt].reindex(f_t.index)
        usable = r_t.notna()
        if usable.sum() < MIN_STOCKS:
            ls[dt] = np.nan
            continue
        f_t = f_t[usable]
        r_t = r_t[usable]
        n_top = max(1, int(len(f_t) * top_pct))
        long_idx = f_t.index[-n_top:]
        short_idx = f_t.index[:n_top]
        ls[dt] = float(r_t[long_idx].mean() - r_t[short_idx].mean())
    return ls


def compute_metrics(ret: pd.Series) -> dict[str, float]:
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
    header("Black-Litterman Fusion (fuse_03)")

    cache = FactorCache()
    factors, returns = cache.with_returns(FACTOR_NAMES, START, END, ffill_days=5)
    avail = list(factors.keys())
    print(f"  可用因子: {avail}")

    if "money_flow_20" not in avail:
        print("  money_flow_20 不可用 → flow_net_mom_20")
        alt = cache.get("flow_net_mom_20", START, END, ffill_days=5)
        if not alt.empty:
            factors["money_flow_20"] = alt
            avail.append("money_flow_20")

    print("  计算 str_salience...")
    try:
        ohlcv = cache.load_market_panel(START, END)
        if "close" in ohlcv:
            common_syms = returns.columns.intersection(ohlcv["close"].columns)
            str_sal = compute_str_salience_from_close(ohlcv["close"][common_syms])
            if not str_sal.empty and str_sal.notna().sum().sum() > 1000:
                factors["str_salience"] = str_sal
                avail.append("str_salience")
                print("  str_salience 已加入")
    except Exception as e:
        print(f"  str_salience 跳过: {e}")

    final_names = list(factors.keys())
    N = len(final_names)
    print(f"  最终因子 ({N}): {final_names}")

    date_sets = [set(f.index) for f in factors.values()] + [set(returns.index)]
    common_dates = sorted(set.intersection(*date_sets))
    if len(common_dates) < TRAIN_DAYS + HOLD_DAYS:
        print(f"  数据不足: {len(common_dates)}d")
        return {}

    returns = returns.loc[common_dates]
    for name in final_names:
        factors[name] = factors[name].loc[common_dates]
    n = len(common_dates)

    # Pre-compute long-short return for each factor (heavy part, done once)
    print("  预计算每个因子的 long-short 收益...")
    ls_cache: dict[str, pd.Series] = {}
    for name in final_names:
        ls_cache[name] = compute_long_short_return(factors[name], returns)
    ls_df = pd.DataFrame({name: ls_cache[name] for name in final_names})
    print(f"  LS 面板: {ls_df.shape}")

    ew_portfolio = ls_df.mean(axis=1)
    ew_metrics = compute_metrics(ew_portfolio)

    eval_ = FactorEval()
    bl_portfolio = pd.Series(0.0, index=common_dates, dtype=float)
    weight_history = []

    i = TRAIN_DAYS
    while i + HOLD_DAYS <= n:
        train_end = i
        hold_start = i
        hold_end = min(i + HOLD_DAYS, n)
        hold_dates = common_dates[hold_start:hold_end]

        train_ls = ls_df.iloc[:train_end]
        train_returns = returns.iloc[:train_end]

        ic_list = []
        ir_list = []
        for name in final_names:
            train_f = factors[name].iloc[:train_end]
            ic_s = eval_.ic(train_f, train_returns, min_stocks=MIN_STOCKS)
            ic_c = ic_s.dropna()
            if len(ic_c) < 10:
                ic_list.append(0.0)
                ir_list.append(0.0)
            else:
                m = float(ic_c.mean())
                s = float(ic_c.std())
                ir_list.append(m / s if s > 1e-10 else 0.0)
                ic_list.append(m)

        ic_arr = np.array(ic_list)
        ir_arr = np.array(ir_list)
        Q = ic_arr * ir_arr

        # Factor covariance from training LS returns
        train_ls_clean = train_ls.dropna()
        if len(train_ls_clean) < 10:
            cov_matrix = np.eye(N) * 0.01
        else:
            cov_matrix = train_ls_clean.cov().values
            cov_matrix = np.where(np.isnan(cov_matrix), 0, cov_matrix)
            cov_matrix += 1e-8 * np.eye(N)

        P_mat = np.eye(N)
        w_prior = np.ones(N) / N

        w_bl = black_litterman(w_prior, cov_matrix, Q, P_mat, tau=TAU, delta=DELTA)

        bl_ls = ls_df.loc[hold_dates] @ w_bl
        bl_portfolio.loc[hold_dates] = bl_ls.values

        weight_history.append(
            {
                "window_start": str(pd.Timestamp(common_dates[hold_start])),
                "window_end": str(pd.Timestamp(common_dates[hold_end - 1])),
                "weights": {final_names[j]: round(float(w_bl[j]), 6) for j in range(N)},
                "ic": {final_names[j]: round(ic_arr[j], 6) for j in range(N)},
                "ir": {final_names[j]: round(ir_arr[j], 6) for j in range(N)},
            }
        )

        i += HOLD_DAYS

    bl_metrics = compute_metrics(bl_portfolio)

    cmp = pd.DataFrame(
        {
            "等权(Baseline)": [
                f"{ew_metrics['ann_ret'] * 100:.2f}%",
                f"{ew_metrics['sharpe']:.2f}",
                f"{ew_metrics['max_dd'] * 100:.2f}%",
                f"{ew_metrics['calmar']:.2f}",
                f"{ew_metrics['monthly_win'] * 100:.1f}%",
            ],
            "Black-Litterman": [
                f"{bl_metrics['ann_ret'] * 100:.2f}%",
                f"{bl_metrics['sharpe']:.2f}",
                f"{bl_metrics['max_dd'] * 100:.2f}%",
                f"{bl_metrics['calmar']:.2f}",
                f"{bl_metrics['monthly_win'] * 100:.1f}%",
            ],
        },
        index=["年化收益", "Sharpe", "最大回撤", "Calmar", "月胜率"],
    )
    print_table(cmp, title="Black-Litterman vs 等权 Baseline")

    avg_weights = dict.fromkeys(final_names, 0.0)
    for wh in weight_history:
        for n in final_names:
            avg_weights[n] += wh["weights"][n]
    if weight_history:
        for n in final_names:
            avg_weights[n] = round(avg_weights[n] / len(weight_history), 6)
    print("\n  平均 BL 权重:")
    for n, w in sorted(avg_weights.items(), key=lambda x: -x[1]):
        print(f"    {n}: {w:.4f}")

    run_id = f"fuse_03_black_litterman_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(CACHE_DIR) / "temp" / "research" / "fusion" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "strategy": bl_metrics,
        "baseline": ew_metrics,
        "avg_bl_weights": avg_weights,
        "weight_history": weight_history,
        "params": {
            "factors": final_names,
            "start": START,
            "end": END,
            "train_days": TRAIN_DAYS,
            "hold_days": HOLD_DAYS,
            "tau": TAU,
            "delta": DELTA,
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

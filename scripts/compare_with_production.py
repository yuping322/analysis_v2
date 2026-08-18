"""5因子复合策略 vs 生产策略(P1-P6) 全方位对比

- 同期同数据 → 同一起跑线
- IC比较 + 回测比较
- 排名输出
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# ── 配置 ────────────────────────────────────────────────────────────────
PERIOD = ("2025-01-01", "2026-06-30")  # 与 5因子分析一致
BT_PERIODS: list[tuple[str, str, str]] = [
    ("2025全年", "2025-01-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
]

OUTPUT_DIR = ROOT / "data_cache/temp/evaluation/production_comparison"
TOP_K = 30
COST_BP = 0.8  # 8bp 单边
REBALANCE = "10d"

# ── 5因子原始定义 (from build_best_5factor.py) ──────────────────────────
FACTOR_DIRS: dict[str, float] = {
    "volume_1m": -1.0,  # 低量→好
    "cap_signal": -1.0,  # 低成交额→好
    "lq_amihud": 1.0,  # 高非流动性→好  (raw: median of |ret|/amount)
    "price_1m": 1.0,  # 高动量→好 (实际反转, IC-dynamic 自适应)
    "sue": 1.0,  # 高盈余意外→好
}

# ── 加载行情 ────────────────────────────────────────────────────────────


def load_market(start: str, end: str) -> dict[str, pd.DataFrame]:
    """加载行情, 返回 wide DataFrames (date×symbol)."""
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    ohlcv = cache.load_market_panel(start, end)
    Close = ohlcv["close"]
    volume = ohlcv["volume"]
    amount = ohlcv["amount"]
    # 衍生面板
    returns = Close.pct_change()
    open_p = ohlcv["open"]
    vwap = amount / volume.clip(lower=1)
    adv60 = volume.rolling(60, min_periods=10).mean()
    adv20 = volume.rolling(20, min_periods=5).mean()

    # 等权基准
    eq_ret = Close.pct_change().mean(axis=1)  # date index

    print(f"  [行情] {Close.shape[1]} stocks, {len(Close)} dates", file=sys.stderr)
    return {
        "close": Close,
        "open": open_p,
        "volume": volume,
        "amount": amount,
        "vwap": vwap,
        "returns": returns,
        "adv60": adv60,
        "adv20": adv20,
        "ret_1d": Close.pct_change(),
        "eq_ret": eq_ret,
    }


# ── 生产因子计算 ────────────────────────────────────────────────────────

_PROD_EXPRESSIONS: dict[str, str] = {
    "prod_amt_std": "-1 * rank(ts_std(amount, 10))",
    "prod_pv_anomaly_std": "-1 * ts_std(negate(zscore(close/open-1) + zscore(close)), 15)",
    "prod_vol_mean_decline": "-1 * rank(ts_av_diff(adv60, 20))",
    "prod_close_rank_std": "-1 * rank(ts_std(rank(close), 15))",
    "prod_amp_vol_std": "-1 * ts_std(negate(zscore(volume) + zscore(close)), 13)",
    "prod_indneut_ret_amt_std": "-1 * rank(ts_std(returns * amount, 10))",
    "prod_reversal_5d": "rank(-1 * ts_sum(returns, 5))",
    "prod_low_turnover_20d": "rank(-1 * ts_mean(volume / adv20, 20))",
    "prod_vwap_price_std": "-1 * rank(ts_std(rank(vwap * close), 15))",
    "prod_pv_neg_corr_10d": "rank(negate(ts_corr(close, volume, 10)))",
    "prod_delta_pv_neg_corr": "rank(negate(ts_corr(ts_delta(close, 5), ts_delta(volume, 5), 15)))",
    "prod_close_std": "-1 * rank(ts_std(close, 15))",
    "prod_ret_amt_std": "-1 * rank(ts_std(returns * amount, 10))",
    "prod_intraday_ret_std": "-1 * rank(ts_std(close/open - 1, 15))",
    "prod_rel_volume_momentum": "rank(decay_linear(amount / ts_mean(amount, 20), 5))",
    "prod_vwap_deviation_decay": "rank(-1 * decay_linear(close / vwap, 5))",
    "prod_low_close_var": "rank(-1 * (ts_std(close, 20) ** 2))",
    "prod_low_volume_var": "rank(-1 * (ts_std(volume, 20) ** 2))",
    "prod_volume_amplitude": "-1 * ts_std(negate(zscore(amount) + zscore(close)), 13)",
    "prod_ret_vol_combo": "-1 * ts_std(negate(zscore(returns) + zscore(volume)), 10)",
    "prod_vwap_vol_combo": "-1 * ts_std(negate(zscore(vwap) + zscore(volume)), 13)",
    "prod_indneut_pv_neg_corr": "rank(negate(ts_corr(close, volume, 10)))",
    "prod_indneut_price_momentum": "-1 * rank(ts_delta(close, 20))",
    "prod_indneut_ret_vol": "rank(-1 * ts_std(returns, 10))",
    "prod_vol_exchange_ratio": "rank(amount / ts_std(volume, 20))",
    "prod_fund_flow_corr": "-1 * rank(ts_corr(close, amount, 60))",
    "prod_indneut_pv_neg_corr": "rank(negate(ts_corr(close, volume, 10)))",
    "prod_indneut_price_momentum": "-1 * rank(ts_delta(close, 20))",
    "prod_indneut_ret_vol": "rank(-1 * ts_std(returns, 10))",
    "prod_vwap_vol_combo": "-1 * ts_std(negate(zscore(vwap) + zscore(volume)), 13)",
}


def compute_production_factors(
    market: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

    """计算全部生产因子."""
    panel_stub = market["close"].copy()
    raw_cols = market
    t0 = time.time()
    panels: dict[str, pd.DataFrame] = {}
    for fname, expr in _PROD_EXPRESSIONS.items():
        try:
            r = evaluate_panel_expression(expr, panel_stub, raw_columns=raw_cols)
            # evaluate_panel_expression 返回 MultiIndex(date,symbol) Series → 展开为 Wide DataFrame
            if isinstance(r, pd.Series):
                r = r.unstack()
            panels[fname] = r
        except Exception as e:
            print(f"  WARN: {fname} failed: {e}", file=sys.stderr)
    print(
        f"  [生产因子] {len(panels)} factors in {time.time() - t0:.1f}s",
        file=sys.stderr,
    )
    return panels


# ── 我们的5因子 ─────────────────────────────────────────────────────────


def compute_our_factors(
    market: dict[str, pd.DataFrame], lookback: int = 21
) -> dict[str, pd.DataFrame]:
    """计算 volume_1m, cap_signal, lq_amihud, price_1m, sue."""
    t0 = time.time()
    Close = market["close"]
    volume = market["volume"]
    amount = market["amount"]

    # 填充
    vol_ma = volume.rolling(lookback, min_periods=5).mean()
    # volume_1m: 低量好, 方向 -1
    panels: dict[str, pd.DataFrame] = {
        "volume_1m": -vol_ma,  # -1方向: 低量→高分
        "cap_signal": -(Close / (amount + 1)),  # -1方向: 低成交额→高分
        "lq_amihud": Close.pct_change().abs() / (amount + 1),  # 原值, +1方向
        "price_1m": Close / Close.shift(lookback) - 1,  # +1方向
    }
    panels["lq_amihud"] = panels["lq_amihud"].rolling(lookback, min_periods=5).median()

    # SUE from consolidated_full
    sue_dfs = []
    consol_dir = ROOT / "data_cache/factors/consolidated_full"
    import pyarrow.parquet as pq

    t1, t2 = pd.Timestamp(PERIOD[0]), pd.Timestamp(PERIOD[1])
    for yr_dir in sorted(consol_dir.iterdir()):
        if not yr_dir.is_dir():
            continue
        try:
            int(yr_dir.name)
        except ValueError:
            continue
        for fp in sorted(yr_dir.glob("*.parquet")):
            try:
                dt = pd.Timestamp(fp.stem)
            except Exception:
                continue
            if dt < t1 or dt > t2:
                continue
            try:
                cols = pq.read_schema(fp).names
            except Exception:
                continue
            avail = [c for c in ["sue", "yoy_eps"] if c in cols]
            if not avail:
                continue
            try:
                df = pd.read_parquet(fp, columns=["symbol", *avail])
            except Exception:
                continue
            df["date"] = str(dt.date())
            sue_dfs.append(df)

    if sue_dfs:
        all_sue = pd.concat(sue_dfs, ignore_index=True)
        all_sue["symbol"] = all_sue["symbol"].str.strip().str.lower()
        sue_val = all_sue.pivot_table(
            index="date", columns="symbol", values="sue", aggfunc="first"
        )
        sue_val.index = pd.DatetimeIndex(sue_val.index)
        panels["sue"] = sue_val
        print(f"  [SUE] {len(sue_val)} dates with SUE data", file=sys.stderr)
    else:
        panels["sue"] = pd.DataFrame(
            index=Close.index, columns=Close.columns, dtype=float
        )

    # 统一宽表格式 + 填充NaN
    for name in list(panels.keys()):
        if isinstance(panels[name], pd.Series):
            panels[name] = panels[name].unstack()
        if name != "sue":
            panels[name] = panels[name].fillna(0)

    print(f"  [我们的5因子] {time.time() - t0:.1f}s", file=sys.stderr)
    return panels


# ── 前向收益 ────────────────────────────────────────────────────────────


def compute_fwd_rets(
    Close: pd.DataFrame, windows: list[int] = [5, 20]
) -> dict[str, pd.DataFrame]:
    return {f"fwd{w}d": Close.pct_change(w).shift(-w) for w in windows}


# ── IC计算 ──────────────────────────────────────────────────────────────


def compute_rank_ic(factor_panel: pd.DataFrame, ret_panel: pd.DataFrame) -> np.ndarray:
    """截面Spearman IC, 返回IC数组."""
    ic_vals = []
    common = factor_panel.index.intersection(ret_panel.index)
    for d in common:
        fv = factor_panel.loc[d].values
        rv = ret_panel.loc[d].reindex(factor_panel.columns).values
        mask = np.isfinite(fv) & np.isfinite(rv)
        if mask.sum() < 30:
            continue
        ic, _ = stats.spearmanr(fv[mask], rv[mask])
        if np.isfinite(ic):
            ic_vals.append(ic)
    return np.array(ic_vals)


def ic_summary(ic_vals: np.ndarray) -> dict[str, float]:
    if len(ic_vals) < 5:
        return {"mean": 0, "std": 0, "ir": 0, "n": 0}
    m, s = float(np.mean(ic_vals)), float(np.std(ic_vals))
    return {
        "mean": m,
        "std": s,
        "ir": m / (s + 1e-10) * np.sqrt(252),
        "pos_pct": float((ic_vals > 0).mean()),
        "n": len(ic_vals),
    }


# ── IC-动态复合 ─────────────────────────────────────────────────────────


def build_ic_dynamic_composite(
    panels: dict[str, pd.DataFrame], fwd5d: pd.DataFrame, window: int = 40
) -> pd.DataFrame:
    """IC-动态加权 生成复合信号."""
    names = ["volume_1m", "cap_signal", "lq_amihud", "price_1m", "sue"]
    names = [n for n in names if n in panels]
    if len(names) < 2:
        return pd.DataFrame()

    # 预先计算每日IC
    daily_ics: dict[str, dict[str, float]] = {}
    for n in names:
        ic_vals = compute_rank_ic(panels[n], fwd5d)
        common = panels[n].index.intersection(fwd5d.index)
        daily_ics[n] = {}
        for idx, d in enumerate(common):
            if idx < len(ic_vals):
                daily_ics[n][str(d.date())] = float(ic_vals[idx])

    # 确保所有面板是 Wide DataFrame 并且索引对齐
    for n in names:
        if isinstance(panels[n], pd.Series):
            panels[n] = panels[n].unstack()
    ref = panels[names[0]]
    if isinstance(ref.index, pd.MultiIndex):
        for n in names:
            try:
                panels[n] = panels[n].unstack()
            except Exception:
                continue
        ref = panels[names[0]]

    all_dates = sorted(ref.index)
    result = pd.DataFrame(0.5, index=all_dates, columns=ref.columns)

    for dt in all_dates:
        dt_str = str(dt.date())
        if dt not in ref.index:
            continue
        weights = {}
        dirs = {}
        for n in names:
            ic_vals = [v for d, v in daily_ics[n].items() if d < dt_str and pd.notna(v)]
            if len(ic_vals) >= 10:
                w = float(np.mean(ic_vals[-window:]))
                dirs[n] = 1.0 if w >= 0 else -1.0
                weights[n] = abs(w)
            else:
                weights[n] = 0.0
                dirs[n] = 1.0

        active = [n for n in names if weights.get(n, 0) > 1e-8]
        if len(active) < 2:
            continue

        tw = sum(weights[n] for n in active)
        for n in active:
            w = weights[n] / tw * dirs[n]
            if dt in panels[n].index:
                rk = panels[n].loc[dt].rank(pct=True)
                result.loc[dt] += (rk.reindex(result.columns).fillna(0.5) - 0.5) * w

    return result


# ── 策略定义 ────────────────────────────────────────────────────────────

# 复刻 P1-P6 权重 来自 eval_production2.py
STRATEGIES: dict[str, dict[str, Any]] = {
    "P1_集中V1": {
        "factors": [
            "prod_amt_std",
            "prod_pv_anomaly_std",
            "prod_vol_mean_decline",
            "prod_close_rank_std",
            "prod_amp_vol_std",
            "prod_indneut_ret_amt_std",
        ],
        "weights": dict.fromkeys(
            [
                "prod_amt_std",
                "prod_pv_anomaly_std",
                "prod_vol_mean_decline",
                "prod_close_rank_std",
                "prod_amp_vol_std",
                "prod_indneut_ret_amt_std",
            ],
            1 / 6,
        ),
        "group": "生产策略",
    },
    "P3_集中V3": {
        "factors": [
            "prod_amt_std",
            "prod_pv_anomaly_std",
            "prod_vol_mean_decline",
            "prod_close_rank_std",
            "prod_amp_vol_std",
            "prod_indneut_ret_amt_std",
            "prod_reversal_5d",
            "prod_low_turnover_20d",
        ],
        "weights": {
            "prod_amt_std": 0.14167,
            "prod_pv_anomaly_std": 0.14167,
            "prod_vol_mean_decline": 0.14167,
            "prod_close_rank_std": 0.14167,
            "prod_amp_vol_std": 0.14167,
            "prod_indneut_ret_amt_std": 0.14167,
            "prod_reversal_5d": 0.075,
            "prod_low_turnover_20d": 0.075,
        },
        "group": "生产策略",
    },
    "P4_最佳V5": {
        "factors": [
            "prod_amt_std",
            "prod_pv_anomaly_std",
            "prod_vol_mean_decline",
            "prod_close_rank_std",
            "prod_vwap_price_std",
            "prod_pv_neg_corr_10d",
            "prod_amp_vol_std",
            "prod_delta_pv_neg_corr",
            "prod_indneut_ret_amt_std",
            "prod_close_std",
            "prod_ret_amt_std",
            "prod_intraday_ret_std",
            "prod_rel_volume_momentum",
            "prod_vwap_deviation_decay",
            "prod_low_close_var",
            "prod_low_volume_var",
            "prod_volume_amplitude",
            "prod_ret_vol_combo",
            "prod_vwap_vol_combo",
            "prod_indneut_pv_neg_corr",
            "prod_indneut_price_momentum",
            "prod_indneut_ret_vol",
            "prod_vol_exchange_ratio",
            "prod_fund_flow_corr",
        ],
        "weights": {
            "prod_amt_std": 0.04,
            "prod_pv_anomaly_std": 0.04,
            "prod_vol_mean_decline": 0.04,
            "prod_close_rank_std": 0.04,
            "prod_vwap_price_std": 0.04,
            "prod_pv_neg_corr_10d": 0.04,
            "prod_amp_vol_std": 0.04,
            "prod_delta_pv_neg_corr": 0.04,
            "prod_indneut_ret_amt_std": 0.04,
            "prod_close_std": 0.04,
            "prod_ret_amt_std": 0.04,
            "prod_intraday_ret_std": 0.04,
            "prod_rel_volume_momentum": 0.04,
            "prod_vwap_deviation_decay": 0.04,
            "prod_low_close_var": 0.04,
            "prod_low_volume_var": 0.04,
            "prod_volume_amplitude": 0.04,
            "prod_ret_vol_combo": 0.04,
            "prod_vwap_vol_combo": 0.04,
            "prod_indneut_pv_neg_corr": 0.04,
            "prod_indneut_price_momentum": 0.04,
            "prod_indneut_ret_vol": 0.04,
            "prod_vol_exchange_ratio": 0.06,
            "prod_fund_flow_corr": 0.06,
        },
        "group": "生产策略",
    },
    "P6_第二工资V1": {
        "factors": [
            "prod_low_close_var",
            "prod_low_volume_var",
            "prod_low_turnover_20d",
            "prod_close_rank_std",
        ],
        "weights": {
            "prod_low_close_var": 0.30,
            "prod_low_volume_var": 0.25,
            "prod_low_turnover_20d": 0.25,
            "prod_close_rank_std": 0.20,
        },
        "group": "生产策略",
    },
    "VolAmihud(vol+amihud)": {
        "factors": ["volume_1m", "lq_amihud"],
        "weights": {"volume_1m": 0.5, "lq_amihud": 0.5},
        "group": "5因子",
    },
    "等权5因子": {
        "factors": ["volume_1m", "cap_signal", "lq_amihud", "price_1m", "sue"],
        "weights": dict.fromkeys(
            ["volume_1m", "cap_signal", "lq_amihud", "price_1m", "sue"], 1 / 5
        ),
        "group": "5因子",
    },
}

from analysis_v2.factors.cross_section_ops import build_composite as _build_composite


def build_composite_score(factor_panels: dict, weights: dict) -> pd.DataFrame:
    """等权/固定加权 复合信号."""
    try:
        return _build_composite(factor_panels, weights)
    except Exception:
        return pd.DataFrame()
        comp += (
            rk.reindex(index=comp.index, columns=comp.columns).fillna(0.5) - 0.5
        ) * w
    return comp


# ── 回测引擎 ───────────────────────────────────────────────────────────


def backtest(
    composite: pd.DataFrame,
    ret_1d: pd.DataFrame,
    top_k: int = 30,
    rebalance: str = "10d",
    cost_bp: float = 0.8,
) -> dict[str, float]:
    """Long-Only Top-K 等权回测."""
    common = sorted(composite.index.intersection(ret_1d.index))
    if len(common) < 20:
        return {
            "total_return": 0,
            "annual_return": 0,
            "sharpe": 0,
            "max_drawdown": 0,
            "win_rate": 0,
            "n_days": 0,
            "trades": 0,
        }

    # 解析 rebalance 频率
    rebal_days = (
        int(rebalance.replace("d", "")) if rebalance.replace("d", "").isdigit() else 10
    )

    cum_ret = 0.0
    daily_rets = []
    trade_count = 0

    for i in range(0, len(common), rebal_days):
        batch = common[i : i + rebal_days]
        rebal_date = batch[0]
        if rebal_date not in composite.index:
            continue
        scores = composite.loc[rebal_date].dropna()
        if len(scores) < top_k:
            continue
        selected = scores.sort_values(ascending=False).head(top_k).index

        # 持有期日收益
        for d in batch[1:]:
            if d in ret_1d.index:
                rets = ret_1d.loc[d].reindex(selected).values
                rets = rets[np.isfinite(rets)]
                if len(rets) > 0:
                    daily_rets.append(float(np.mean(rets)))
                else:
                    daily_rets.append(0.0)

        # 交易成本 (减在 rebalance 第一天)
        if i > 0 and len(daily_rets) > 0:
            daily_rets[-len(batch) + 1] -= cost_bp / 10000

        trade_count += 1

    if not daily_rets:
        return {
            "total_return": 0,
            "annual_return": 0,
            "sharpe": 0,
            "max_drawdown": 0,
            "win_rate": 0,
            "n_days": 0,
            "trades": 0,
        }

    rets_arr = np.array(daily_rets)
    cum = np.cumprod(1 + rets_arr) - 1
    total_ret = float(cum[-1])
    n_days = len(rets_arr)
    ann_ret = float((1 + total_ret) ** (252 / max(n_days, 1)) - 1)
    sharpe = float(np.mean(rets_arr) / (np.std(rets_arr) + 1e-10) * np.sqrt(252))

    # 最大回撤
    cum_val = np.cumprod(1 + rets_arr)
    peak = np.maximum.accumulate(cum_val)
    dd = cum_val / peak - 1
    max_dd = float(np.min(dd))

    win_rate = float((rets_arr > 0).mean())

    return {
        "total_return": total_ret,
        "annual_return": ann_ret,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "win_rate": win_rate,
        "n_days": n_days,
        "trades": trade_count,
    }


# ── 输出 ────────────────────────────────────────────────────────────────


def fmt_pct(v: float) -> str:
    return f"{v * 100:+5.1f}%" if abs(v) < 10 else f"{v * 100:+6.1f}%"


def fmt(v: float, d: int = 2) -> str:
    return f"{v:+{d + 3}.{d}f}"


# ── 主流程 ──────────────────────────────────────────────────────────────


def main():
    t0 = time.time()
    start, end = PERIOD
    OUT = OUTPUT_DIR
    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 70, file=sys.stderr)
    print("  5因子复合策略 vs 生产策略(P1-P6) 对比", file=sys.stderr)
    print(f"  周期: {start} → {end}", file=sys.stderr)
    print("=" * 70, file=sys.stderr)

    # 1. 加载行情
    print("\n[1] 加载行情...", file=sys.stderr)
    market = load_market(start, end)
    Close = market["close"]
    ret_1d = market["ret_1d"]

    # 2. 计算因子
    print("\n[2] 计算因子...", file=sys.stderr)
    prod_factors = compute_production_factors(market)
    our_factors = compute_our_factors(market)
    all_factors = {**prod_factors, **our_factors}

    # 3. 前向收益
    fwd_rets = compute_fwd_rets(Close, [5, 20])
    fwd5d = fwd_rets["fwd5d"]

    # 4. 因子 IC 比较
    print("\n[3] 因子 IC 比较 (fwd5d)...", file=sys.stderr)
    all_ic: dict[str, dict] = {}
    for name, fp in all_factors.items():
        ic_vals = compute_rank_ic(fp, fwd5d)
        if len(ic_vals) >= 10:
            all_ic[name] = ic_summary(ic_vals)

    # 排名 - top 15 by IC
    sorted_ic = sorted(all_ic.items(), key=lambda x: abs(x[1]["mean"]), reverse=True)

    # 打印排名
    print(
        f"\n{'#':>3} {'因子':<32} {'IC':>8} {'IR':>8} {'正%':>6} {'天数':>6}",
        file=sys.stderr,
    )
    print("-" * 65, file=sys.stderr)
    rank_ic: dict[str, int] = {}
    for i, (name, ic) in enumerate(sorted_ic[:30]):
        sig = ""
        rank_ic[name] = i + 1
        print(
            f"{i + 1:3d} {name:<32} {ic['mean']:+7.4f} {ic['ir']:+7.2f} {ic['pos_pct']:5.0%} {ic['n']:5d}{sig}",
            file=sys.stderr,
        )

    # 5. 策略回测
    print("\n[4] 策略回测 (Long-Only, Top-K=30, 10d rebalance)...", file=sys.stderr)

    # 构建复合信号
    bt_results: dict[str, dict] = {}

    # 固定加权策略
    for sname, sdef in STRATEGIES.items():
        avail = [f for f in sdef["factors"] if f in all_factors]
        if not avail:
            continue
        weights = {
            f: sdef["weights"][f] / sum(sdef["weights"].get(f, 0) for f in avail)
            for f in avail
        }
        composite = build_composite_score(all_factors, weights)
        bt = backtest(
            composite, ret_1d, top_k=TOP_K, rebalance=REBALANCE, cost_bp=COST_BP
        )
        bt_results[sname] = bt
        print(
            f"  {sname:<20} 年化={fmt_pct(bt['annual_return'])}  Sharpe={fmt(bt['sharpe'])}  "
            f"回撤={fmt_pct(bt['max_drawdown'])}  Win={bt['win_rate']:.0%}  N={bt['n_days']}d",
            file=sys.stderr,
        )

    # IC-动态复合 (单独)
    print("\n[5] IC-动态复合信号...", file=sys.stderr)
    ic_dyn_composite = build_ic_dynamic_composite(our_factors, fwd5d, 40)
    if not ic_dyn_composite.empty:
        bt_dyn = backtest(
            ic_dyn_composite, ret_1d, top_k=TOP_K, rebalance=REBALANCE, cost_bp=COST_BP
        )
        bt_results["IC-动态(40d)"] = bt_dyn
        print(
            f"  IC-动态(40d)    年化={fmt_pct(bt_dyn['annual_return'])}  Sharpe={fmt(bt_dyn['sharpe'])}  "
            f"回撤={fmt_pct(bt_dyn['max_drawdown'])}  Win={bt_dyn['win_rate']:.0%}  N={bt_dyn['n_days']}d",
            file=sys.stderr,
        )
    else:
        print("  IC-动态(40d): 复合失败", file=sys.stderr)

    # 6. 排名
    print("\n" + "=" * 70, file=sys.stderr)
    print("🏆 总排名 (by Sharpe)", file=sys.stderr)
    print("=" * 70, file=sys.stderr)
    ranked = sorted(bt_results.items(), key=lambda x: x[1]["sharpe"], reverse=True)
    print(
        f"\n{'#':>3} {'策略':<22} {'分组':<10} {'年化':>8} {'Sharpe':>8} {'回撤':>8} {'Win%':>6} {'天数':>6}",
        file=sys.stderr,
    )
    print("-" * 72, file=sys.stderr)
    for i, (sname, bt) in enumerate(ranked):
        group = STRATEGIES[sname]["group"] if sname in STRATEGIES else "5因子(动态)"
        marker = (
            " ★"
            if sname == "IC-动态(40d)"
            else (" ☆" if "5因子" in sname or "VolAmihud" in sname else "")
        )
        print(
            f"{i + 1:3d} {sname:<22} {group:<10} {fmt_pct(bt['annual_return'])} {fmt(bt['sharpe']):>8} "
            f"{fmt_pct(bt['max_drawdown'])} {bt['win_rate']:5.0%} {bt['n_days']:5d}{marker}",
            file=sys.stderr,
        )

    # 7. 写入报告
    report_lines = [
        "# 5因子复合策略 vs 生产策略(P1-P6) 对比报告",
        "",
        f"**周期**: {start} → {end}",
        f"**回测**: Long-Only Top-{TOP_K}, {REBALANCE} rebalance, {COST_BP}bp 成本",
        "",
        "## 因子IC排名 (fwd5d, Top 15)",
        "",
        "| 排名 | 因子 | IC | IR | 正方向率 | 天数 | 来源 |",
        "|------|------|----|----|---------|------|------|",
    ]
    for i, (name, ic) in enumerate(sorted_ic[:15]):
        source = (
            "我们的"
            if name in our_factors
            else ("生产" if name in prod_factors else "其他")
        )
        report_lines.append(
            f"| {i + 1} | {name} | {ic['mean']:+.4f} | {ic['ir']:.2f} | {ic['pos_pct']:.0%} | {ic['n']} | {source} |"
        )

    report_lines += [
        "",
        "## 策略回测排名 (by Sharpe)",
        "",
        "| 排名 | 策略 | 分组 | 年化收益 | Sharpe | 最大回撤 | 胜率 | 交易天数 |",
    ]
    report_lines.append(
        "|------|------|------|---------|--------|---------|------|--------|"
    )
    for i, (sname, bt) in enumerate(ranked):
        group = STRATEGIES[sname]["group"] if sname in STRATEGIES else "5因子(动态)"
        marker = " ← 最优" if i == 0 else ""
        report_lines.append(
            f"| {i + 1} | {sname} | {group} | {bt['annual_return']:.2%} | {bt['sharpe']:.2f} | {bt['max_drawdown']:.2%} | {bt['win_rate']:.0%} | {bt['n_days']}{marker} |"
        )

    report_lines += ["", "## 因子IC详情", "", "| 因子 | IC | IR | 正% | 天数 | 来源 |"]
    report_lines.append("|------|----|----|----|------|------|")
    for name, ic in sorted_ic[:30]:
        source = (
            "我们的"
            if name in our_factors
            else ("生产" if name in prod_factors else "其他")
        )
        report_lines.append(
            f"| {name} | {ic['mean']:+.4f} | {ic['ir']:.2f} | {ic['pos_pct']:.0%} | {ic['n']} | {source} |"
        )

    report_lines += [
        "",
        "## 风险说明",
        "",
        "- 回测未考虑 T+1 限制（假设调仓日收盘价成交）",
        "- 成本按 8bp 单边估算（实际视交易量可能更高）",
        "- Top-K 等权持仓，与实际自有资金管理可能有差异",
        "- 结果基于历史数据，不保证未来表现",
        "",
        f"**总耗时**: {time.time() - t0:.1f}s",
    ]

    (OUT / "report.md").write_text("\n".join(report_lines) + "\n")

    # JSON
    json_data = {
        "status": "ok",
        "period": {"start": start, "end": end},
        "top_k": TOP_K,
        "rebalance": REBALANCE,
        "cost_bp": COST_BP,
        "factor_ic_ranking": sorted_ic,
        "strategy_ranking": ranked,
    }
    (OUT / "results.json").write_text(json.dumps(json_data, indent=2, default=str))
    (OUT / "index.html").write_text(
        "<html><body><pre>" + "\n".join(report_lines) + "</pre></body></html>"
    )

    print(f"\n报告: {OUT / 'report.md'}", file=sys.stderr)
    print(f"耗时: {time.time() - t0:.1f}s", file=sys.stderr)

    # stdout JSON
    top5 = ranked[:5]
    out = {
        "status": "ok",
        "best_strategy": top5[0][0],
        "best_sharpe": top5[0][1]["sharpe"],
        "top5": [(n, r["sharpe"], r["annual_return"]) for n, r in top5],
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""fuse_05 Kalman 双轨融合 — 波动率类因子用 Kalman 平滑, 趋势类因子用原始值.

对比: 等权 (原始8因子) vs Kalman 双轨 (amt_1m_3m/corr_c10_only→平滑, bias_20/ma_20→原始).

数据: 2024-01-01 → 2026-06-01
命令: uv run python3 scripts/research/fusion/fuse_05_kalman_dual.py
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.core.config import CACHE_DIR

logger = logging.getLogger(__name__)

# ── 配置 ──

VOLATILITY_FACTORS = ["amt_1m_3m", "corr_c10_only", "mom_1y", "money_flow_20", "rsi_14"]
TREND_FACTORS = ["bias_20", "ma_20", "corr_c10_amt20"]

FACTOR_NAMES = VOLATILITY_FACTORS + TREND_FACTORS

START = "2024-01-01"
END = "2026-06-01"
TRAIN_DAYS = 60
HOLD_DAYS = 21
TOP_N = 50

OBS_VAR = 1.0
TRANS_VAR = 0.01

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)


# ── 辅助 ──


def compute_str_salience(
    close: pd.DataFrame, window: int = 5, delta: float = 1.0
) -> pd.DataFrame:
    """STR = sum(|r_i|^d * sign(r_i)) / sum(|r_i|^d) over last `window` days."""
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


def str_bias_detrend(
    str_raw: pd.DataFrame, close: pd.DataFrame, span: int = 20
) -> pd.DataFrame:
    """STR bias 去趋势: STR - EMA(STR, span)."""
    str_ema = str_raw.ewm(span=span, adjust=False).mean()
    return str_raw - str_ema


def _ls_return(
    factor: pd.DataFrame, ret_panel: pd.DataFrame, top_n: int = TOP_N
) -> pd.Series:
    """逐日多空收益: long top_n - short bottom_n 等权."""
    common = factor.index.intersection(ret_panel.index)
    ls_vals: list[tuple[pd.Timestamp, float]] = []
    for dt in common:
        f_t = factor.loc[dt].dropna()
        if len(f_t) == 0:
            continue
        # 在 rate_panel 可能缺失部分 stocks, 用 intersection 保护
        r_t_full = ret_panel.loc[dt]
        common_sym = f_t.index.intersection(r_t_full.index)
        if len(common_sym) < top_n * 2:
            continue
        f_filt = f_t[common_sym]
        r_filt = r_t_full[common_sym].dropna()
        sym2 = f_filt.index.intersection(r_filt.index)
        if len(sym2) < top_n * 2:
            continue
        f_filt = f_filt[sym2]
        r_filt = r_filt[sym2]
        top = f_filt.nlargest(top_n).index
        bot = f_filt.nsmallest(top_n).index
        ls_vals.append((dt, float(r_filt[top].mean() - r_filt[bot].mean())))
    return pd.Series(dict(ls_vals))


def _combine_ls(
    ls_by_factor: dict[str, pd.Series],
    weight_history: list[tuple[pd.Timestamp, dict[str, float]]],
    factors: list[str],
) -> pd.Series:
    daily_w = {}
    for d, w in weight_history:
        daily_w[d] = w
    common_dates = sorted(
        set.intersection(*[set(ls_by_factor[k].index) for k in factors])
    )
    pnl: list[tuple[pd.Timestamp, float]] = []
    for d in common_dates:
        total = 0.0
        w_map = daily_w.get(d, {k: 1.0 / len(factors) for k in factors})
        for k in factors:
            if k in ls_by_factor and d in ls_by_factor[k].index:
                total += w_map.get(k, 0.0) * ls_by_factor[k].loc[d]
        pnl.append((d, total))
    return pd.Series(dict(pnl))


def _metrics(daily_ret: pd.Series) -> dict:
    s = daily_ret.dropna()
    if len(s) < 10:
        return {
            "ann_ret": 0,
            "vol": 0,
            "sharpe": 0,
            "max_dd": 0,
            "calmar": 0,
            "monthly_win": 0,
            "n_days": len(s),
        }
    n = len(s)
    total = float((1 + s).prod())
    ann_ret = total ** (252 / n) - 1
    vol = float(s.std()) * np.sqrt(252)
    sharpe = ann_ret / vol if vol > 0 else 0
    cum = (1 + s).cumprod()
    dd = cum / cum.cummax() - 1
    max_dd = float(dd.min())
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0
    monthly = (1 + s).resample("ME").apply(lambda x: x.prod() - 1)
    monthly_win = float((monthly > 0).mean()) if len(monthly) > 0 else 0
    return {
        "ann_ret": ann_ret,
        "vol": vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "calmar": calmar,
        "monthly_win": monthly_win,
        "n_days": n,
    }


# ── 主流程 ──


def main() -> None:
    t0 = time.time()
    print("=" * 70)
    print("fuse_05 — Kalman 双轨融合 (波动率→平滑, 趋势→原始)")
    print("=" * 70)

    cache = FactorCache()

    # 1. 加载 8 因子
    print("\n[1] 加载因子...")
    factors, returns = cache.with_returns(FACTOR_NAMES, START, END, ffill_days=5)
    avail = [k for k in FACTOR_NAMES if k in factors]
    print(f"  可用因子 ({len(avail)}): {avail}")

    # 2. 计算 STR
    print("\n[2] 计算 STR (bias 去趋势)...")
    str_name = "str_salience"
    try:
        ohlcv = cache.load_market_panel(START, END)
        if "close" in ohlcv:
            close_p = ohlcv["close"]
            common_sym = returns.columns.intersection(close_p.columns)
            close_p = close_p[common_sym]
            str_raw = compute_str_salience(close_p)
            str_detrend = str_bias_detrend(str_raw, close_p, span=20)
            if str_detrend.notna().sum().sum() > 1000:
                factors[str_name] = str_detrend
                avail.append(str_name)
                print(f"  + {str_name}")
    except Exception as e:
        print(f"  STR 失败: {e}")

    print(f"  最终 {len(avail)} 个因子: {avail}")

    # 3. 对齐日期
    date_sets = [set(factors[k].index) for k in avail] + [set(returns.index)]
    common_dates = sorted(set.intersection(*date_sets))
    if len(common_dates) < TRAIN_DAYS + HOLD_DAYS:
        print(f"  数据不足: {len(common_dates)} 天")
        return
    returns = returns.loc[common_dates]
    for k in avail:
        factors[k] = factors[k].loc[common_dates]
    n = len(common_dates)
    print(f"  共 {n} 个交易日")

    # 4. Kalman 双轨: 波动率类因子平滑, 趋势类保持原始
    print("\n[3] Kalman 双轨处理...")

    # 分类: 哪些在波动率组 (Kalman), 哪些在趋势组 (原始)
    vol_avail = [k for k in avail if k in VOLATILITY_FACTORS]
    trend_avail = [k for k in avail if k in TREND_FACTORS]
    str_is_vol = str_name in avail  # STR 用 bias 去趋势版 归入趋势类
    if str_is_vol:
        trend_avail.append(str_name)

    print(f"  波动率类 (Kalman): {vol_avail}")
    print(f"  趋势类 (原始):     {trend_avail}")

    # 构建长格式面板用于 kalman_filter_factors
    vol_long_parts = []
    for k in vol_avail:
        df = factors[k].stack().reset_index()
        df.columns = ["date", "stock_id", k]
        vol_long_parts.append(df)
    if vol_long_parts:
        long_df = vol_long_parts[0]
        for part in vol_long_parts[1:]:
            long_df = long_df.merge(part, on=["date", "stock_id"], how="outer")
        long_df = long_df.sort_values(["stock_id", "date"]).reset_index(drop=True)

        # 限制股票数提速 (top 800 by data coverage)
        stock_cov = (
            long_df.groupby("stock_id")[vol_avail]
            .apply(lambda g: g.notna().mean().mean())
            .sort_values(ascending=False)
        )
        keep_stocks = list(stock_cov.head(800).index)
        long_df = long_df[long_df["stock_id"].isin(keep_stocks)].copy()
        print(
            f"  Kalman 处理股票: {len(keep_stocks)} (覆盖率 {stock_cov.iloc[0]:.0%}~{stock_cov.iloc[min(799, len(stock_cov) - 1)]:.0%})"
        )

        # 高效 Kalman: 每只股票 1 次 KF, 同时处理 5 个因子 (更快)
        from pykalman import KalmanFilter as _KF

        result_cols = {k: [] for k in vol_avail}
        result_ids = []
        result_dates = []

        stock_groups = long_df.groupby("stock_id")
        n_stk = len(stock_groups)
        for idx, (sid, grp) in enumerate(stock_groups):
            if (idx + 1) % 200 == 0:
                print(f"  Kalman 进度: {idx + 1}/{n_stk}")
            grp = grp.sort_values("date")
            dates = grp["date"].values
            for k in vol_avail:
                s = grp[k].values.astype(float)
                s = pd.Series(s).ffill().fillna(0.0).values
                # 找第一个非 NaN 作为初始值
                first_valid = s[~np.isnan(s)][0] if (~np.isnan(s)).any() else 0.0
                kf = _KF(
                    initial_state_mean=float(first_valid),
                    initial_state_covariance=OBS_VAR,
                    transition_matrices=[1.0],
                    observation_covariance=OBS_VAR,
                    transition_covariance=TRANS_VAR,
                )
                s_clean = np.nan_to_num(s, nan=0.0)
                smoothed, _ = kf.smooth(s_clean)
                result_cols[k].extend(smoothed.flatten().tolist())
            result_ids.extend([sid] * len(dates))
            result_dates.extend(dates)

        # 重建 long_df 并写回 panel
        smoothed_long = pd.DataFrame({"date": result_dates, "stock_id": result_ids})
        for k in vol_avail:
            smoothed_long[k] = result_cols[k]

        for k in vol_avail:
            fs = smoothed_long.pivot(index="date", columns="stock_id", values=k)
            # 合并回原 panel (只覆盖处理过的股票)
            for col in fs.columns:
                if col in factors[k].columns:
                    factors[k].loc[fs.index, col] = fs[col].values

        print(f"  Kalman 平滑完成: {len(vol_avail)} 因子 × {n_stk} 股票")
    else:
        print("  无波动率类因子, 跳过 Kalman")

    # 5. 逐因子 Long-Short 收益
    print("\n[4] 逐因子多空收益...")
    factor_ls: dict[str, pd.Series] = {}
    for k in avail:
        factor_ls[k] = _ls_return(factors[k], returns)
    ls_df = pd.DataFrame({k: factor_ls[k] for k in avail})
    print(f"  ls_df shape = {ls_df.shape}")

    # 6. 构建两组: Baseline (原始等权) vs Kalman 双轨
    print("\n[5] 构建双轨策略...")
    # Baseline: 原始 8 因子等权 (不含 STR)
    orig_avail = [k for k in FACTOR_NAMES if k in avail]
    # Kalman 双轨: 波动率类用平滑版本 + 趋势类原始
    dual_avail = []
    for k in avail:
        if k in VOLATILITY_FACTORS:
            dual_avail.append(k)  # 已替换为 Kalman 版本
        elif k in TREND_FACTORS:
            dual_avail.append(k)
        elif k == str_name:
            dual_avail.append(k)

    # 使用滚动 60d 信号方向判断, 21d 持有
    reb_idx = list(range(TRAIN_DAYS, n, HOLD_DAYS))
    print(f"  共 {len(reb_idx)} 次调仓")

    def _build_strategy(
        ls_df: pd.DataFrame,
        factors_list: list[str],
        name: str,
    ) -> tuple[pd.Series, list]:
        ew_w_hist: list[tuple[pd.Timestamp, dict[str, float]]] = []
        for i in reb_idx:
            d = common_dates[i]
            train = ls_df.iloc[i - TRAIN_DAYS : i]
            mean_ret = np.array(
                [train[k].mean(skipna=True) for k in factors_list], dtype=float
            )
            mean_ret = np.nan_to_num(mean_ret, nan=0.0)
            sign_adj = np.where(mean_ret < 0, -1.0, 1.0)
            if abs(mean_ret).max() < 1e-10:
                sign_adj[:] = 1.0
            n_f = len(factors_list)
            w = (np.sign(sign_adj).astype(float) / n_f).tolist()
            w_abs = sum(abs(a) for a in w)
            if w_abs > 0:
                w = [a / w_abs for a in w]
            ew_w_hist.append((d, {k: float(w[j]) for j, k in enumerate(factors_list)}))
        pnl = _combine_ls({k: ls_df[k] for k in factors_list}, ew_w_hist, factors_list)
        return pnl, ew_w_hist

    baseline_pnl, _ = _build_strategy(ls_df, orig_avail, "baseline")
    dual_pnl, _ = _build_strategy(ls_df, dual_avail, "kalman_dual")

    m_baseline = _metrics(baseline_pnl)
    m_dual = _metrics(dual_pnl)

    # 7. 对比
    print("\n" + "=" * 70)
    print("  Baseline (原始8因子等权)    vs  Kalman 双轨")
    print(
        f"  年化收益:   {m_baseline['ann_ret'] * 100:+6.2f}%           {m_dual['ann_ret'] * 100:+6.2f}%"
    )
    print(
        f"  年化波动:   {m_baseline['vol'] * 100:>8.2f}%           {m_dual['vol'] * 100:>8.2f}%"
    )
    print(
        f"  Sharpe:     {m_baseline['sharpe']:>8.3f}           {m_dual['sharpe']:>8.3f}"
    )
    print(
        f"  最大回撤:   {m_baseline['max_dd'] * 100:>8.2f}%           {m_dual['max_dd'] * 100:>8.2f}%"
    )
    print(
        f"  Calmar:     {m_baseline['calmar']:>8.2f}           {m_dual['calmar']:>8.2f}"
    )
    print(
        f"  月胜率:     {m_baseline['monthly_win'] * 100:>8.1f}%           {m_dual['monthly_win'] * 100:>8.1f}%"
    )
    print("=" * 70)

    print(f"\n  Δ收益:   {(m_dual['ann_ret'] - m_baseline['ann_ret']) * 100:+.2f}%")
    print(f"  Δ波动率: {(m_dual['vol'] - m_baseline['vol']) * 100:+.2f}%")
    print(f"  Δ夏普比: {m_dual['sharpe'] - m_baseline['sharpe']:+.4f}")
    print(f"  ΔMDD:    {(m_dual['max_dd'] - m_baseline['max_dd']) * 100:+.2f}%")
    print(f"  ΔCalmar: {m_dual['calmar'] - m_baseline['calmar']:+.2f}")

    # 8. 保存结果
    print("\n[6] 保存结果...")
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"fuse_05_kalman_dual_{ts}"
    out_dir = CACHE_DIR / "temp" / "research" / "fusion" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    content = {
        "strategy": dict(m_dual),
        "baseline": dict(m_baseline),
        "params": {
            "factors": orig_avail,
            "dual_factors": dual_avail,
            "vol_factors_kalman": vol_avail,
            "trend_factors_raw": [k for k in trend_avail if k in avail]
            + ([str_name] if str_is_vol else []),
            "start": START,
            "end": END,
            "train_days": TRAIN_DAYS,
            "hold_days": HOLD_DAYS,
            "top_n": TOP_N,
            "obs_var": OBS_VAR,
            "trans_var": TRANS_VAR,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }

    (out_dir / "result.json").write_text(
        json.dumps(content, ensure_ascii=False, indent=2, default=str),
    )

    lines = [
        "# fuse_05 — Kalman 双轨融合\n",
        f"数据范围: {START} → {END}\n",
        f"训练窗口: {TRAIN_DAYS}d  |  持有: {HOLD_DAYS}d  |  top-{TOP_N} 等权\n",
        f"Kalman: obs_var={OBS_VAR}, trans_var={TRANS_VAR}\n",
        "\n## 因子分组\n\n",
        "| 类型 | 因子 | 处理方式 |\n",
        "|------|------|----------|\n",
    ]
    for k in vol_avail:
        lines.append(f"| 波动率类 | {k} | Kalman 平滑 |\n")
    for k in trend_avail:
        if k in avail:
            lines.append(f"| 趋势类 | {k} | 原始值 |\n")
    lines.append("\n## 绩效对比\n\n")
    lines.append(
        "| 指标 | Baseline (原始等权) | Kalman 双轨 | Δ |\n"
        "|------|------------------:|-----------:|---:|\n"
    )
    lines.append(
        f"| 年化收益 | {m_baseline['ann_ret'] * 100:+6.2f}% | {m_dual['ann_ret'] * 100:+6.2f}% "
        f"| {(m_dual['ann_ret'] - m_baseline['ann_ret']) * 100:+.2f}% |\n"
    )
    lines.append(
        f"| 年化波动 | {m_baseline['vol'] * 100:.2f}% | {m_dual['vol'] * 100:.2f}% "
        f"| {(m_dual['vol'] - m_baseline['vol']) * 100:+.2f}% |\n"
    )
    lines.append(
        f"| Sharpe | {m_baseline['sharpe']:.3f} | {m_dual['sharpe']:.3f} "
        f"| {m_dual['sharpe'] - m_baseline['sharpe']:+.4f} |\n"
    )
    lines.append(
        f"| 最大回撤 | {m_baseline['max_dd'] * 100:.2f}% | {m_dual['max_dd'] * 100:.2f}% "
        f"| {(m_dual['max_dd'] - m_baseline['max_dd']) * 100:+.2f}% |\n"
    )
    lines.append(
        f"| Calmar | {m_baseline['calmar']:.2f} | {m_dual['calmar']:.2f} "
        f"| {m_dual['calmar'] - m_baseline['calmar']:+.2f} |\n"
    )
    lines.append(
        f"| 月胜率 | {m_baseline['monthly_win'] * 100:.1f}% | {m_dual['monthly_win'] * 100:.1f}% "
        f"| {(m_dual['monthly_win'] - m_baseline['monthly_win']) * 100:+.1f}% |\n"
    )
    lines.append(f"\n耗时: {time.time() - t0:.1f}s\n")

    (out_dir / "report.md").write_text("".join(lines))

    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=CACHE_DIR.parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        sha = "unknown"

    manifest = {
        "command": "fuse_05_kalman_dual",
        "params": content["params"],
        "git_sha": sha,
        "exit_code": 0,
        "timestamp": ts,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
    )

    print(f"\n结果已保存: {out_dir}")
    print(f"耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

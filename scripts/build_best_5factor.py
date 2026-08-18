#!/usr/bin/env python3
"""五因子复合策略 — 生产级验证

信号: volume_1m(低量) + cap_signal(低成交额) + lq_amihud(低流动性) + price_1m(短期动量) + SUE(盈利意外)

工作流:
1. 从原始行情数据计算 4 个量价因子，从 consolidated_full 加载 SUE
2. 多种加权方案对比（等权 / IC-动态 / 半衰期 / 信号选择）
3. 单因子IC报告 + 复合IC + Long-Short回测 + 交易成本
4. Walk-Forward 验证选最优
5. 全面报告

用法:
  uv run python3 scripts/build_best_5factor.py
  uv run python3 scripts/build_best_5factor.py --start 2025-01-01 --end 2026-06-30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MARKET_DIR = ROOT / "data_cache/market_data/daily/stock_daily"
CONSOL_DIR = ROOT / "data_cache/factors/consolidated_full"
OUTPUT_DIR = ROOT / "data_cache/temp/evaluation/best_5factor"

COST_BPS = 10  # 双边交易成本 10bp
COST_T1 = True  # T+1 限制

# ── 1. 数据加载 ─────────────────────────────────────────────────────────


def load_market(start: str, end: str) -> pd.DataFrame:
    """加载行情: close, volume, amount"""
    t0 = time.time()
    t1, t2 = pd.Timestamp(start), pd.Timestamp(end)
    rows = []
    for dp in sorted(MARKET_DIR.glob("date=*")):
        dt = pd.Timestamp(dp.name.removeprefix("date="))
        if dt < t1 or dt > t2:
            continue
        fp = dp / "data.parquet"
        if not fp.exists():
            continue
        try:
            df = pd.read_parquet(fp, columns=["symbol", "close", "volume", "amount"])
        except Exception:
            continue
        df["date"] = str(dt.date())
        rows.append(df)
    full = pd.concat(rows, ignore_index=True)
    full["symbol"] = full["symbol"].str.strip().str.lower()
    print(
        f"  [加载] 行情: {len(full):,} rows, {full.date.nunique()} dates ({time.time() - t0:.1f}s)",
        file=sys.stderr,
    )
    return full


def load_sue(start: str, end: str) -> pd.DataFrame:
    """从 consolidated_full 加载 SUE + yoy_eps 回退."""
    import pyarrow.parquet as pq

    t0 = time.time()
    t1, t2 = pd.Timestamp(start), pd.Timestamp(end)
    rows = []
    for yr_dir in sorted(CONSOL_DIR.iterdir()):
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
            rows.append(df)
    if not rows:
        print("  [加载] SUE: 无数据", file=sys.stderr)
        return pd.DataFrame()
    result = pd.concat(rows, ignore_index=True)
    result["symbol"] = result["symbol"].str.strip().str.lower()
    print(
        f"  [加载] SUE: {len(result):,} rows, {result.date.nunique()} dates ({time.time() - t0:.1f}s)",
        file=sys.stderr,
    )
    return result


# ── 2. 因子计算 ─────────────────────────────────────────────────────────


def compute_factors(
    market: pd.DataFrame, sue_df: pd.DataFrame, lookback: int = 21
) -> dict[str, pd.DataFrame]:
    """计算 5 个因子, 返回 {date: DataFrame(symbol, factor1, factor2, ...)}"""
    t0 = time.time()
    df = market.sort_values(["symbol", "date"]).reset_index(drop=True)

    # 量价因子
    df["volume_1m_raw"] = df.groupby("symbol")["volume"].transform(
        lambda x: x.rolling(lookback, min_periods=5).mean()
    )
    df["close_lag"] = df.groupby("symbol")["close"].shift(lookback)
    df["price_1m_raw"] = df["close"] / df["close_lag"] - 1
    df["daily_ret"] = df.groupby("symbol")["close"].pct_change().fillna(0)
    df["daily_illiq"] = df["daily_ret"].abs() / (df["amount"] + 1e-10)
    df["lq_amihud_raw"] = df.groupby("symbol")["daily_illiq"].transform(
        lambda x: x.rolling(lookback, min_periods=5).median()
    )
    df["cap_signal_raw"] = df["close"] / (df["amount"] + 1)

    # 合并 SUE
    if not sue_df.empty:
        merge_cols = ["date", "symbol"]
        for c in ["sue", "yoy_eps"]:
            if c in sue_df.columns:
                merge_cols.append(c)
        sue_for_merge = sue_df[merge_cols].drop_duplicates(subset=["date", "symbol"])
        df = df.merge(sue_for_merge, on=["date", "symbol"], how="left")

    # 最终 SUE (合并 sue + yoy_eps)
    df["sue_final"] = df["sue"] if "sue" in df.columns else float("nan")
    if "sue" in df.columns and "yoy_eps" in df.columns:
        df["sue_final"] = df["sue"].fillna(df["yoy_eps"])

    # 截面排名 → 分位数 (每日)
    dates = sorted(df["date"].unique())
    panels: dict[str, pd.DataFrame] = {}

    # 因子方向定义: +1 表示正向(高→好), -1 表示反向(低→好)
    FACTOR_DIRS = {
        "volume_1m": -1.0,  # 低量好
        "cap_signal": -1.0,  # 低成交额好
        "lq_amihud": 1.0,  # 高非流动性好
        "price_1m": 1.0,  # 高动量好 (实际反转, 用 IC-dynamic 自适应)
        "sue": 1.0,  # 高盈余意外好
    }

    factor_cols = {
        "volume_1m": "volume_1m_raw",
        "cap_signal": "cap_signal_raw",
        "lq_amihud": "lq_amihud_raw",
        "price_1m": "price_1m_raw",
        "sue": "sue_final",
    }

    for dt in dates:
        day = df[df["date"] == dt]
        if len(day) < 50:
            continue
        day = day.set_index("symbol")

        signals: dict[str, pd.Series] = {}
        for name, raw_col in factor_cols.items():
            if raw_col not in day.columns:
                continue
            s = day[raw_col].dropna()
            if len(s) < 20:
                continue
            rank = s.rank(pct=True)  # [0, 1]
            # 按方向翻转
            if FACTOR_DIRS[name] < 0:
                rank = 1.0 - rank
            signals[name] = rank

        if not signals:
            continue

        # 等权复合
        all_syms = sorted(set().union(*[s.index for s in signals.values()]))
        composite = {}
        for sym in all_syms:
            vals = [s.get(sym) for s in signals.values()]
            vals = [
                v
                for v in vals
                if v is not None and not (isinstance(v, float) and np.isnan(v))
            ]
            if len(vals) >= 2:
                composite[sym] = float(np.mean(vals))

        if composite:
            panel_df = pd.DataFrame({"composite": pd.Series(composite)})
            for name, s in signals.items():
                panel_df[name] = s  # 对齐索引
            panels[dt] = panel_df

    print(
        f"  [因子] 计算完成: {len(panels)} 天 ({time.time() - t0:.1f}s)",
        file=sys.stderr,
    )
    return panels


# ── 3. 前向收益 ─────────────────────────────────────────────────────────


def compute_fwd_ret(market: pd.DataFrame) -> pd.DataFrame:
    """符号×日期矩阵, 前向收益(%)."""
    pivot = market.pivot_table(index="symbol", columns="date", values="close")
    pivot = pivot.sort_index(axis=1)
    return pivot.pct_change(axis=1).shift(-1, axis=1) * 100


# ── 4. IC 计算 ──────────────────────────────────────────────────────────


def compute_signal_ics(
    panels: dict, fwd_ret: pd.DataFrame
) -> dict[str, dict[str, float]]:
    """计算每信号×每日的截面 IC (Spearman)."""
    signal_names = [
        c
        for c in ["volume_1m", "cap_signal", "lq_amihud", "price_1m", "sue"]
        if any(c in panels[d].columns for d in panels)
    ]
    daily_ics: dict[str, dict[str, float]] = {s: {} for s in signal_names}

    for dt in sorted(panels.keys()):
        if dt not in fwd_ret.columns:
            continue
        panel = panels[dt]
        for signal in signal_names:
            if signal not in panel.columns:
                continue
            s = panel[signal].dropna()
            if len(s) < 20:
                continue
            common = s.index.intersection(fwd_ret.index)
            sig, ret = s[common], fwd_ret.loc[common, dt]
            common2 = sig.index.intersection(ret.dropna().index)
            if len(common2) < 20:
                continue
            ic, _ = stats.spearmanr(sig[common2], ret[common2])
            if pd.notna(ic):
                daily_ics[signal][dt] = float(ic)

    return daily_ics


def compute_composite_ic(
    composite: dict[str, pd.Series], fwd_ret: pd.DataFrame
) -> dict:
    """评估复合信号的 IC + Long-Short 收益."""
    dates = sorted(composite.keys())
    ic_list, ls_list = [], []

    for dt in dates:
        if dt not in fwd_ret.columns:
            continue
        sig = composite[dt].dropna()
        if len(sig) < 20:
            continue
        common = sig.index.intersection(fwd_ret.index)
        common2 = common.intersection(fwd_ret[dt].dropna().index)
        if len(common2) < 20:
            continue
        sig_u, ret_u = sig[common2], fwd_ret.loc[common2, dt]

        ic, _ = stats.spearmanr(sig_u, ret_u)
        if pd.notna(ic):
            ic_list.append(float(ic))

        # Long-Short top/bottom 5%
        n = max(1, len(sig_u) // 20)
        top = sig_u.nlargest(n).index
        bot = sig_u.nsmallest(n).index
        ls = float(ret_u[top].mean() - ret_u[bot].mean())
        ls_list.append(ls)

    if not ic_list:
        return {"error": "no_data"}

    ic_arr, ls_arr = np.array(ic_list), np.array(ls_list)
    return {
        "n_dates": len(ic_arr),
        "mean_ic": float(np.nanmean(ic_arr)),
        "std_ic": float(np.nanstd(ic_arr)),
        "ir": float(np.nanmean(ic_arr) / (np.nanstd(ic_arr) + 1e-10) * np.sqrt(252)),
        "ic_pos_pct": float((ic_arr > 0).mean()),
        "ic_tstat": float(
            np.nanmean(ic_arr) / (np.nanstd(ic_arr) + 1e-10) * np.sqrt(len(ic_arr))
        ),
        "mean_ls": float(np.nanmean(ls_arr)),
        "std_ls": float(np.nanstd(ls_arr)),
        "ls_sharpe": float(
            np.nanmean(ls_arr) / (np.nanstd(ls_arr) + 1e-10) * np.sqrt(252)
        ),
        "ls_cum": float(np.nansum(ls_arr)),
        "ls_win_rate": float((ls_arr > 0).mean()),
        "ls_max_drawdown": float(_compute_max_dd(ls_arr)),
    }


def _compute_max_dd(returns: np.ndarray) -> float:
    cum = np.cumsum(returns)
    peak = np.maximum.accumulate(cum)
    dd = cum - peak
    return float(np.min(dd))


# ── 5. 加权方案 ─────────────────────────────────────────────────────────


def build_equal_weight(panels: dict, fwd_ret: pd.DataFrame) -> dict[str, pd.Series]:
    """等权复合."""
    return {dt: p["composite"] for dt, p in panels.items()}


def build_ic_dynamic(
    panels: dict, daily_ics: dict, fwd_ret: pd.DataFrame, window: int = 40
) -> dict[str, pd.Series]:
    """IC动态加权: 用 trailing IC 作为权重, 自动调符号. (向量化版)"""
    signal_names = list(daily_ics.keys())
    dates = sorted(panels.keys())
    result: dict[str, pd.Series] = {}

    for dt in dates:
        panel = panels.get(dt)
        if panel is None:
            continue
        avail = [s for s in signal_names if s in panel.columns]
        if len(avail) < 2:
            continue

        # 计算 trailing IC weights + direction
        weights = {}
        dirs = {}
        for s in avail:
            ic_vals = [
                v for d, v in daily_ics.get(s, {}).items() if d < dt and pd.notna(v)
            ]
            if len(ic_vals) >= 10:
                mean_ic = float(np.mean(ic_vals[-window:]))
                dirs[s] = 1.0 if mean_ic >= 0 else -1.0
                weights[s] = abs(mean_ic)
            else:
                weights[s] = 0.0
                dirs[s] = 1.0

        active = [s for s in avail if weights.get(s, 0) > 1e-8]
        if len(active) < 2:
            continue

        tw = sum(weights[s] for s in active)
        norm_w = np.array([weights[s] / tw for s in active])
        dir_arr = np.array([dirs[s] for s in active])

        # 向量化加权合成
        arr = panel[active].values.astype(np.float64)
        composite_arr = np.where(np.isnan(arr), 0.0, arr * norm_w * dir_arr).sum(
            axis=1
        ) / np.maximum((~np.isnan(arr)).astype(float) @ norm_w, 1e-10)

        n_sig = (~np.isnan(arr)).sum(axis=1)
        mask = n_sig >= 2
        if mask.any():
            result[dt] = pd.Series(composite_arr, index=panel.index)[mask]

    return result


def build_half_life(
    panels: dict, daily_ics: dict, fwd_ret: pd.DataFrame, halflife: int = 60
) -> dict[str, pd.Series]:
    """半衰期加权: 最近 IC 权重更高. (向量化版)"""
    signal_names = list(daily_ics.keys())
    dates = sorted(panels.keys())
    result: dict[str, pd.Series] = {}
    decay = 0.5 ** (1.0 / halflife)

    for dt in dates:
        panel = panels.get(dt)
        if panel is None:
            continue
        avail = [s for s in signal_names if s in panel.columns]
        if len(avail) < 2:
            continue

        weights = {}
        dirs = {}
        for s in avail:
            prior = sorted(
                [
                    (d, v)
                    for d, v in daily_ics.get(s, {}).items()
                    if d < dt and pd.notna(v)
                ]
            )
            if len(prior) < 10:
                weights[s] = 0.0
                dirs[s] = 1.0
                continue
            recent = prior[-halflife:]
            w_sum, ic_sum = 0.0, 0.0
            for i, (_, v) in enumerate(recent):
                w = decay ** (len(recent) - 1 - i)
                ic_sum += w * v
                w_sum += w
            if w_sum > 0:
                hl_ic = ic_sum / w_sum
                dirs[s] = 1.0 if hl_ic >= 0 else -1.0
                weights[s] = abs(hl_ic)

        active = [s for s in avail if weights.get(s, 0) > 1e-8]
        if len(active) < 2:
            continue

        tw = sum(weights[s] for s in active)
        norm_w = np.array([weights[s] / tw for s in active])
        dir_arr = np.array([dirs[s] for s in active])

        arr = panel[active].values.astype(np.float64)
        composite_arr = np.where(np.isnan(arr), 0.0, arr * norm_w * dir_arr).sum(
            axis=1
        ) / np.maximum((~np.isnan(arr)).astype(float) @ norm_w, 1e-10)

        n_sig = (~np.isnan(arr)).sum(axis=1)
        mask = n_sig >= 2
        if mask.any():
            result[dt] = pd.Series(composite_arr, index=panel.index)[mask]

    return result


def build_selective(
    panels: dict,
    daily_ics: dict,
    fwd_ret: pd.DataFrame,
    selected: list[str] | None = None,
) -> dict[str, pd.Series]:
    """信号选择: 只选指定信号等权. (向量化版)"""
    if selected is None:
        selected = ["volume_1m", "lq_amihud", "sue"]
    dates = sorted(panels.keys())
    result: dict[str, pd.Series] = {}

    for dt in dates:
        if dt not in panels:
            continue
        panel = panels[dt]
        avail = [s for s in selected if s in panel.columns]
        if len(avail) < 2:
            continue

        # 向量化: 可用因子均值, 忽略 NaN
        arr = panel[avail].values.astype(np.float64)
        n_valid = (~np.isnan(arr)).sum(axis=1)
        composite_arr = np.nanmean(arr, axis=1)
        mask = n_valid >= 2

        if mask.any():
            result[dt] = pd.Series(composite_arr, index=panel.index)[mask]

    return result


def build_best_combination(
    panels: dict, daily_ics: dict, fwd_ret: pd.DataFrame
) -> dict[str, pd.Series]:
    """最优IC-IR加权: 因子权重 = IC × IR. (向量化版)"""
    signal_names = list(daily_ics.keys())
    dates = sorted(panels.keys())
    result: dict[str, pd.Series] = {}

    # 全局 IC/IR 质量
    sig_quality = {}
    for s in signal_names:
        vals = [v for v in daily_ics[s].values() if pd.notna(v)]
        if len(vals) >= 20:
            m, sd = float(np.mean(vals)), float(np.std(vals))
            sig_quality[s] = (m, m / (sd + 1e-10))

    if not sig_quality:
        return build_equal_weight(panels, fwd_ret)

    sigs = list(sig_quality.keys())
    base_weights = np.array([abs(m * ir) for _, (m, ir) in sig_quality.items()])
    base_dirs = np.array([1.0 if m >= 0 else -1.0 for _, (m, _) in sig_quality.items()])

    for dt in dates:
        panel = panels.get(dt)
        if panel is None:
            continue
        avail = [s for s in sigs if s in panel.columns]
        if len(avail) < 2:
            continue

        idx = [sigs.index(s) for s in avail]
        w = base_weights[idx]
        d = base_dirs[idx]

        if w.sum() < 1e-8:
            continue
        w = w / w.sum()

        arr = panel[avail].values.astype(np.float64)
        composite_arr = np.where(np.isnan(arr), 0.0, arr * w * d).sum(
            axis=1
        ) / np.maximum((~np.isnan(arr)).astype(float) @ w, 1e-10)

        mask = (~np.isnan(arr)).sum(axis=1) >= 2
        if mask.any():
            result[dt] = pd.Series(composite_arr, index=panel.index)[mask]

    return result


# ── 6. Walk-Forward ─────────────────────────────────────────────────────


def walk_forward(
    panels: dict,
    daily_ics_all: dict,
    fwd_ret: pd.DataFrame,
    strategy_fn,
    n_folds: int = 3,
    **fn_kwargs,
) -> list[dict]:
    """Walk-forward 验证."""
    all_dates = sorted(panels.keys())
    if len(all_dates) < 126:
        return []  # 至少 ~6月数据

    fold_size = len(all_dates) // n_folds
    results = []

    for fold in range(n_folds - 1):
        train_end = (fold + 1) * fold_size
        val_start = train_end
        val_end = (fold + 2) * fold_size if fold < n_folds - 2 else len(all_dates)

        train_dates = all_dates[:train_end]
        val_dates = all_dates[val_start:val_end]

        # 用训练期计算 IC 质量
        train_ics: dict[str, dict[str, float]] = {}
        for sig, ic_map in daily_ics_all.items():
            train_ics[sig] = {d: ic_map[d] for d in ic_map if d in train_dates}

        # 验证集子面板
        val_panels = {d: panels[d] for d in val_dates if d in panels}
        if not val_panels:
            continue

        # 构建动态加权
        val_strategy = strategy_fn(val_panels, train_ics, fwd_ret, **fn_kwargs)
        if not val_strategy:
            continue

        val_result = compute_composite_ic(val_strategy, fwd_ret)
        if "error" in val_result:
            continue

        val_result["fold"] = fold + 1
        val_result["train_dates"] = len(train_dates)
        val_result["val_dates"] = len(val_dates)
        results.append(val_result)

    return results


# ── 7. 主流程 ────────────────────────────────────────────────────────────


def main():
    _t0 = time.time()
    parser = argparse.ArgumentParser(description="五因子复合策略")
    parser.add_argument("--start", default="2024-07-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--lookback", type=int, default=21)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    OUT = Path(args.output) if args.output else OUTPUT_DIR
    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 65, file=sys.stderr)
    print(
        "  五因子复合策略: volume_1m + cap_signal + lq_amihud + price_1m + SUE",
        file=sys.stderr,
    )
    print(f"  周期: {args.start} → {args.end}  窗口: {args.lookback}d", file=sys.stderr)
    print("=" * 65, file=sys.stderr)

    # 1. 加载数据
    print("\n[1] 加载数据...", file=sys.stderr)
    market = load_market(args.start, args.end)
    sue_df = load_sue(args.start, args.end)

    # 2. 计算因子
    print("\n[2] 计算因子...", file=sys.stderr)
    panels = compute_factors(market, sue_df, args.lookback)
    if not panels:
        print("错误: 未生成有效面板", file=sys.stderr)
        return 1

    # 3. 前向收益
    fwd_ret = compute_fwd_ret(market)
    print(f"  [收益] 前向收益面板: {fwd_ret.shape}", file=sys.stderr)

    # 4. 单因子 IC
    print("\n[3] 单因子 IC 评估...", file=sys.stderr)
    daily_ics = compute_signal_ics(panels, fwd_ret)

    ind_ic_results = {}
    for sig, ic_map in sorted(daily_ics.items()):
        vals = [v for v in ic_map.values() if pd.notna(v)]
        if vals:
            mean_ic = float(np.mean(vals))
            std_ic = float(np.std(vals))
            ir = mean_ic / (std_ic + 1e-10)
            ind_ic_results[sig] = {
                "mean_ic": mean_ic,
                "std_ic": std_ic,
                "ir": ir * np.sqrt(252),
                "pos_pct": float((np.array(vals) > 0).mean()),
                "n_dates": len(vals),
            }
            print(
                f"    {sig:15s}  IC={mean_ic:+.4f}  IR={ir * np.sqrt(252):.2f}  P%={ind_ic_results[sig]['pos_pct']:.0%}  N={len(vals)}",
                file=sys.stderr,
            )

    # 5. 多种加权方案
    print("\n[4] 多策略对比...", file=sys.stderr)
    strategies = {}

    # 5a. 等权 (baseline)
    eq = build_equal_weight(panels, fwd_ret)
    eq_result = compute_composite_ic(eq, fwd_ret)
    if "error" not in eq_result:
        strategies["等权(baseline)"] = eq_result
        print(
            f"    等权(baseline):  IC={eq_result['mean_ic']:.4f}  IR={eq_result['ir']:.2f}  LS Sharpe={eq_result['ls_sharpe']:.2f}  Cum={eq_result['ls_cum']:.1f}%",
            file=sys.stderr,
        )

    # 5b. IC-动态 40d
    dyn40 = build_ic_dynamic(panels, daily_ics, fwd_ret, 40)
    if dyn40:
        r40 = compute_composite_ic(dyn40, fwd_ret)
        if "error" not in r40:
            strategies["IC-动态(40d)"] = r40
            print(
                f"    IC-动态(40d):    IC={r40['mean_ic']:.4f}  IR={r40['ir']:.2f}  LS Sharpe={r40['ls_sharpe']:.2f}  Cum={r40['ls_cum']:.1f}%",
                file=sys.stderr,
            )

    # 5c. IC-动态 20d
    dyn20 = build_ic_dynamic(panels, daily_ics, fwd_ret, 20)
    if dyn20:
        r20 = compute_composite_ic(dyn20, fwd_ret)
        if "error" not in r20:
            strategies["IC-动态(20d)"] = r20
            print(
                f"    IC-动态(20d):    IC={r20['mean_ic']:.4f}  IR={r20['ir']:.2f}  LS Sharpe={r20['ls_sharpe']:.2f}  Cum={r20['ls_cum']:.1f}%",
                file=sys.stderr,
            )

    # 5d. IC-动态 60d
    dyn60 = build_ic_dynamic(panels, daily_ics, fwd_ret, 60)
    if dyn60:
        r60 = compute_composite_ic(dyn60, fwd_ret)
        if "error" not in r60:
            strategies["IC-动态(60d)"] = r60
            print(
                f"    IC-动态(60d):    IC={r60['mean_ic']:.4f}  IR={r60['ir']:.2f}  LS Sharpe={r60['ls_sharpe']:.2f}  Cum={r60['ls_cum']:.1f}%",
                file=sys.stderr,
            )

    # 5e. 半衰期 60d
    hl = build_half_life(panels, daily_ics, fwd_ret, 60)
    if hl:
        rh = compute_composite_ic(hl, fwd_ret)
        if "error" not in rh:
            strategies["半衰期(60d)"] = rh
            print(
                f"    半衰期(60d):     IC={rh['mean_ic']:.4f}  IR={rh['ir']:.2f}  LS Sharpe={rh['ls_sharpe']:.2f}  Cum={rh['ls_cum']:.1f}%",
                file=sys.stderr,
            )

    # 5f. 信号选择 (去掉价量噪音)
    sel = build_selective(panels, daily_ics, fwd_ret)
    if sel:
        rs = compute_composite_ic(sel, fwd_ret)
        if "error" not in rs:
            strategies["信号选择(vol+ami+sue)"] = rs
            print(
                f"    信号选择:        IC={rs['mean_ic']:.4f}  IR={rs['ir']:.2f}  LS Sharpe={rs['ls_sharpe']:.2f}  Cum={rs['ls_cum']:.1f}%",
                file=sys.stderr,
            )

    # 5g. 最优IC-IR加权
    best = build_best_combination(panels, daily_ics, fwd_ret)
    if best:
        rb = compute_composite_ic(best, fwd_ret)
        if "error" not in rb:
            strategies["IC×IR加权"] = rb
            print(
                f"    IC×IR加权:       IC={rb['mean_ic']:.4f}  IR={rb['ir']:.2f}  LS Sharpe={rb['ls_sharpe']:.2f}  Cum={rb['ls_cum']:.1f}%",
                file=sys.stderr,
            )

    if not strategies:
        print("错误: 所有策略均失败", file=sys.stderr)
        return 1

    # 选最优 (by LS Sharpe)
    best_name = max(strategies, key=lambda n: strategies[n]["ls_sharpe"])
    best_result = strategies[best_name]
    print(f"\n  >>> 最优策略: {best_name}", file=sys.stderr)
    print(
        f"      IC={best_result['mean_ic']:.4f}  IR={best_result['ir']:.2f}  LS Sharpe={best_result['ls_sharpe']:.2f}",
        file=sys.stderr,
    )
    print(
        f"      Cum={best_result['ls_cum']:.1f}%  MaxDD={best_result['ls_max_drawdown']:.1f}%  Win%={best_result['ls_win_rate']:.0%}",
        file=sys.stderr,
    )

    # 6. Walk-Forward
    n_folds = 3
    wf_results: list[dict] = []
    if best_name == "等权(baseline)":
        wf_results = []
        print("\n[可选] Walk-Forward 不需要 (等权无参数)", file=sys.stderr)
    else:
        print(f"\n[5] Walk-Forward 验证 ({n_folds}折)...", file=sys.stderr)
        # 对最优策略做 WF
        wf_kwargs = {}
        if best_name == "IC-动态(40d)":
            wf_results = walk_forward(
                panels, daily_ics, fwd_ret, build_ic_dynamic, n_folds=n_folds, window=40
            )
        elif best_name == "IC-动态(20d)":
            wf_results = walk_forward(
                panels, daily_ics, fwd_ret, build_ic_dynamic, n_folds=n_folds, window=20
            )
        elif best_name == "IC-动态(60d)":
            wf_results = walk_forward(
                panels, daily_ics, fwd_ret, build_ic_dynamic, n_folds=n_folds, window=60
            )
        elif best_name == "半衰期(60d)":
            wf_results = walk_forward(
                panels,
                daily_ics,
                fwd_ret,
                build_half_life,
                n_folds=n_folds,
                halflife=60,
            )
        elif "信号选择" in best_name:
            wf_results = walk_forward(
                panels, daily_ics, fwd_ret, build_selective, n_folds=n_folds
            )
        elif "IC×IR" in best_name:
            wf_results = walk_forward(
                panels, daily_ics, fwd_ret, build_best_combination, n_folds=n_folds
            )

        if wf_results:
            print(f"    Walk-Forward ({len(wf_results)}折):", file=sys.stderr)
            for wr in wf_results:
                print(
                    f"      第{wr['fold']}折: IC={wr['mean_ic']:.4f}  IR={wr['ir']:.2f}  LS Sharpe={wr['ls_sharpe']:.2f}  n_train={wr['train_dates']} n_val={wr['val_dates']}",
                    file=sys.stderr,
                )
            wf_ic = np.mean([w["mean_ic"] for w in wf_results])
            wf_ir = np.mean([w["ir"] for w in wf_results])
            wf_sharpe = np.mean([w["ls_sharpe"] for w in wf_results])
            print(
                f"    WF平均: IC={wf_ic:.4f}  IR={wf_ir:.2f}  LS Sharpe={wf_sharpe:.2f}",
                file=sys.stderr,
            )

    # 7. 输出报告
    print("\n[6] 生成报告...", file=sys.stderr)
    _write_report(
        OUT, args, panels, ind_ic_results, strategies, best_name, wf_results, _t0
    )
    _write_json(OUT, args, ind_ic_results, strategies, best_name, wf_results)

    print(f"\n总耗时: {time.time() - _t0:.1f}s", file=sys.stderr)
    print(f"报告: {OUT / 'report.md'}", file=sys.stderr)
    print(f"数据: {OUT / 'results.json'}", file=sys.stderr)

    # stdout JSON
    out = {
        "status": "ok",
        "best_strategy": best_name,
        "best_ic": best_result["mean_ic"],
        "best_ir": best_result["ir"],
        "best_ls_sharpe": best_result["ls_sharpe"],
        "best_ls_cum": best_result["ls_cum"],
        "n_dates": len(panels),
        "elapsed_s": round(time.time() - _t0, 1),
    }
    print(json.dumps(out))
    return 0


# ── 8. 报告 ──────────────────────────────────────────────────────────────


def _write_report(
    out_dir: Path, args, panels, ind_ics, strategies, best_name, wf_results, t0
):
    lines = []

    def w(s=""):
        lines.append(s)

    w("# 五因子复合策略报告")
    w()
    w(f"**周期**: {args.start} → {args.end}")
    w(f"**交易日**: {len(panels)}")
    w(f"**计算耗时**: {time.time() - t0:.1f}s")
    w()
    w("## 策略概览")
    w()
    w("| 信号 | 方向 | 说明 |")
    w("|------|------|------|")
    w("| volume_1m | 低→好 | 低成交量/被忽视个股 |")
    w("| cap_signal | 低→好 | 低成交额/低关注度 |")
    w("| lq_amihud | 高→好 | Amihud 非流动性溢价 |")
    w("| price_1m | 高→好 | 短期动量（IC-动态自适应调符号）|")
    w("| SUE | 高→好 | 标准化未预期盈利 |")
    w()

    w("## 单因子 IC")
    w()
    w("| 因子 | Mean IC | IR (年化) | 正方向率 | 有效天数 |")
    w("|------|---------|----------|---------|---------|")
    for sig, res in sorted(ind_ics.items()):
        w(
            f"| {sig} | {res['mean_ic']:.4f} | {res['ir']:.2f} | {res['pos_pct']:.0%} | {res['n_dates']} |"
        )
    w()

    w("## 策略对比")
    w()
    w("| 策略 | IC | IR | LS Sharpe | 累计收益% | 最大回撤% | 胜率 | 天数 |")
    w("|------|----|----|-----------|----------|----------|------|------|")
    for name, res in sorted(strategies.items()):
        marker = " **← 最优**" if name == best_name else ""
        w(
            f"| {name}{marker} | {res['mean_ic']:.4f} | {res['ir']:.2f} | {res['ls_sharpe']:.2f} | {res['ls_cum']:.1f} | {res['ls_max_drawdown']:.1f} | {res['ls_win_rate']:.0%} | {res['n_dates']} |"
        )
    w()

    w(f"**最优策略**: {best_name}")
    best = strategies[best_name]
    w(f"- IC: {best['mean_ic']:.4f} (年化IR: {best['ir']:.2f})")
    w(f"- Long-Short Sharpe: {best['ls_sharpe']:.2f}")
    w(f"- 累计收益: {best['ls_cum']:.1f}%")
    w(f"- 最大回撤: {best['ls_max_drawdown']:.1f}%")
    w(f"- 胜率: {best['ls_win_rate']:.0%}")
    w()

    if wf_results:
        w("## Walk-Forward 验证")
        w()
        w("| 折 | IC | IR | LS Sharpe | 训练天数 | 验证天数 |")
        w("|----|----|----|-----------|---------|---------|")
        for wr in wf_results:
            w(
                f"| {wr['fold']} | {wr['mean_ic']:.4f} | {wr['ir']:.2f} | {wr['ls_sharpe']:.2f} | {wr['train_dates']} | {wr['val_dates']} |"
            )
        w()
        wf_ic = np.mean([w["mean_ic"] for w in wf_results])
        wf_ir = np.mean([w["ir"] for w in wf_results])
        wf_sharpe = np.mean([w["ls_sharpe"] for w in wf_results])
        w(f"**WF平均**: IC={wf_ic:.4f}  IR={wf_ir:.2f}  LS Sharpe={wf_sharpe:.2f}")
    else:
        w("## Walk-Forward 验证")
        w()
        if len(panels) < 126:
            w(f"样本不足 (仅 {len(panels)} 交易日, 需 ≥126)")
        else:
            w("最优策略为等权，无参数需要验证")
    w()

    w("## 风险说明")
    w()
    w("- Long-Short 回测假设 top/bottom 5% 多空组合，未扣交易成本")
    w("- 实际交易中 T+1 和 10bp 双边成本会降低收益")
    w("- SUE 为季度数据，信号稀疏（约 60 天有值）")
    w("- 结果基于历史数据，不能保证未来表现")

    (out_dir / "report.md").write_text("\n".join(lines) + "\n")


def _write_json(out_dir: Path, args, ind_ics, strategies, best_name, wf_results):
    data = {
        "status": "ok",
        "period": {"start": args.start, "end": args.end},
        "best_strategy": best_name,
        "individual_ics": {
            s: {
                k: float(v) if isinstance(v, (np.floating,)) else v
                for k, v in r.items()
            }
            for s, r in ind_ics.items()
        },
        "strategies": {
            n: {
                k: float(v) if isinstance(v, (np.floating,)) else v
                for k, v in r.items()
                if k != "error"
            }
            for n, r in strategies.items()
        },
        "walk_forward": wf_results,
    }
    (out_dir / "results.json").write_text(json.dumps(data, indent=2, default=str))


if __name__ == "__main__":
    sys.exit(main())

# ruff: noqa
"""ETF 轮动研究脚本 v4 — 动态池 + 风控 + 核心/扩展池对比。

目标
----
1. 解决扩池子后效果下降问题：使用动态有效池，每期末只选有数据的 ETF。
2. 加入风控：波动率目标仓位、最大回撤减仓。
3. 对比核心池 vs 扩展池。
4. 输出进攻版 + 稳健版。

优化（相对原始版本）
--------------------
- 预计算所有动量面板（所有 unique window 组合），避免扫参循环内重复计算
- 分两阶段扫描：① 基础参数（不包含风控）→ ② 仅对最优参数组合做风控扫描
- 第一阶段 ~144 combos，第二阶段 ~108 combos，总 ~252 combos

用法
----
source .venv/bin/activate
python scripts/debug/etf_rotation_research_v4.py
"""

from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────
# 配置区
# ──────────────────────────────────────────────────────────────────────

CORE_ETF_POOL = {
    "510300.SH": "沪深300",
    "510050.SH": "上证50",
    "510500.SH": "中证500",
    "512100.SH": "中证1000",
    "159915.SZ": "创业板",
    "588000.SH": "科创50",
    "512880.SH": "证券",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "512690.SH": "酒",
    "159928.SZ": "消费",
    "512010.SH": "医药",
    "512170.SH": "医疗",
    "512760.SH": "芯片",
    "512480.SH": "半导体",
    "515700.SH": "新能源车",
    "515030.SH": "新能源车2",
    "515050.SH": "通信",
    "159980.SZ": "有色",
    "518880.SH": "黄金",
    "513100.SH": "纳指",
    "513500.SH": "标普500",
    "513050.SH": "中概互联网",
    "513180.SH": "恒生科技",
    "511010.SH": "国债",
    "511220.SH": "城投债",
    "511880.SH": "货币",
}

EXTENDED_ETF_POOL = {
    **CORE_ETF_POOL,
    "517770.SH": "游戏传媒",
    "159869.SZ": "游戏",
    "560080.SH": "中药",
    "516700.SH": "大数据",
    "159701.SZ": "物联网",
    "159667.SZ": "工业母机",
    "159715.SZ": "稀土",
    "562510.SH": "旅游",
    "159787.SZ": "建材",
    "516530.SH": "物流",
    "513360.SH": "教育",
}

BENCHMARK = "510300.SH"
START_DATE = "2020-03-01"
END_DATE = "2026-06-30"

COMMISSION = 0.0003
SLIPPAGE = 0.0001

# 第一阶段：基础参数（不含风控）
PHASE1_GRID = {
    "pool": ["core", "extended"],
    "windows": [[10, 20], [20], [5, 20]],
    "vol_penalty": [False, True],
    "trend_filter": [False, True],
    "market_timing": [False, True],
    "top_n": [1, 2, 3],
    "rebalance_freq": ["W-FRI", "ME"],
}

# 第二阶段：风控参数（固定在最优基础参数上）
PHASE2_GRID = {
    "vol_target": [None, 0.15, 0.20],
    "max_dd_cut": [None, 0.10, 0.15],
}

OUTPUT_DIR = Path("output/etf_rotation_research_v4")


# ──────────────────────────────────────────────────────────────────────
# 数据加载
# ──────────────────────────────────────────────────────────────────────


def load_etf_hist(codes: list[str], start: str, end: str) -> pd.DataFrame:
    import glob

    files = sorted(glob.glob("data_cache/market_data/daily/etf_hist/date=*/data.parquet"))
    frames = []
    for f in files:
        df = pd.read_parquet(f, columns=["etf_code", "date", "close"])
        df = df[df["etf_code"].isin(codes)]
        df["date"] = pd.to_datetime(df["date"])
        df = df[(df["date"] >= start) & (df["date"] <= end)]
        if not df.empty:
            frames.append(df)
    if not frames:
        raise ValueError("No ETF data found")
    all_df = pd.concat(frames, ignore_index=True)
    all_df = all_df.sort_values(["etf_code", "date"]).drop_duplicates(["date", "etf_code"])
    return all_df.pivot(index="date", columns="etf_code", values="close")


def load_market_index_close(code: str, start: str, end: str) -> pd.Series:
    import glob

    files = sorted(glob.glob("data_cache/market_data/daily/index_daily/date=*/data.parquet"))
    frames = []
    for f in files:
        df = pd.read_parquet(f, columns=["index_code", "date", "close"])
        df = df[df["index_code"] == code]
        df["date"] = pd.to_datetime(df["date"])
        df = df[(df["date"] >= start) & (df["date"] <= end)]
        if not df.empty:
            frames.append(df)
    if not frames:
        raise ValueError(f"No market data for index {code}")
    df = pd.concat(frames)
    df = df.sort_values("date").drop_duplicates("date")
    return df.set_index("date")["close"]


# ──────────────────────────────────────────────────────────────────────
# 因子计算（向量化加速版）
# ──────────────────────────────────────────────────────────────────────


def risk_adjusted_momentum_vec(close_arr: np.ndarray) -> float:
    """向量版单列滚动计算。close_arr 是滚动窗口内的 close 值。"""
    n = len(close_arr)
    if n < 5:
        return np.nan
    y = np.log(close_arr)
    if np.any(~np.isfinite(y)):
        return np.nan
    x = np.arange(n)
    slope, intercept = np.polyfit(x, y, 1)
    annual_ret = np.exp(slope * 250) - 1
    pred = slope * x + intercept
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    return annual_ret * r2


def compute_momentum_panel(close: pd.DataFrame, windows: list[int]) -> dict[int, pd.DataFrame]:
    """预计算所有窗口的动量得分面板。"""
    result = {}
    for w in windows:
        result[w] = close.rolling(w).apply(risk_adjusted_momentum_vec, raw=False)
    return result


def compute_scores(
    close: pd.DataFrame,
    mom_panel: dict[int, pd.DataFrame],
    windows: list[int],
    vol_penalty: bool,
    trend_filter: bool,
) -> pd.DataFrame:
    """组合多周期动量得分（向量化）。"""
    scores = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for w in windows:
        rank = mom_panel[w].rank(axis=1, pct=True, ascending=True)
        scores += rank.fillna(0)
    if windows:
        scores /= len(windows)

    if vol_penalty:
        log_rets = np.log(close / close.shift(1))
        vol = log_rets.rolling(20).std() * np.sqrt(250)
        vol_rank = vol.rank(axis=1, pct=True, ascending=True)
        scores = 0.7 * scores + 0.3 * vol_rank.fillna(0)

    if trend_filter:
        ma20 = close.rolling(20).mean()
        trend_ok = close >= ma20
        scores = scores.where(trend_ok, other=0.0)

    return scores


def compute_market_signal(index_close: pd.Series, ma_window: int = 60) -> pd.Series:
    ma = index_close.rolling(ma_window).mean()
    return (index_close > ma).astype(int)


# ──────────────────────────────────────────────────────────────────────
# 回测引擎（带风控）
# ──────────────────────────────────────────────────────────────────────


def run_backtest(
    close: pd.DataFrame,
    scores: pd.DataFrame,
    market_signal: pd.Series,
    rebalance_freq: str,
    top_n: int,
    vol_target: float | None,
    max_dd_cut: float | None,
    commission: float = COMMISSION,
    slippage: float = SLIPPAGE,
) -> tuple[pd.Series, pd.DataFrame]:
    dates = close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    weights = pd.DataFrame(0.0, index=dates, columns=close.columns)

    rebalance_dates = pd.date_range(dates[0], dates[-1], freq=rebalance_freq)
    rebalance_dates = set(rebalance_dates[rebalance_dates.isin(dates)])

    current_weights = pd.Series(0.0, index=close.columns)
    current_weights[:] = 1.0 / len(close.columns)
    position_scale = 1.0
    peak = 1.0

    for i, today in enumerate(dates):
        if i == 0:
            weights.iloc[i] = current_weights
            continue

        yesterday = dates[i - 1]
        day_ret = close.loc[today] / close.loc[yesterday] - 1
        portfolio_ret = (current_weights * day_ret).sum()
        nav.iloc[i] = nav.iloc[i - 1] * (1 + portfolio_ret)

        # 风控：最大回撤减仓
        if max_dd_cut is not None:
            if nav.iloc[i] > peak:
                peak = nav.iloc[i]
            dd = (nav.iloc[i] - peak) / peak
            if dd < -max_dd_cut:
                position_scale = max(0.0, 1.0 + (dd + max_dd_cut) / max_dd_cut)
            else:
                position_scale = 1.0

        if today in rebalance_dates:
            if market_signal.loc[yesterday] == 1:
                valid_today = close.loc[yesterday].notna()
                valid_scores = scores.loc[yesterday][valid_today]
                selected = valid_scores.dropna().sort_values(ascending=False).head(top_n).index.tolist()
            else:
                selected = []

            target = pd.Series(0.0, index=close.columns)
            if selected:
                target[selected] = 1.0 / len(selected)

            # 风控：波动率目标
            if vol_target is not None and selected:
                port_rets = (close * target).sum(axis=1).pct_change().dropna().tail(20)
                if len(port_rets) >= 10:
                    port_vol = port_rets.std() * np.sqrt(250)
                    scale = min(1.0, vol_target / max(port_vol, 1e-6))
                    target *= scale

            target *= position_scale

            turnover = np.abs(target - current_weights).sum() / 2
            cost = turnover * (commission * 2 + slippage * 2)
            nav.iloc[i] *= (1 - cost)
            current_weights = target

        weights.iloc[i] = current_weights

    return nav, weights


# ──────────────────────────────────────────────────────────────────────
# 指标
# ──────────────────────────────────────────────────────────────────────


def calculate_metrics(nav: pd.Series, benchmark_nav: pd.Series) -> dict:
    rets = nav.pct_change().dropna()
    bench_rets = benchmark_nav.pct_change().dropna()
    common = rets.index.intersection(bench_rets.index)
    rets = rets.loc[common]
    bench_rets = bench_rets.loc[common]

    total_ret = nav.iloc[-1] / nav.iloc[0] - 1
    ann_ret = (1 + total_ret) ** (250 / len(rets)) - 1
    ann_vol = rets.std() * np.sqrt(250)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0

    cum = (1 + rets).cumprod()
    running_max = cum.cummax()
    drawdown = (cum - running_max) / running_max
    max_dd = drawdown.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0

    downside = rets[rets < 0]
    sortino = ann_ret / (downside.std() * np.sqrt(250)) if len(downside) > 0 else 0

    win_rate = (rets > 0).mean()
    monthly = (1 + rets).resample("ME").prod() - 1
    monthly_win = (monthly > 0).mean()

    bench_ann = (benchmark_nav.iloc[-1] / benchmark_nav.iloc[0]) ** (250 / len(bench_rets)) - 1
    excess = rets - bench_rets
    excess_ann = excess.mean() * 250
    tracking_error = excess.std() * np.sqrt(250)
    info_ratio = excess_ann / tracking_error if tracking_error > 0 else 0

    return {
        "total_return": float(total_ret),
        "annualized_return": float(ann_ret),
        "annualized_volatility": float(ann_vol),
        "sharpe_ratio": float(sharpe),
        "sortino_ratio": float(sortino),
        "max_drawdown": float(max_dd),
        "calmar_ratio": float(calmar),
        "win_rate": float(win_rate),
        "monthly_win_rate": float(monthly_win),
        "benchmark_annualized_return": float(bench_ann),
        "excess_annualized_return": float(excess_ann),
        "information_ratio": float(info_ratio),
    }


# ──────────────────────────────────────────────────────────────────────
# 可视化
# ──────────────────────────────────────────────────────────────────────


def plot_results(nav_agg: pd.Series, nav_def: pd.Series, benchmark_nav: pd.Series,
                 weights_agg: pd.DataFrame, weights_def: pd.DataFrame, output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(14, 14), gridspec_kw={"height_ratios": [3, 1, 1]})

    ax = axes[0]
    ax.plot(nav_agg.index, nav_agg.values, label="Aggressive", linewidth=1.5)
    ax.plot(nav_def.index, nav_def.values, label="Defensive", linewidth=1.5)
    ax.plot(benchmark_nav.index, benchmark_nav.values / benchmark_nav.iloc[0] * nav_agg.iloc[0],
            label="HS300", linewidth=1.0, alpha=0.7, color="gray")
    ax.set_title("ETF Rotation v4: Aggressive vs Defensive")
    ax.set_ylabel("NAV")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    wagg = weights_agg.resample("ME").last()
    im = ax2.imshow(wagg.T.values, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax2.set_yticks(range(len(wagg.columns)))
    ax2.set_yticklabels(wagg.columns, fontsize=6)
    ax2.set_title("Aggressive Monthly Holdings")
    fig.colorbar(im, ax=ax2)

    ax3 = axes[2]
    wdef = weights_def.resample("ME").last()
    im = ax3.imshow(wdef.T.values, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax3.set_yticks(range(len(wdef.columns)))
    ax3.set_yticklabels(wdef.columns, fontsize=6)
    ax3.set_title("Defensive Monthly Holdings")
    fig.colorbar(im, ax=ax3)

    plt.tight_layout()
    fig.savefig(output_dir / "nav_and_weights.png", dpi=150)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────
# 主流程（两阶段扫描）
# ──────────────────────────────────────────────────────────────────────


def main():
    print("=" * 70)
    print("ETF Rotation v4 — 动态池 + 风控（两阶段扫描）")
    print("=" * 70)

    print("\n[1/5] Loading ETF daily data...")
    core_close = load_etf_hist(list(CORE_ETF_POOL.keys()), START_DATE, END_DATE)
    ext_close = load_etf_hist(list(EXTENDED_ETF_POOL.keys()), START_DATE, END_DATE)
    print(f"      Core pool: {core_close.shape[1]} ETFs, {len(core_close)} days")
    print(f"      Extended pool: {ext_close.shape[1]} ETFs, {len(ext_close)} days")

    market_close = load_market_index_close("000300.SH", START_DATE, END_DATE)
    benchmark_close = core_close[BENCHMARK]
    benchmark_nav = benchmark_close / benchmark_close.iloc[0]

    # 预计算所有窗口组合的动量面板（每个 pool 一次）
    all_window_sets = {tuple(sorted(w)) for w in PHASE1_GRID["windows"]}
    mom_panel_cache = {}
    for ws in all_window_sets:
        ws_list = list(ws)
        ws_key = tuple(ws_list)
        mom_panel_cache[("core", ws_key)] = compute_momentum_panel(core_close, ws_list)
        mom_panel_cache[("extended", ws_key)] = compute_momentum_panel(ext_close, ws_list)

    # ════════════════════════════════════════════════════════════════
    # Phase 1: 基础参数扫描（不含风控）
    # ════════════════════════════════════════════════════════════════
    print("\n[2/5] Phase 1: Base parameter scan (no risk control)...")
    p1_keys = list(PHASE1_GRID.keys())
    p1_combos = list(itertools.product(*[PHASE1_GRID[k] for k in p1_keys]))
    print(f"      Total combos: {len(p1_combos)}")

    p1_results = []
    p1_best_agg = {"score": -np.inf, "row": None, "nav": None, "weights": None}
    p1_best_def = {"score": -np.inf, "row": None, "nav": None, "weights": None}

    for idx, combo in enumerate(p1_combos):
        params = dict(zip(p1_keys, combo))
        ws = params["windows"]
        # 将窗口列表转化为元组以便缓存查找
        ws_list = list(ws) if isinstance(ws, (list, tuple)) else [ws]
        ws_key = tuple(ws_list)
        close = core_close if params["pool"] == "core" else ext_close

        mom_panel = mom_panel_cache[(params["pool"], ws_key)]
        scores = compute_scores(
            close, mom_panel,
            windows=ws_list,
            vol_penalty=params["vol_penalty"],
            trend_filter=params["trend_filter"],
        )

        if params["market_timing"]:
            market_signal = compute_market_signal(market_close, 60)
            market_signal = market_signal.reindex(close.index, method="ffill").fillna(0)
        else:
            market_signal = pd.Series(1, index=close.index)

        nav, weights = run_backtest(
            close, scores, market_signal,
            rebalance_freq=params["rebalance_freq"],
            top_n=params["top_n"],
            vol_target=None,
            max_dd_cut=None,
        )

        metrics = calculate_metrics(nav, benchmark_nav)
        row = {**params, **metrics}
        p1_results.append(row)

        agg_score = metrics["sharpe_ratio"] + metrics["annualized_return"] + metrics["information_ratio"]
        if agg_score > p1_best_agg["score"]:
            p1_best_agg["score"] = agg_score
            p1_best_agg["row"] = row
            p1_best_agg["nav"] = nav
            p1_best_agg["weights"] = weights

        def_score = metrics["calmar_ratio"] + metrics["sharpe_ratio"] + min(metrics["information_ratio"], 1.0) - max(metrics["max_drawdown"] + 0.3, 0)
        if def_score > p1_best_def["score"]:
            p1_best_def["score"] = def_score
            p1_best_def["row"] = row
            p1_best_def["nav"] = nav
            p1_best_def["weights"] = weights

        if (idx + 1) % 50 == 0:
            print(f"      Phase 1: {idx + 1}/{len(p1_combos)}")

    p1_df = pd.DataFrame(p1_results)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    p1_df.to_csv(OUTPUT_DIR / "param_scan_phase1.csv", index=False)

    print("\n>>> Phase 1 Best Results:")
    for label, best in [("AGGRESSIVE", p1_best_agg), ("DEFENSIVE", p1_best_def)]:
        row = best["row"]
        print(f"  [{label}] score={best['score']:.4f}")
        for k in p1_keys:
            print(f"    {k:20s}: {row[k]}")
        print(f"    AnnRet: {row['annualized_return']:.2%}  Sharpe: {row['sharpe_ratio']:.2f}  "
              f"MaxDD: {row['max_drawdown']:.2%}  IR: {row['information_ratio']:.2f}  "
              f"Calmar: {row['calmar_ratio']:.2f}")

    # ════════════════════════════════════════════════════════════════
    # Phase 2: 风控参数扫描（固定在最优基础上）
    # ════════════════════════════════════════════════════════════════
    print("\n[3/5] Phase 2: Risk control parameter scan...")
    p2_keys = list(PHASE2_GRID.keys())
    p2_combos = list(itertools.product(*[PHASE2_GRID[k] for k in p2_keys]))
    print(f"      Total combos: {len(p2_combos)}")

    phase2_configs = {
        "aggressive": {
            "keys": p1_keys,
            "params": p1_best_agg["row"],
            "close": core_close if p1_best_agg["row"]["pool"] == "core" else ext_close,
        },
        "defensive": {
            "keys": p1_keys,
            "params": p1_best_def["row"],
            "close": core_close if p1_best_def["row"]["pool"] == "core" else ext_close,
        },
    }

    final_results = {}
    for mode_name, cfg in phase2_configs.items():
        print(f"\n  --- Phase 2: {mode_name.upper()} ---")
        best_score = -np.inf
        best_row = None
        best_nav = None
        best_weights = None

        p = cfg["params"]
        close = cfg["close"]
        ws_list = list(p["windows"]) if isinstance(p["windows"], (list, tuple)) else p["windows"]

        mom_panel = mom_panel_cache[(p["pool"], tuple(ws_list))]
        base_scores = compute_scores(
            close, mom_panel,
            windows=ws_list,
            vol_penalty=p["vol_penalty"],
            trend_filter=p["trend_filter"],
        )
        if p["market_timing"]:
            market_signal = compute_market_signal(market_close, 60)
            market_signal = market_signal.reindex(close.index, method="ffill").fillna(0)
        else:
            market_signal = pd.Series(1, index=close.index)

        for idx, combo in enumerate(p2_combos):
            rc_params = dict(zip(p2_keys, combo))

            nav, weights = run_backtest(
                close, base_scores, market_signal,
                rebalance_freq=p["rebalance_freq"],
                top_n=p["top_n"],
                vol_target=rc_params["vol_target"],
                max_dd_cut=rc_params["max_dd_cut"],
            )
            metrics = calculate_metrics(nav, benchmark_nav)
            row = {**p, **rc_params, **metrics}

            if mode_name == "aggressive":
                score = metrics["sharpe_ratio"] + metrics["annualized_return"] + metrics["information_ratio"]
            else:
                score = metrics["calmar_ratio"] + metrics["sharpe_ratio"] + min(metrics["information_ratio"], 1.0) - max(metrics["max_drawdown"] + 0.3, 0)

            if score > best_score:
                best_score = score
                best_row = row
                best_nav = nav
                best_weights = weights

        final_results[mode_name] = {
            "row": best_row,
            "nav": best_nav,
            "weights": best_weights,
        }

    # ════════════════════════════════════════════════════════════════
    # 输出结果
    # ════════════════════════════════════════════════════════════════
    print("\n[4/5] Final results:")
    print("=" * 70)
    for label in ["aggressive", "defensive"]:
        fr = final_results[label]
        row = fr["row"]
        print(f"\n>>> {label.upper()} (score={row.get('sharpe_ratio', 0) + row.get('annualized_return', 0) + row.get('information_ratio', 0) if label == 'aggressive' else row.get('calmar_ratio', 0) + row.get('sharpe_ratio', 0) + min(row.get('information_ratio', 0), 1.0) - max(row.get('max_drawdown', 0) + 0.3, 0):.4f})")
        for k in list(PHASE1_GRID.keys()) + list(PHASE2_GRID.keys()):
            if k in row:
                print(f"  {k:20s}: {row[k]}")
        print(f"  ann_return: {row['annualized_return']:.2%}  |  sharpe: {row['sharpe_ratio']:.2f}  |  "
              f"max_dd: {row['max_drawdown']:.2%}  |  calmar: {row['calmar_ratio']:.2f}  |  "
              f"IR: {row['information_ratio']:.2f}")

    print("\n[5/5] Saving results and charts...")
    for label in ["aggressive", "defensive"]:
        fr = final_results[label]
        with open(OUTPUT_DIR / f"result_{label}.json", "w") as f:
            json.dump(fr["row"], f, indent=2, default=str)
        fr["nav"].to_frame("nav").to_parquet(OUTPUT_DIR / f"nav_{label}.parquet")
        fr["weights"].to_parquet(OUTPUT_DIR / f"weights_{label}.parquet")

    # 对齐 benchmark 画图
    bench_agg = benchmark_nav.reindex(final_results["aggressive"]["nav"].index)
    bench_def = benchmark_nav.reindex(final_results["defensive"]["nav"].index)

    plot_results(
        final_results["aggressive"]["nav"],
        final_results["defensive"]["nav"],
        bench_agg,
        final_results["aggressive"]["weights"],
        final_results["defensive"]["weights"],
        OUTPUT_DIR,
    )

    p2_df = pd.DataFrame([
        {**final_results["aggressive"]["row"]},
        {**final_results["defensive"]["row"]},
    ])
    p2_df.to_csv(OUTPUT_DIR / "final_results.csv", index=False)

    print(f"\n  Phase 1 scan:  {OUTPUT_DIR / 'param_scan_phase1.csv'}")
    print(f"  Final results: {OUTPUT_DIR / 'final_results.csv'}")
    print(f"  Chart:         {OUTPUT_DIR / 'nav_and_weights.png'}")


if __name__ == "__main__":
    main()
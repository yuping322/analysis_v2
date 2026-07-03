# ruff: noqa
"""ETF 轮动研究脚本 v3：真实 ETF + 概念热点 + 进攻/稳健双版本。

目标
----
在宽基/行业/主题/商品/跨境/债券 ETF 池上，用多周期动量 + 动量加速度 +
波动率/下行波动率惩罚 + 趋势过滤 + 大盘择时，构建进攻版和稳健版两套策略。

输出
----
- 进攻版最优参数与回测指标
- 稳健版最优参数与回测指标
- 净值对比图、权重热图
- result_aggressive.json / result_defensive.json

用法
----
source .venv/bin/activate
python scripts/debug/etf_rotation_research.py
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

# ETF 池：宽基 + 行业/主题 + 商品 + 跨境 + 债券货币
ETF_POOL = {
    # 宽基
    "510300.SH": "沪深300",
    "510050.SH": "上证50",
    "510500.SH": "中证500",
    "512100.SH": "中证1000",
    "159915.SZ": "创业板",
    "588000.SH": "科创50",
    # 金融地产
    "512880.SH": "证券",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    # 消费医药
    "512690.SH": "酒",
    "159928.SZ": "消费",
    "512010.SH": "医药",
    "512170.SH": "医疗",
    # 科技制造
    "512760.SH": "芯片",
    "512480.SH": "半导体",
    "515700.SH": "新能源车",
    "515030.SH": "新能源车2",
    "515050.SH": "通信",
    # 周期商品
    "159980.SZ": "有色",
    "518880.SH": "黄金",
    # 跨境
    "513100.SH": "纳指",
    "513500.SH": "标普500",
    "513050.SH": "中概互联网",
    "513180.SH": "恒生科技",
    # 债券货币（稳健版可配）
    "511010.SH": "国债",
    "511220.SH": "城投债",
    "511880.SH": "货币",
    # 新增主题
    "589090.SH": "科创AI",
    "589230.SH": "科创人工智能",
    "159272.SZ": "机器人",
    "517770.SH": "游戏传媒",
    "159869.SZ": "游戏",
    "560080.SH": "中药",
    "159297.SZ": "港股通创新药",
    "159153.SZ": "消费电子",
    "159273.SZ": "云计算",
    "516700.SH": "大数据",
    "159701.SZ": "物联网",
    "159667.SZ": "工业母机",
    "159715.SZ": "稀土",
    "512620.SH": "农业",
    "159172.SZ": "养殖",
    "562510.SH": "旅游",
    "515730.SH": "家居家电",
    "159133.SZ": "化工",
    "159787.SZ": "建材",
    "516530.SH": "物流",
    "513360.SH": "教育",
}

# 概念/主题分组：同类 ETF 过度集中时惩罚
groups = {
    "宽基": ["510300.SH", "510050.SH", "510500.SH", "512100.SH", "159915.SZ", "588000.SH"],
    "金融地产": ["512880.SH", "512800.SH", "512200.SH"],
    "消费医药": ["512690.SH", "159928.SZ", "512010.SH", "512170.SH", "560080.SH", "159297.SZ", "562510.SH", "515730.SH", "159172.SZ", "512620.SH"],
    "科技制造": ["512760.SH", "512480.SH", "515700.SH", "515030.SH", "515050.SH", "589090.SH", "589230.SH", "159272.SZ", "159153.SZ", "159273.SZ", "516700.SH", "159701.SZ", "159667.SZ"],
    "周期商品": ["159980.SZ", "518880.SH", "159715.SZ", "159133.SZ", "159787.SZ"],
    "跨境": ["513100.SH", "513500.SH", "513050.SH", "513180.SH", "517770.SH", "159869.SZ", "513360.SH", "516530.SH"],
    "固收现金": ["511010.SH", "511220.SH", "511880.SH"],
}
# 建立 code -> group 映射
ETF_GROUP = {}
for g, codes in groups.items():
    for c in codes:
        ETF_GROUP[c] = g

BENCHMARK = "510300.SH"
START_DATE = "2020-03-01"  # 留给疫情后，也确保大部分 ETF 有数据
END_DATE = "2026-06-30"

# 交易成本
COMMISSION = 0.0003
SLIPPAGE = 0.0001

# 参数扫描空间（精简到关键维度）
PARAM_GRID = {
    "windows": [
        [5, 20],      # 短周期抓热点/一日游
        [10, 20],     # 中短
        [20],         # 经典
    ],
    "use_acceleration": [False, True],
    "vol_penalty": [False, True],
    "downside_penalty": [False, True],
    "trend_filter": [False, True],
    "market_timing": [False, True],
    "top_n": [1, 2, 3],
    "rebalance_freq": ["W-FRI", "ME"],
}

OUTPUT_DIR = Path("output/etf_rotation_research")


# ──────────────────────────────────────────────────────────────────────
# 数据加载
# ──────────────────────────────────────────────────────────────────────


def load_etf_hist(codes: list[str], start: str, end: str) -> pd.DataFrame:
    """从 parquet 缓存读取 ETF 日线，返回 wide DataFrame date x code."""
    import glob

    files = glob.glob("data_cache/market_data/daily/etf_hist/date=*/data.parquet")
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
    """读取大盘指数日线。"""
    import glob

    files = glob.glob("data_cache/market_data/daily/index_daily/date=*/data.parquet")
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
# 因子计算
# ──────────────────────────────────────────────────────────────────────


def risk_adjusted_momentum(close: pd.Series) -> float:
    """年化收益 × R²。"""
    y = np.log(close.values)
    if np.any(~np.isfinite(y)):
        return np.nan
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)
    annual_ret = np.exp(slope * 250) - 1
    pred = slope * x + intercept
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    return annual_ret * r2


def compute_momentum_panel(close: pd.DataFrame, windows: list[int]) -> dict[int, pd.DataFrame]:
    """预计算各窗口风险调整动量。"""
    return {w: close.rolling(w).apply(risk_adjusted_momentum, raw=False) for w in windows}


def compute_scores(
    close: pd.DataFrame,
    mom_panel: dict[int, pd.DataFrame],
    windows: list[int],
    use_acceleration: bool,
    vol_penalty: bool,
    downside_penalty: bool,
    trend_filter: bool,
    group_penalty: bool,
) -> pd.DataFrame:
    """复合评分。"""
    scores = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    # 多窗口动量排名平均
    for w in windows:
        rank = mom_panel[w].rank(axis=1, pct=True, ascending=True)
        scores = scores.add(rank, fill_value=0)
    scores = scores / len(windows)

    if use_acceleration:
        # 短周期相对长周期的动量变化 = 加速度
        short = min(windows)
        long = max(windows)
        accel = mom_panel[short] - mom_panel[long]
        accel_rank = accel.rank(axis=1, pct=True, ascending=True)
        scores = 0.6 * scores + 0.4 * accel_rank

    if vol_penalty:
        vol = np.log(close / close.shift(1)).rolling(20).std() * np.sqrt(250)
        vol_rank = vol.rank(axis=1, pct=True, ascending=True)
        scores = 0.7 * scores + 0.3 * vol_rank

    if downside_penalty:
        rets = np.log(close / close.shift(1))
        downside = rets[rets < 0].rolling(20).std() * np.sqrt(250)
        downside_rank = downside.rank(axis=1, pct=True, ascending=True)
        scores = 0.7 * scores + 0.3 * downside_rank

    if trend_filter:
        ma20 = close.rolling(20).mean()
        trend_ok = close >= ma20
        scores = scores.where(trend_ok, other=0)

    if group_penalty:
        # 同类 ETF 当前平均得分，对自身得分做轻微回归
        for date in scores.index:
            row = scores.loc[date]
            group_avg = {}
            for g, codes in groups.items():
                valid = [c for c in codes if c in row.index]
                if valid:
                    group_avg[g] = row[valid].mean()
            for c in row.index:
                g = ETF_GROUP.get(c)
                if g and g in group_avg and not pd.isna(group_avg[g]):
                    scores.loc[date, c] = 0.8 * row[c] + 0.2 * group_avg[g]

    return scores


def compute_market_signal(index_close: pd.Series, ma_window: int) -> pd.Series:
    ma = index_close.rolling(ma_window).mean()
    return (index_close > ma).astype(int)


# ──────────────────────────────────────────────────────────────────────
# 回测引擎
# ──────────────────────────────────────────────────────────────────────


def run_backtest(
    close: pd.DataFrame,
    scores: pd.DataFrame,
    market_signal: pd.Series,
    rebalance_freq: str,
    top_n: int,
    commission: float = COMMISSION,
    slippage: float = SLIPPAGE,
) -> tuple[pd.Series, pd.DataFrame]:
    dates = close.index
    nav = pd.Series(1.0, index=dates)
    weights = pd.DataFrame(0.0, index=dates, columns=close.columns)

    rebalance_dates = pd.date_range(dates[0], dates[-1], freq=rebalance_freq)
    rebalance_dates = rebalance_dates[rebalance_dates.isin(dates)]

    current_weights = pd.Series(0.0, index=close.columns)
    current_weights[close.columns] = 1.0 / len(close.columns)

    for i, today in enumerate(dates):
        if i == 0:
            weights.iloc[i] = current_weights
            continue

        yesterday = dates[i - 1]
        day_ret = close.loc[today] / close.loc[yesterday] - 1
        portfolio_ret = (current_weights * day_ret).sum()
        nav.iloc[i] = nav.iloc[i - 1] * (1 + portfolio_ret)

        if today in rebalance_dates:
            if market_signal.loc[yesterday] == 1:
                score_t = scores.loc[yesterday]
                selected = score_t.dropna().sort_values(ascending=False).head(top_n).index.tolist()
            else:
                selected = []

            target = pd.Series(0.0, index=close.columns)
            if selected:
                target[selected] = 1.0 / len(selected)

            turnover = np.abs(target - current_weights).sum() / 2
            cost = turnover * (commission * 2 + slippage * 2)
            nav.iloc[i] = nav.iloc[i] * (1 - cost)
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


def plot_results(nav_agg: pd.Series, nav_def: pd.Series, benchmark_nav: pd.Series, weights_agg: pd.DataFrame, weights_def: pd.DataFrame, output_dir: Path):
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
    ax.set_title("ETF Rotation: Aggressive vs Defensive")
    ax.set_ylabel("NAV")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    wagg = weights_agg.resample("ME").last()
    im = ax2.imshow(wagg.T.values, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax2.set_yticks(range(len(wagg.columns)))
    ax2.set_yticklabels(wagg.columns, fontsize=7)
    ax2.set_title("Aggressive Monthly Holdings")
    fig.colorbar(im, ax=ax2)

    ax3 = axes[2]
    wdef = weights_def.resample("ME").last()
    im = ax3.imshow(wdef.T.values, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax3.set_yticks(range(len(wdef.columns)))
    ax3.set_yticklabels(wdef.columns, fontsize=7)
    ax3.set_title("Defensive Monthly Holdings")
    fig.colorbar(im, ax=ax3)

    plt.tight_layout()
    fig.savefig(output_dir / "nav_and_weights.png", dpi=150)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────────────


def main():
    print("=" * 70)
    print("ETF 轮动研究脚本 v3 — 真实 ETF + 概念热点 + 双版本")
    print("=" * 70)

    print("\n[1/5] 加载 ETF 日线数据...")
    close = load_etf_hist(list(ETF_POOL.keys()), START_DATE, END_DATE)
    print(f"      数据区间: {close.index[0].date()} ~ {close.index[-1].date()}")
    print(f"      ETF 数量: {close.shape[1]}")

    # 过滤有效数据
    min_history = 120
    valid = close.count() >= min_history
    close = close.loc[:, valid]
    print(f"      有效 ETF: {close.columns.tolist()}")

    benchmark_close = close[BENCHMARK]
    benchmark_nav = benchmark_close / benchmark_close.iloc[0]
    market_close = load_market_index_close("000300.SH", START_DATE, END_DATE)

    print("\n[2/5] 预计算动量矩阵...")
    all_windows = sorted({w for ws in PARAM_GRID["windows"] for w in ws})
    mom_panel = compute_momentum_panel(close, all_windows)
    print(f"      窗口: {all_windows}")

    print("\n[3/5] 参数扫描...")
    keys = list(PARAM_GRID.keys())
    combinations = list(itertools.product(*[PARAM_GRID[k] for k in keys]))
    print(f"      总组合数: {len(combinations)}")

    results = []
    best_aggressive = {"score": -np.inf, "row": None, "nav": None, "weights": None}
    best_defensive = {"score": -np.inf, "row": None, "nav": None, "weights": None}

    for combo in combinations:
        params = dict(zip(keys, combo))

        scores = compute_scores(
            close, mom_panel,
            windows=params["windows"],
            use_acceleration=params["use_acceleration"],
            vol_penalty=params["vol_penalty"],
            downside_penalty=params["downside_penalty"],
            trend_filter=params["trend_filter"],
            group_penalty=False,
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
        )

        metrics = calculate_metrics(nav, benchmark_nav)
        row = {**params, **metrics}
        results.append(row)

        # 进攻版目标：高夏普 + 高收益 + 高 IR
        agg_score = metrics["sharpe_ratio"] + metrics["annualized_return"] + metrics["information_ratio"]
        if agg_score > best_aggressive["score"]:
            best_aggressive["score"] = agg_score
            best_aggressive["row"] = row
            best_aggressive["nav"] = nav
            best_aggressive["weights"] = weights

        # 稳健版目标：高 Calmar + 高夏普 + 低回撤 + 正 IR
        def_score = metrics["calmar_ratio"] + metrics["sharpe_ratio"] + min(metrics["information_ratio"], 1.0) - max(metrics["max_drawdown"] + 0.3, 0)
        if def_score > best_defensive["score"]:
            best_defensive["score"] = def_score
            best_defensive["row"] = row
            best_defensive["nav"] = nav
            best_defensive["weights"] = weights

    results_df = pd.DataFrame(results)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_DIR / "param_scan_v3.csv", index=False)

    print("\n[4/5] 最优结果:")
    print("=" * 70)
    for label, best in [("进攻版 AGGRESSIVE", best_aggressive), ("稳健版 DEFENSIVE", best_defensive)]:
        row = best["row"]
        print(f"\n>>> {label} (score={best['score']:.4f})")
        for k in keys:
            print(f"  {k:20s}: {row[k]}")
        print(f"  年化收益: {row['annualized_return']:.2%}  |  夏普: {row['sharpe_ratio']:.2f}  |  最大回撤: {row['max_drawdown']:.2%}  |  IR: {row['information_ratio']:.2f}")

    print("\n[5/5] 保存结果与图表...")
    with open(OUTPUT_DIR / "result_aggressive.json", "w") as f:
        json.dump(best_aggressive["row"], f, indent=2, default=str)
    with open(OUTPUT_DIR / "result_defensive.json", "w") as f:
        json.dump(best_defensive["row"], f, indent=2, default=str)

    best_aggressive["nav"].to_frame("nav").to_parquet(OUTPUT_DIR / "nav_aggressive.parquet")
    best_defensive["nav"].to_frame("nav").to_parquet(OUTPUT_DIR / "nav_defensive.parquet")
    best_aggressive["weights"].to_parquet(OUTPUT_DIR / "weights_aggressive.parquet")
    best_defensive["weights"].to_parquet(OUTPUT_DIR / "weights_defensive.parquet")

    plot_results(
        best_aggressive["nav"], best_defensive["nav"], benchmark_nav,
        best_aggressive["weights"], best_defensive["weights"], OUTPUT_DIR
    )

    print(f"\n  参数扫描 CSV: {OUTPUT_DIR / 'param_scan_v3.csv'}")
    print(f"  进攻版结果:   {OUTPUT_DIR / 'result_aggressive.json'}")
    print(f"  稳健版结果:   {OUTPUT_DIR / 'result_defensive.json'}")
    print(f"  对比图:       {OUTPUT_DIR / 'nav_and_weights.png'}")


if __name__ == "__main__":
    main()

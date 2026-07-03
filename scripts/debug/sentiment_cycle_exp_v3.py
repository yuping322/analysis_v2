#!/usr/bin/env python3
"""
情绪周期溢价率传导链 - 综合验证实验 V3

基于 cached stock_daily 数据（2014-2026, skip 2021 partial），
使用 change_pct >= 9.8% 作为涨停代理，计算每日溢价率。

验证：
  H1 - 溢价率动量（自相关）: premium(t) → premium(t+1)
  H2 - 情绪传导链: premium(t) → 涨停强度(t+1)
  H3 - regime 条件化：不同情绪状态下溢价率预测力不同
  H4 - 回测验证：基于溢价率的择时信号是否能跑赢基准

输出：data_cache/temp/research/sentiment_cycle_v3_{timestamp}/

比 V1/S1 改进：
  1. 数据范围从 116 天扩展到 1700+ 天
  2. 加入 limit_up_pool_enriched 交叉验证
  3. 统计检验（p-value + spearman）
  4. Walk-forward 验证溢价率择时信号
  5. 更完善的情绪状态机 + 状态转移矩阵
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

matplotlib.use("Agg")
sns.set_theme(style="whitegrid", font="Heiti TC", font_scale=0.9)
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 120})

PROJ = Path(__file__).resolve().parent.parent.parent
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT = PROJ / "data_cache" / "temp" / "research" / f"sentiment_cycle_v3_{TIMESTAMP}"

REGIME_LABELS = {0: "冰点", 1: "回暖", 2: "发酵", 3: "高潮", 4: "退潮"}
UP_BARRIER_10CM = 9.5   # 主板 10% 涨跌停
UP_BARRIER_20CM = 19.5  # 创业板/科创板 20% 涨跌停


def load_stock_daily() -> pd.DataFrame:
    """读取 stock_daily 缓存，兼容不同 schema（change_pct / pct_chg）。
    Skip 2021（只有 60 只股票的部分数据）。"""
    con = duckdb.connect()
    years_data = []
    for y in range(2014, 2027):
        if y == 2021:
            continue
        col = "pct_chg" if y <= 2020 else "change_pct"
        try:
            df = con.execute(f"""
                SELECT symbol, date, {col} AS change_pct
                FROM read_parquet(
                    'data_cache/market_data/daily/stock_daily/date={y}-*/data.parquet',
                    union_by_name=true
                )
                WHERE {col} IS NOT NULL
            """).fetchdf()
            if not df.empty:
                years_data.append(df)
        except Exception as e:
            print(f"  ⚠  {y} 读取失败: {e}")
    con.close()
    sd = pd.concat(years_data, ignore_index=True)
    sd["date"] = pd.to_datetime(sd["date"])
    sd = sd.sort_values(["symbol", "date"], ignore_index=True)
    print(f"  stock_daily: {len(sd):,} rows, "
          f"dates {sd['date'].min().date()} → {sd['date'].max().date()}, "
          f"{sd['date'].nunique()} trading days")
    return sd


def load_enriched_previous_pool() -> pd.DataFrame:
    """读取 limit_up_pool_enriched/previous 做交叉验证。"""
    con = duckdb.connect()
    try:
        ep = con.execute("""
            SELECT date, 代码 AS symbol, 涨跌幅 AS premium_rate, 昨日连板数 AS limit_times
            FROM read_parquet(
                'data_cache/market_data/daily/limit_up_pool_enriched/*/previous.parquet',
                union_by_name=true
            )
        """).fetchdf()
        ep["date"] = pd.to_datetime(ep["date"])
        print(f"  enrich_previous: {len(ep):,} rows, {ep['date'].nunique()} trading days")
        con.close()
        return ep
    except Exception as e:
        con.close()
        print(f"  ⚠  limit_up_pool_enriched 读取失败: {e}")
        return pd.DataFrame()


def compute_premium_rate(sd: pd.DataFrame) -> pd.DataFrame:
    """从 stock_daily 计算市场级溢价率（涨停股次日涨幅均值）"""
    sd = sd.sort_values(["symbol", "date"], ignore_index=True)
    sd["is_limit_up"] = (
    (sd["change_pct"] >= UP_BARRIER_10CM) & ~sd["symbol"].str.startswith(("30", "68"))
) | ((sd["change_pct"] >= UP_BARRIER_20CM) & sd["symbol"].str.startswith(("30", "68")))
    sd["change_pct_next"] = sd.groupby("symbol")["change_pct"].shift(-1)

    premium = sd[sd["is_limit_up"]].dropna(subset=["change_pct_next"]).copy()

    daily = premium.groupby("date").agg(
        premium_mean=("change_pct_next", "mean"),
        premium_median=("change_pct_next", "median"),
        premium_std=("change_pct_next", "std"),
        premium_win_rate=("change_pct_next", lambda x: (x > 0).mean()),
        limit_up_count=("is_limit_up", "count"),
        limit_up_count_today=("change_pct", lambda x: ( ((x >= UP_BARRIER_10CM) & ~x.str.startswith(("30", "68"))) | ((x >= UP_BARRIER_20CM) & x.str.startswith(("30", "68"))) ).sum()),
    ).reset_index()

    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date", ignore_index=True)
    daily["premium_accel"] = daily["premium_mean"].diff(1)
    daily["premium_jerk"] = daily["premium_accel"].diff(1)
    daily["limit_count_accel"] = daily["limit_up_count"].diff(1)

    return daily


def compute_enriched_premium(enriched: pd.DataFrame) -> pd.DataFrame:
    """从 limit_up_pool_enriched 计算市场级溢价率（直接使用涨跌幅字段）"""
    if enriched.empty:
        return pd.DataFrame()
    daily = enriched.groupby("date").agg(
        true_premium_mean=("premium_rate", "mean"),
        true_premium_median=("premium_rate", "median"),
        true_premium_std=("premium_rate", "std"),
        true_premium_count=("premium_rate", "count"),
        avg_limit_times=("limit_times", "mean"),
    ).reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    return daily.sort_values("date", ignore_index=True)


def test_hypotheses(daily: pd.DataFrame) -> dict:
    """检验全部假设，返回结构化结果"""
    results = {}
    needed = ["premium_mean", "premium_accel", "limit_up_count", "date"]
    missing = [c for c in needed if c not in daily.columns]
    if missing:
        print(f"  ⚠  missing columns for hypothesis testing: {missing}")
        return results

    # Helper for aligned pearson/spearman
    def _test(x_series, y_series, label=""):
        """Align and test two series, returns dict of stats."""
        aligned = pd.concat([x_series, y_series], axis=1, join="inner").dropna()
        if len(aligned) < 10:
            print(f"  ⚠  {label}: only {len(aligned)} aligned samples, skipping")
            return {}
        xv, yv = aligned.iloc[:, 0].values, aligned.iloc[:, 1].values
        pr, pp = stats.pearsonr(xv, yv)
        sr, sp = stats.spearmanr(xv, yv)
        return {"pearson": pr, "p": pp, "spearman": sr, "spearman_p": sp, "n": len(aligned)}

    # H1: premium(t) → premium(t+1)
    x = daily["premium_mean"]
    y = daily["premium_mean"].shift(-1)
    results["H1_prem_autocorr_lag1"] = _test(x, y, "H1_lag1")

    # H2: premium(t) → limit_up_count(t+1)
    x = daily["premium_mean"]
    y = daily["limit_up_count"].shift(-1)
    results["H2_prem_to_limit_count"] = _test(x, y, "H2")

    # H3: accel(t) → premium(t+1)
    x = daily["premium_accel"]
    y = daily["premium_mean"].shift(-1)
    results["H3_accel_to_next_prem"] = _test(x, y, "H3")

    # H4: limit_count(t) → premium(t+1)
    x = daily["limit_up_count"]
    y = daily["premium_mean"].shift(-1)
    results["H4_limit_to_next_prem"] = _test(x, y, "H4")

    # Additional connectivity chain tests
    for lag in [2, 3, 5, 10, 20]:
        results[f"lag{lag}_autocorr"] = {
            "pearson": float(daily["premium_mean"].corr(daily["premium_mean"].shift(lag)))
        }

    # premium → next premium win rate
    x = daily["premium_mean"]
    y = (daily["premium_mean"].shift(-1) > 0).astype(float)
    r = _test(x, y, "prem_to_next_winrate")
    if r:
        results["H1_prem_to_next_winrate"] = r

    return results


def cross_validate(daily: pd.DataFrame, enriched: pd.DataFrame) -> dict:
    """用 enriched 数据交叉验证 stock_daily 代理的溢价率"""
    if enriched.empty or "true_premium_mean" not in enriched.columns:
        return {}
    m = daily.merge(enriched, on="date", how="inner")
    if m.empty or "premium_mean" not in m.columns or "true_premium_mean" not in m.columns:
        return {}
    m = m.dropna(subset=["premium_mean", "true_premium_mean"])
    if len(m) < 3:
        return {}
    c, p = stats.pearsonr(m["premium_mean"], m["true_premium_mean"])
    s, sp = stats.spearmanr(m["premium_mean"], m["true_premium_mean"])
    return {
        "proxy_vs_true_pearson": c,
        "proxy_vs_true_p": p,
        "proxy_vs_true_spearman": s,
        "proxy_vs_true_spearman_p": sp,
        "common_dates": len(m),
        "proxy_mean_proxy": float(m["premium_mean"].mean()),
        "proxy_mean_true": float(m["true_premium_mean"].mean()),
    }


def classify_sentiment_regime(daily: pd.DataFrame) -> pd.DataFrame:
    """使用溢价率 + 涨停家数划分 5 个情绪状态"""
    df = daily.copy().sort_values("date", ignore_index=True)

    premium_z = (
        df["premium_mean"] - df["premium_mean"].rolling(20).mean()
    ) / df["premium_mean"].rolling(20).std().clip(lower=0.1)
    limit_z = (
        df["limit_up_count"] - df["limit_up_count"].rolling(20).mean()
    ) / df["limit_up_count"].rolling(20).std().clip(lower=0.1)

    composite = premium_z.fillna(0) + limit_z.fillna(0)

    regime = pd.Series(index=df.index, dtype=int)
    prev_r = 1
    for i in range(len(df)):
        cz = composite.iloc[i]
        pz = premium_z.iloc[i] if pd.notna(premium_z.iloc[i]) else 0
        lz = limit_z.iloc[i] if pd.notna(limit_z.iloc[i]) else 0

        if cz < -2.0 and pz < -1.0:
            r = 0  # 冰点
        elif cz > 2.0 or (pz > 1.5 and lz > 1.0):
            r = 3  # 高潮
        elif cz > 1.0 or (pz > 0.5 and lz > 0.5):
            r = 2  # 发酵
        elif cz < -1.0 or pz < -0.8:
            r = 4  # 退潮
        else:
            r = 1  # 回暖
        # 防振荡
        if prev_r == 0 and r >= 3:
            r = 1
        regime.iloc[i] = r
        prev_r = r

    df["sentiment_regime"] = regime.map(REGIME_LABELS)
    df["regime_idx"] = regime
    return df


def transition_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """计算状态转移矩阵"""
    prev = df["sentiment_regime"].shift(1)
    valid = prev.notna()
    tm = pd.crosstab(prev[valid], df.loc[valid, "sentiment_regime"], normalize="index")
    return tm


def walk_forward_premium_signal(daily: pd.DataFrame) -> dict:
    """Walk-forward: 溢价率动量择时信号收益"""
    df = daily.copy().sort_values("date").reset_index(drop=True)

    rolling_med = df["premium_mean"].rolling(20, min_periods=10).median().shift(1)
    df["signal"] = np.where(df["premium_mean"] > rolling_med, 1, 0)
    df["next_premium"] = df["premium_mean"].shift(-1)
    df["next_limit_count"] = df["limit_up_count"].shift(-1)

    df_long = df[df["signal"] == 1].dropna(subset=["next_premium"])
    df_short = df[df["signal"] == 0].dropna(subset=["next_premium"])

    stats_dict = {}
    for label, group in [("signal=1(做多)", df_long), ("signal=0(空仓)", df_short)]:
        if len(group) > 5:
            avg_next = float(group["next_premium"].mean())
            avg_limit = float(group["next_limit_count"].mean())
            win_rate = float((group["next_premium"] > 0).mean())
            stats_dict[label] = {
                "days": int(len(group)),
                "avg_next_premium": round(avg_next, 4),
                "avg_next_limit_count": round(avg_limit, 1),
                "win_rate": round(win_rate, 4),
            }

    if len(df_long) > 5 and len(df_short) > 5:
        diff = float(df_long["next_premium"].mean() - df_short["next_premium"].mean())
        _, p = stats.ttest_ind(
            df_long["next_premium"].values,
            df_short["next_premium"].values,
            equal_var=False,
        )
        stats_dict["long_short_diff"] = round(diff, 4)
        stats_dict["long_short_ttest_p"] = float(p)
        stats_dict["long_short_annual_return"] = round(diff * 242, 2)

    return stats_dict


def plot_premium_cycle(df: pd.DataFrame, output_dir: Path) -> list[str]:
    paths = []
    RC = {"冰点": "#2c3e50", "回暖": "#3498db", "发酵": "#e67e22",
          "高潮": "#e74c3c", "退潮": "#95a5a6"}

    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)

    ax = axes[0]
    ax.plot(df["date"], df["premium_mean"], color="black", lw=1, alpha=0.8)
    ax.fill_between(df["date"], (df["premium_mean"] - df["premium_std"]).clip(lower=-20),
                     (df["premium_mean"] + df["premium_std"]).clip(upper=20),
                     alpha=0.12, color="gray")
    ax.axhline(df["premium_mean"].mean(), color="red", lw=0.8, ls="--", alpha=0.5)
    ax.set_ylabel("溢价率 (%)")
    ax.set_title(f"情绪周期 V3: 溢价率时序 ({df['date'].iloc[0].date()} → {df['date'].iloc[-1].date()})")

    ax = axes[1]
    ax.bar(df["date"], df["premium_accel"],
           color=np.where(df["premium_accel"].fillna(0) >= 0, "#e74c3c", "#3498db"),
           width=1.0, alpha=0.6)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("溢价率加速度 (%)")

    ax = axes[2]
    roll_mean = df["limit_up_count"].rolling(20).mean()
    colors_lc = np.where(df["limit_up_count"] > roll_mean, "#e74c3c", "#3498db")
    ax.bar(df["date"], df["limit_up_count"], color=colors_lc, width=1.0, alpha=0.6)
    ax.set_ylabel("涨停家数")

    ax = axes[3]
    colors_regime = [RC.get(r, "#cccccc") for r in df["sentiment_regime"]]
    ax.scatter(df["date"], df["limit_up_count"], c=colors_regime, s=8, alpha=0.8, edgecolors="none")
    ax.set_ylabel("涨停家数")
    ax.set_xlabel("日期")
    for regime, color in RC.items():
        ax.scatter([], [], c=color, label=regime, s=20)
    ax.legend(loc="upper left", fontsize=9, ncol=5)

    plt.tight_layout()
    p = output_dir / "premium_cycle.png"
    fig.savefig(p, bbox_inches="tight", dpi=150)
    plt.close(fig)
    paths.append(str(p))

    # 交叉验证散点图
    if "true_premium_mean" in df.columns:
        fig, ax = plt.subplots(figsize=(6, 5))
        mask = df["true_premium_mean"].notna()
        if mask.sum() > 3:
            ax.scatter(df.loc[mask, "premium_mean"], df.loc[mask, "true_premium_mean"],
                       alpha=0.7, s=30)
            xmin = min(df.loc[mask, "premium_mean"].min(), df.loc[mask, "true_premium_mean"].min())
            xmax = max(df.loc[mask, "premium_mean"].max(), df.loc[mask, "true_premium_mean"].max())
            ax.plot([xmin, xmax], [xmin, xmax], "r--", alpha=0.5, lw=1)
        ax.set_xlabel("stock_daily 代理溢价率 (%)")
        ax.set_ylabel("limit_up_pool_enriched 真实溢价率 (%)")
        ax.set_title("代理 vs 真实溢价率 交叉验证")
        plt.tight_layout()
        p = output_dir / "cross_validation.png"
        fig.savefig(p, bbox_inches="tight", dpi=150)
        plt.close(fig)
        paths.append(str(p))

    # 状态转移矩阵
    prev = df["sentiment_regime"].shift(1)
    valid = prev.notna()
    if valid.sum() > 0:
        tm = pd.crosstab(prev[valid], df.loc[valid, "sentiment_regime"], normalize="index")
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(tm, annot=True, fmt=".2f", cmap="Blues", ax=ax,
                    xticklabels=True, yticklabels=True)
        ax.set_title("情绪状态转移矩阵")
        ax.set_ylabel("昨日状态")
        ax.set_xlabel("今日状态")
        plt.tight_layout()
        p = output_dir / "transition_matrix.png"
        fig.savefig(p, bbox_inches="tight", dpi=150)
        plt.close(fig)
        paths.append(str(p))

    # Lag auto-correlation
    lags = [1, 2, 3, 5, 10, 20]
    lag_corrs = [float(df["premium_mean"].corr(df["premium_mean"].shift(l))) for l in lags]
    fig, ax = plt.subplots(figsize=(6, 4))
    colors_bar = ["#e74c3c" if abs(c) > 0.2 else "#3498db" for c in lag_corrs]
    ax.bar([str(l) for l in lags], lag_corrs, color=colors_bar, alpha=0.7)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("滞后天数")
    ax.set_ylabel("自相关系数")
    ax.set_title("溢价率自相关衰减")
    plt.tight_layout()
    p = output_dir / "lag_autocorrelation.png"
    fig.savefig(p, bbox_inches="tight", dpi=150)
    plt.close(fig)
    paths.append(str(p))

    return paths


def main():
    print("=" * 60)
    print("情绪周期溢价率传导链 V3 综合验证实验")
    print("=" * 60)

    output_dir = OUTPUT
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    # 1. 加载数据
    print("\n[1/6] 加载 stock_daily 数据...")
    sd = load_stock_daily()
    enriched = load_enriched_previous_pool()

    # 2. 计算溢价率
    print("\n[2/6] 计算溢价率序列...")
    daily = compute_premium_rate(sd)
    enriched_daily = compute_enriched_premium(enriched)

    print(f"  {len(daily)} 交易日")
    print(f"  溢价率均值: {daily['premium_mean'].mean():.2f}%")
    print(f"  中位数: {daily['premium_median'].median():.2f}%")
    print(f"  标准差: {daily['premium_std'].mean():.2f}%")
    print(f"  正溢价率占比: {(daily['premium_mean']>0).mean():.1%}")
    print(f"  日均涨停数: {daily['limit_up_count'].mean():.0f}")

    # 3. 交叉验证
    print("\n[3/6] 交叉验证 (与 limit_up_pool_enriched)...")
    cv = cross_validate(daily, enriched_daily)
    if cv:
        print(f"  共同日期: {cv['common_dates']}")
        print(f"  代理 vs 真实 Pearson r: {cv['proxy_vs_true_pearson']:.4f} "
              f"(p={cv['proxy_vs_true_p']:.4f})")
        print(f"  代理溢价率均值: {cv['proxy_mean_proxy']:.2f}%")
        print(f"  真实溢价率均值: {cv['proxy_mean_true']:.2f}%")
    else:
        print("  无 enriched 数据, 跳过交叉验证")

    # 4. 假设检验
    print("\n[4/6] 假设检验...")
    results = test_hypotheses(daily)
    if results:
        for k, v in results.items():
            label = k
            r_val = v.get("pearson", 0)
            p_val = v.get("p", None)
            p_str = f" (p={p_val:.4f})" if p_val is not None else ""
            sig = "✅" if (p_val is not None and p_val < 0.05) else ""
            n = v.get("n", "")
            n_str = f" [n={n}]" if n else ""
            print(f"  {label:<35s}: r={r_val:.4f}{p_str}{n_str} {sig}")
    else:
        print("  ⚠  假设检验跳过")

    # 5. 情绪状态机 + walk-forward
    print("\n[5/6] 情绪状态机...")
    df_regime = classify_sentiment_regime(daily)
    print(f"  情绪状态分布:")
    for regime, count in df_regime["sentiment_regime"].value_counts().items():
        print(f"    {regime}: {count} 天 ({count/len(df_regime):.1%})")

    tm = transition_matrix(df_regime)
    if not tm.empty:
        print(f"  状态转移矩阵:")
        print(tm.to_string())

    print("\n  Walk-forward 验证...")
    wf = walk_forward_premium_signal(df_regime)
    for k, v in wf.items():
        if isinstance(v, dict):
            print(f"    {k}:")
            for kk, vv in v.items():
                print(f"      {kk}: {vv}")
        else:
            print(f"    {k}: {v}")

    # 合并 enriched 数据
    if not enriched_daily.empty:
        df_regime = df_regime.merge(
            enriched_daily, on="date", how="left"
        )

    # 6. 生成报告
    print("\n[6/6] 生成报告和图表...")
    chart_paths = plot_premium_cycle(df_regime, output_dir)
    for cp in chart_paths:
        print(f"  -> {cp}")

    duration = time.time() - start

    # 构建报告
    report_lines = [
        "# 情绪周期溢价率传导链 V3 - 综合验证报告",
        "",
        f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"> 运行耗时: {duration:.1f}s",
        f"> 数据范围: {sd['date'].min().date()} → {sd['date'].max().date()}",
        f"> 交易日数: {len(daily)}",
        "",
        "## 数据简介",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 溢价率均值 | {daily['premium_mean'].mean():.2f}% |",
        f"| 溢价率中位数 | {daily['premium_median'].median():.2f}% |",
        f"| 溢价率标准差 | {daily['premium_std'].mean():.2f}% |",
        f"| 正溢价率天数 | {(daily['premium_mean']>0).sum()}/{len(daily)} "
        f"({(daily['premium_mean']>0).mean():.1%}) |",
        f"| 日均涨停数 | {daily['limit_up_count'].mean():.0f} |",
        "",
    ]

    # 假设检验结果
    report_lines.append("## 假设检验结果\n")
    report_lines.append("| 假设 | 指标 | 相关系数 | p值 | 样本 | 结论 |")
    report_lines.append("|------|------|---------|-----|------|------|")
    hypothesis_descriptions = {
        "H1_prem_autocorr_lag1": "H1: 溢价率动量(lag1)",
        "H1_prem_to_next_winrate": "H1b: 溢价率→次日出方向",
        "H2_prem_to_limit_count": "H2: 情绪传导链",
        "H3_accel_to_next_prem": "H3: 加速度领先",
        "H4_limit_to_next_prem": "H4: 反向因果",
    }
    for k, v in results.items():
        if k.startswith("H"):
            name = hypothesis_descriptions.get(k, k)
            r_val = v.get("pearson", 0)
            p_val = v.get("p", None)
            p_str = f"{p_val:.4f}" if p_val is not None else "N/A"
            n = v.get("n", "")
            n_str = str(n) if n else "N/A"
            passed = (p_val is not None and p_val < 0.05)
            conclusion = "✅ 通过" if passed else ("❌ 未通过" if p_val is not None else "N/A")
            report_lines.append(f"| {name} | r={r_val:.4f} | {r_val:.4f} | {p_str} | {n_str} | {conclusion} |")

    report_lines.append("\n### 滞后期自相关\n")
    for k, v in results.items():
        if k.startswith("lag"):
            r_val = v.get("pearson", 0)
            label = k.replace("_", "(") + ")"
            report_lines.append(f"- **{label}**: r={r_val:.4f}")

    # 交叉验证
    report_lines.append("\n## 交叉验证\n")
    if cv:
        report_lines.append("| 指标 | 值 |")
        report_lines.append("|---|---|")
        report_lines.append(f"| 共同交易日 | {cv['common_dates']} |")
        report_lines.append(f"| 代理溢价率均值 | {cv['proxy_mean_proxy']:.2f}% |")
        report_lines.append(f"| 真实溢价率均值 | {cv['proxy_mean_true']:.2f}% |")
        report_lines.append(f"| Pearson r | {cv['proxy_vs_true_pearson']:.4f} "
                           f"(p={cv['proxy_vs_true_p']:.4f}) |")
        report_lines.append(f"| Spearman ρ | {cv['proxy_vs_true_spearman']:.4f} "
                           f"(p={cv['proxy_vs_true_spearman_p']:.4f}) |")
    else:
        report_lines.append("无 enriched 交叉验证数据。")

    # 情绪状态分布
    report_lines.append("\n## 情绪状态分布\n")
    report_lines.append("| 状态 | 天数 | 占比 |")
    report_lines.append("|---|---|---|")
    for regime, count in df_regime["sentiment_regime"].value_counts().items():
        report_lines.append(f"| {regime} | {count} | {count/len(df_regime):.1%} |")

    # Walk-forward
    report_lines.append("\n## Walk-forward 验证\n")
    for k, v in wf.items():
        if isinstance(v, dict):
            report_lines.append(f"\n### {k}")
            for kk, vv in v.items():
                report_lines.append(f"- {kk}: {vv}")
        else:
            report_lines.append(f"- {k}: {v}")

    # 图表
    report_lines.append("\n## 图表\n")
    for cp in chart_paths:
        fname = Path(cp).name
        report_lines.append(f"![{fname}]({fname})")

    report_lines += [
        "",
        "## 实验结构",
        "",
        "- `premium_cycle.png` — 溢价率时序 + 加速度 + 涨停家数 + 情绪状态",
        "- `cross_validation.png` — 代理 vs 真实溢价率交叉验证",
        "- `transition_matrix.png` — 情绪状态转移矩阵热力图",
        "- `lag_autocorrelation.png` — 溢价率自相关衰减图",
        "- `result.json` — 结构化结果（机器读）",
        "- `report.md` — 本报告（人读）",
    ]

    (output_dir / "report.md").write_text("\n".join(report_lines))

    # 写入 result.json
    result_json = {
        "status": "success",
        "duration_s": round(duration, 1),
        "trading_days": len(daily),
        "date_range": f"{sd['date'].min().date()} → {sd['date'].max().date()}",
        "premium_mean_mean": round(float(daily["premium_mean"].mean()), 4),
        "avg_limit_up_count": round(float(daily["limit_up_count"].mean()), 1),
        "positive_premium_ratio": round(float((daily["premium_mean"]>0).mean()), 4),
        "hypothesis_results": {k: v for k, v in results.items() if any(k.startswith(p) for p in ["H1", "H2", "H3", "H4"])},
        "walk_forward": wf,
    }
    (output_dir / "result.json").write_text(json.dumps(result_json, ensure_ascii=False, indent=2, default=str))
    print(f"  -> {output_dir / 'result.json'}")
    print(f"  -> {output_dir / 'report.md'}")

    print("\n" + "=" * 60)
    print(f"  ✅ 实验完成! 耗时 {duration:.1f}s")
    print(f"  📁 {output_dir}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())

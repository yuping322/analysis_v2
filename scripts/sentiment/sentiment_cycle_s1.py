"""
情绪周期 S1 验证实验：溢价率动量传导

核验：昨日涨停今表现（溢价率）是否具备可预测性，
      溢价率(t) → 溢价率(t+1) 是否构成传导链。

使用 cached stock_daily 和 limit_up_pool 数据，
无需 API 调用。
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ── 项目路径 ──
PROJ = Path(__file__).resolve().parent.parent.parent
OUTPUT = PROJ / "data_cache" / "temp" / "research"

# ── matplot 设置 ──
matplotlib.use("Agg")
sns.set_theme(style="whitegrid", font="Heiti TC", font_scale=0.9)
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 120})


def load_data() -> pd.DataFrame:
    """从缓存加载 stock_daily，兼容不同 schema（change_pct / pct_chg）"""
    con = duckdb.connect()
    sd = con.execute("""
        SELECT symbol, date, close,
               change_pct,
               turnover_rate, amount
        FROM read_parquet('data_cache/market_data/daily/stock_daily/*/data.parquet',
                          union_by_name=true)
        WHERE date >= '2026-01-01'
          AND change_pct IS NOT NULL
        ORDER BY date, symbol
    """).fetchdf()
    sd["date"] = pd.to_datetime(sd["date"])
    con.close()
    print(
        f"  stock_daily: {len(sd)} rows, dates {sd['date'].min().date()} -> {sd['date'].max().date()}"
    )
    return sd


def compute_premium_rate(sd: pd.DataFrame) -> pd.DataFrame:
    """计算每日溢价率

    溢价率 = 昨日涨停股今日的平均涨幅。
    """
    sd = sd.sort_values(["symbol", "date"], ignore_index=True)

    # 区分涨跌停板幅度
    UP_BARRIER_10CM = 9.5  # 主板 10% 涨跌停
    UP_BARRIER_20CM = 19.5  # 创业板/科创板 20% 涨跌停
    sd["is_limit_up"] = (
        (sd["change_pct"] >= UP_BARRIER_10CM)
        & ~sd["symbol"].str.startswith(("30", "68"))
    ) | (
        (sd["change_pct"] >= UP_BARRIER_20CM)
        & sd["symbol"].str.startswith(("30", "68"))
    )

    # 下一个交易日的 change_pct
    sd["change_pct_next"] = sd.groupby("symbol")["change_pct"].shift(-1)

    premium = sd[sd["is_limit_up"]].copy()
    premium = premium.dropna(subset=["change_pct_next"])

    daily_premium = (
        premium.groupby("date")
        .agg(
            premium_mean=("change_pct_next", "mean"),
            premium_median=("change_pct_next", "median"),
            premium_win_rate=("change_pct_next", lambda x: (x > 0).mean()),
            premium_std=("change_pct_next", "std"),
            limit_up_count=("is_limit_up", "count"),
        )
        .reset_index()
    )

    daily_premium["date"] = pd.to_datetime(daily_premium["date"])
    daily_premium = daily_premium.sort_values("date", ignore_index=True)
    daily_premium["premium_accel"] = daily_premium["premium_mean"].diff(1)
    daily_premium["premium_jerk"] = daily_premium["premium_accel"].diff(1)

    return daily_premium


def test_connectivity(daily: pd.DataFrame) -> dict:
    """检验溢价率传导链"""
    results = {}

    lag1 = daily["premium_mean"].corr(daily["premium_mean"].shift(1))
    results["lag1_autocorr(prem(t)->prem(t+1))"] = lag1

    accel_lead = daily["premium_accel"].corr(daily["premium_mean"].shift(-1))
    results["accel_lead(accel(t)->prem(t+1))"] = accel_lead

    prem_to_limit = daily["premium_mean"].corr(daily["limit_up_count"].shift(-1))
    results["prem(t)->limit_count(t+1)"] = prem_to_limit

    lag2 = daily["premium_mean"].corr(daily["premium_mean"].shift(2))
    results["lag2_autocorr"] = lag2

    limit_to_prem = daily["limit_up_count"].corr(daily["premium_mean"].shift(-1))
    results["limit_count(t)->prem(t+1)"] = limit_to_prem

    pos_ratio = (daily["premium_mean"].dropna() > 0).mean()
    results["positive_premium_ratio"] = pos_ratio

    return results


REGIME_LABELS = {0: "冰点", 1: "回暖", 2: "发酵", 3: "高潮", 4: "退潮"}


def classify_sentiment_regime(daily: pd.DataFrame) -> pd.DataFrame:
    """用溢价率 + 涨停家数序列划分情绪周期"""
    df = daily.copy().sort_values("date", ignore_index=True)

    premium_z = (df["premium_mean"] - df["premium_mean"].rolling(10).mean()) / df[
        "premium_mean"
    ].rolling(10).std()
    premium_z = premium_z.fillna(0)

    limit_z = (df["limit_up_count"] - df["limit_up_count"].rolling(10).mean()) / df[
        "limit_up_count"
    ].rolling(10).std()
    limit_z = limit_z.fillna(0)

    regime = pd.Series(index=df.index, dtype=int)
    prev_regime = 1
    for i in range(len(df)):
        pz = premium_z.iloc[i]
        lz = limit_z.iloc[i]
        if pz < -1.5 and lz < -1.0:
            r = 0
        elif pz > 1.5 or lz > 1.5:
            r = 3
        elif pz > 0.5 and lz > 0.5:
            r = 3
        elif pz > 0.0 and lz > 0.0:
            r = 2
        elif pz < -0.5 or lz < -0.5:
            r = 4
        else:
            r = 1
        if prev_regime == 0 and r >= 3:
            r = 1
        regime.iloc[i] = r
        prev_regime = r

    df["sentiment_regime"] = regime.map(REGIME_LABELS)
    return df


def plot_premium_cycle(df: pd.DataFrame, output_dir: Path) -> str:
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    RC = {
        "冰点": "#2c3e50",
        "回暖": "#3498db",
        "发酵": "#e67e22",
        "高潮": "#e74c3c",
        "退潮": "#95a5a6",
    }

    ax = axes[0]
    ax.plot(
        df["date"], df["premium_mean"], label="溢价率均值(%)", color="black", lw=1.5
    )
    ax.fill_between(
        df["date"],
        df["premium_mean"] - df["premium_std"],
        df["premium_mean"] + df["premium_std"],
        alpha=0.15,
        color="gray",
    )
    ax.axhline(0, color="red", lw=0.8, ls="--", alpha=0.5)
    ax.set_ylabel("溢价率 (%)")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("情绪周期 S1 实验: 溢价率时序", fontsize=13)

    ax = axes[1]
    colors = np.where(df["premium_accel"] >= 0, "#e74c3c", "#3498db")
    ax.bar(df["date"], df["premium_accel"], color=colors, width=0.8, alpha=0.7)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("加速度 (D%)")
    ax.set_title("溢价率加速度")

    ax = axes[2]
    for regime, color in RC.items():
        mask = df["sentiment_regime"] == regime
        ax.scatter(
            df.loc[mask, "date"],
            df.loc[mask, "limit_up_count"],
            c=color,
            label=regime,
            s=30,
            alpha=0.8,
            edgecolors="none",
        )
    ax.set_ylabel("涨停家数")
    ax.set_xlabel("日期")
    ax.legend(loc="upper left", fontsize=9, title="情绪状态")

    plt.tight_layout()
    path = output_dir / "premium_rate_cycle.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return str(path)


def plot_connectivity(results: dict, output_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(6, 4))
    names = list(results.keys())
    values = list(results.values())
    colors = ["#27ae60" if v > 0 else "#e74c3c" for v in values]
    bars = ax.barh(names, values, color=colors, alpha=0.7, height=0.6)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("相关系数")
    ax.set_title("溢价率连通链检验")
    for bar, v in zip(bars, values, strict=False):
        ax.text(
            bar.get_width() + 0.01 if v > 0 else bar.get_width() - 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.3f}",
            va="center",
            fontsize=9,
        )
    plt.tight_layout()
    path = output_dir / "connectivity_matrix.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return str(path)


def main():
    print("=" * 60)
    print("情绪周期 S1 验证实验: 溢价率动量传导")
    print("=" * 60)

    output_dir = OUTPUT / "s1_premium_cycle"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n[1/5] 加载数据...")
    sd = load_data()

    print("\n[2/5] 计算溢价率序列...")
    daily_p = compute_premium_rate(sd)
    print(f"  {len(daily_p)} 交易日")
    print(f"  溢价率均值: {daily_p['premium_mean'].mean():.2f}%")
    print(f"  正溢价率天数占比: {(daily_p['premium_mean'] > 0).mean():.1%}")

    print("\n[3/5] 连通链检验...")
    results = test_connectivity(daily_p)
    for k, v in results.items():
        print(f"  {k}: {v:.4f}")

    print("\n[4/5] 情绪周期状态分类...")
    df = classify_sentiment_regime(daily_p)
    for regime, count in df["sentiment_regime"].value_counts().items():
        print(f"  {regime}: {count} 天 ({count / len(df):.1%})")

    print("\n[5/5] 生成图表...")
    p1 = plot_premium_cycle(df, output_dir)
    p2 = plot_connectivity(results, output_dir)
    print(f"  -> {p1}")
    print(f"  -> {p2}")

    report = output_dir / "report.md"
    lines = [
        "# S1 溢价率动量传导 - 实验报告",
        "",
        f"**数据范围**: {sd['date'].min().date()} -> {sd['date'].max().date()}",
        f"**交易日数**: {len(daily_p)}",
        "",
        "## 溢价率统计",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 溢价率均值 | {daily_p['premium_mean'].mean():.2f}% |",
        f"| 溢价率中位数 | {daily_p['premium_median'].median():.2f}% |",
        f"| 溢价率标准差 | {daily_p['premium_std'].mean():.2f}% |",
        f"| 正溢价率天数 | {(daily_p['premium_mean'] > 0).sum()}/{len(daily_p)} ({(daily_p['premium_mean'] > 0).mean():.1%}) |",
        f"| 日均涨停数 | {daily_p['limit_up_count'].mean():.0f} |",
        "",
        "## 连通链检验",
        "",
    ]
    for k, v in results.items():
        lines.append(f"- **{k}**: {v:.4f}")
    lines += [
        "",
        "## 情绪周期分布",
        "",
    ]
    for regime, count in df["sentiment_regime"].value_counts().items():
        lines.append(f"- **{regime}**: {count} 天 ({count / len(df):.1%})")
    lines += [
        "",
        "## 图表",
        "",
        "![溢价率周期](premium_rate_cycle.png)",
        "",
        "![连通链](connectivity_matrix.png)",
        "",
    ]
    report.write_text("\n".join(lines))
    print(f"  -> {report}")

    print("\n" + "=" * 60)
    print("实验完成!")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())

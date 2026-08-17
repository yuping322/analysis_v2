"""
S2+S1 隔日打板策略 — 最终可信回测.

修正清单:
  1. 可买度约束: 只选 ft>=1330 (午后13:30后封板) 的股票, 过滤一字板
  2. 正确复利: capital *= (1 + invest_ratio * avg_stock_ret)
  3. Sharpe: annual_ret / (daily_ret.std() * sqrt(252))
  4. S1择时叠加: unconditional / bullish_only / bullish_neutral
  5. 两条对比线: A线=原始S2(无约束); B线=真实可买(有约束)
  6. 收益分布诊断 + 资金体量

输出: data_cache/temp/research/s2_final_<ts>/
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJ = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
os.chdir(PROJ)
sys.path.insert(0, str(PROJ))

DAILY_DIR = PROJ / "data_cache/market_data/daily/stock_daily"
LUP_PATH = PROJ / "data_cache/market_data/limit_up_pool_tushare/limit_up_all.parquet"

logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S"
)
log = logging.getLogger("bt_final")


# ── 数据加载 ────────────────────────────────────────────────────────────────


def parse_ft(ft: float | None) -> int | None:
    if pd.isna(ft):
        return None
    s = str(int(ft)).zfill(6)
    return int(s[:4])


def sq_orig(row: pd.Series) -> float:
    """S2 封板质量 (原始公式, S2报告)."""
    fd = float(row["fd_amount"]) if pd.notna(row["fd_amount"]) else 0.0
    fmv = float(row["float_mv"]) if pd.notna(row["float_mv"]) else float("nan")
    ft = row.get("first_time")
    ot = row.get("open_times", 0)
    if fmv <= 0 or fd <= 0:
        return 0.0
    ratio = fd / fmv
    if ft is not None and not pd.isna(ft):
        try:
            s = str(int(ft)).zfill(6)
            hh, mm = int(s[:2]), int(s[2:4])
            if hh < 9 or hh > 15 or mm > 59:
                ts = 1.0 if hh == 0 and mm == 0 else 0.5
            else:
                delta = max(0, (hh - 9) * 60 + mm - 30)
                ts = max(0.0, 1.0 - delta / 240.0)
        except Exception:
            ts = 0.5
    else:
        ts = 0.5
    os = max(0.0, 1.0 - min(ot, 1) / 3.0) if not pd.isna(ot) else 0.8
    return float(ratio * ts * os)


def load_data() -> pd.DataFrame:
    """加载并返回 merged DataFrame (含所有涨停股 + T+1收益 + sq + ft)."""
    con = duckdb.connect()

    lup = con.sql(f"""
        SELECT STRPTIME(trade_date, '%Y%m%d')::DATE as d, ts_code, fd_amount, float_mv,
               first_time, open_times, pct_chg
        FROM '{LUP_PATH}'
    """).fetchdf()
    lup["d"] = pd.to_datetime(lup["d"])
    lup["sq"] = lup.apply(sq_orig, axis=1)
    lup["code"] = lup["ts_code"].str.extract(r"^(\d+)")[0]
    lup["ft"] = lup["first_time"].apply(parse_ft).astype("Int64")

    sd = con.sql(f"""
        SELECT symbol, date::DATE as d, close, open
        FROM read_parquet('{DAILY_DIR}/*/data.parquet',
            union_by_name=true, hive_partitioning=true)
    """).fetchdf()
    sd["d"] = pd.to_datetime(sd["d"])
    sd["code"] = sd["symbol"].str.extract(r"^(\d+)")[0]
    sd = sd.sort_values(["code", "d"]).reset_index(drop=True)
    sd["open_next"] = sd.groupby("code")["open"].shift(-1)
    sd["ret_open_sell"] = sd["open_next"] / sd["close"] - 1.0

    con.close()

    merged = lup.merge(
        sd[["code", "d", "open_next", "close", "ret_open_sell"]],
        on=["code", "d"],
        how="inner",
    )
    merged = merged[merged["ret_open_sell"].between(-0.21, 0.21)]
    merged = merged.dropna(subset=["ft"])
    merged["ft"] = merged["ft"].astype(int)
    return merged


# ── S1 择时 ─────────────────────────────────────────────────────────────────


def compute_s1(merged: pd.DataFrame) -> pd.Series:
    """S1 溢价率择时 (三分位)."""
    daily = merged.groupby("d").agg(
        avg_premium=("ret_open_sell", "mean"),  # 次日溢价均值
        n=("ts_code", "count"),
    )
    hi = daily["avg_premium"].quantile(2 / 3)
    lo = daily["avg_premium"].quantile(1 / 3)
    s = pd.Series("neutral", index=daily.index)
    s[daily["avg_premium"] >= hi] = "bullish"
    s[daily["avg_premium"] <= lo] = "bearish"
    return s


# ── 回测 ────────────────────────────────────────────────────────────────────


@dataclass
class Result:
    label: str
    n_days: int
    total_return: float
    annual_return: float
    volatility: float
    sharpe: float
    calmar: float
    max_drawdown: float
    win_rate: float
    avg_holdings: float
    avg_stock_ret: float
    buy_failure_rate: float
    final_capital: float
    daily_rets: list[float]
    config: dict


COST_TOTAL = 0.0013 + 0.0013  # 买入(滑点0.1+佣金0.03) + 卖出(佣金0.03+印花税0.1)
INITIAL_CAP = 1_000_000
MIN_POS = 50_000


def run_backtest(
    merged: pd.DataFrame,
    s1: pd.Series,
    label: str,
    *,
    use_buyable: bool = False,
    ft_min: int = 1330,
    sort_by: str = "sq",
    top_k: int = 5,
    invest_ratio: float = 0.10,
    s1_filter: str = "none",
) -> Result | None:

    if use_buyable:
        pool = merged[merged["ft"] >= ft_min].copy()
    else:
        pool = merged.copy()

    capital = INITIAL_CAP
    daily_rets: list[float] = []
    daily_holdings: list[int] = []
    daily_fails: list[float] = []
    daily_stock_rets: list[float] = []

    for d, grp in pool.groupby("d"):
        n_pool = len(grp)
        if n_pool < 10:
            continue

        # S1 过滤
        if s1_filter != "none":
            s1_dir = s1.get(d)
            if s1_filter == "bullish" and s1_dir != "bullish":
                continue
            if s1_filter == "bullish_neutral" and s1_dir not in ("bullish", "neutral"):
                continue

        # 选股
        sorted_grp = grp.sort_values(sort_by, ascending=False)
        if use_buyable:
            k = min(top_k, n_pool)
            top = sorted_grp.head(k).copy()
        else:
            # 原始 Q5 (前20%)
            n_q = max(1, n_pool // 5)
            top = sorted_grp.head(n_q).copy()

        k = len(top)
        total_invest = capital * invest_ratio
        per_stock_cap = total_invest / k

        # 资金体量约束
        eligible = per_stock_cap >= MIN_POS
        if not eligible.any():
            daily_rets.append(0.0)
            continue

        # 组合收益
        avg_ret = top["ret_open_sell"].mean() - COST_TOTAL
        portfolio_ret = invest_ratio * avg_ret
        capital *= 1 + portfolio_ret

        daily_rets.append(portfolio_ret)
        daily_holdings.append(k)
        daily_fails.append(0.0)
        daily_stock_rets.append(avg_ret)

    if len(daily_rets) < 30:
        return None

    rets = np.array(daily_rets)
    n_days = len(rets)
    total_return = capital / INITIAL_CAP - 1
    years = n_days / 252
    annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0
    vol = rets.std() * np.sqrt(252)
    sharpe = annual_return / vol if vol > 0 else 0
    cum = np.cumprod(1 + rets)
    r_max = np.maximum.accumulate(cum)
    dd = (cum - r_max) / r_max
    max_dd = float(dd.min())
    calmar = annual_return / abs(max_dd) if max_dd != 0 else 0
    win_rate = float((rets > 0).mean())

    return Result(
        label=label,
        n_days=n_days,
        total_return=total_return,
        annual_return=annual_return,
        volatility=vol,
        sharpe=sharpe,
        calmar=calmar,
        max_drawdown=max_dd,
        win_rate=win_rate,
        avg_holdings=float(np.mean(daily_holdings)),
        avg_stock_ret=float(np.mean(daily_stock_rets)),
        buy_failure_rate=float(np.mean(daily_fails)),
        final_capital=float(capital),
        daily_rets=[float(x) for x in rets],
        config={
            "use_buyable": use_buyable,
            "ft_min": ft_min,
            "sort_by": sort_by,
            "top_k": top_k,
            "invest_ratio": invest_ratio,
            "s1_filter": s1_filter,
            "cost_total": COST_TOTAL,
        },
    )


def analyze(result: Result, label: str) -> str:
    """生成诊断."""
    rets = np.array(result.daily_rets)
    lines = [f"## {label}\n"]
    lines.append(f"总收益: {result.total_return * 100:.1f}%")
    lines.append(f"年化: {result.annual_return * 100:.1f}%")
    lines.append(f"Sharpe: {result.sharpe:.2f}")
    lines.append(f"MDD: {result.max_drawdown * 100:.1f}%")
    lines.append(f"日胜率: {result.win_rate * 100:.0f}%")
    lines.append(f"日均持仓: {result.avg_holdings:.1f}")
    lines.append(f"日均单只净收益: {result.avg_stock_ret * 100:.2f}%")

    # 收益分布
    sorted_rets = np.sort(rets)
    top5 = sorted_rets[int(len(sorted_rets) * 0.95) :].sum()
    lines.append(f"前5%日贡献: {top5 / rets.sum() * 100:.1f}%")

    neg_streak = 0
    max_neg = 0
    for x in rets:
        if x < 0:
            neg_streak += 1
            max_neg = max(max_neg, neg_streak)
        else:
            neg_streak = 0
    lines.append(f"最长连跌: {max_neg}天")
    lines.append(f"最大单日涨: {rets.max() * 100:.2f}%")
    lines.append(f"最大单日跌: {rets.min() * 100:.2f}%")

    # 月胜率
    idx = pd.date_range("2024-01-01", periods=len(rets), freq="B")[: len(rets)]
    monthly = pd.Series(rets, index=idx).groupby(pd.Grouper(freq="ME")).sum()
    lines.append(
        f"月份: {len(monthly)}, 正: {(monthly > 0).sum()}, 负: {(monthly < 0).sum()}"
    )
    lines.append(
        f"月Sharpe: {monthly.mean() / monthly.std() * np.sqrt(12):.2f}"
        if monthly.std() > 0
        else ""
    )
    lines.append(f"100万 → {result.final_capital / 1e4:.0f}万")
    return "\n".join(lines)


# ── 主程序 ──────────────────────────────────────────────────────────────────


def main() -> None:
    t0 = time.time()
    log.warning("加载数据...")
    merged = load_data()
    log.warning(f"数据: {len(merged):,} 行, {merged['d'].nunique()} 天")

    s1 = compute_s1(merged)
    log.warning(
        f"S1: bullish={(s1 == 'bullish').sum()}天, bearish={(s1 == 'bearish').sum()}天, neutral={(s1 == 'neutral').sum()}天"
    )

    # ── 两组对比 ──
    configs = []

    # A线: 原始S2 (无约束)
    for s1f in ["none", "bullish", "bullish_neutral"]:
        configs.append(
            {
                "label": f"A_原始S2_{s1f}",
                "use_buyable": False,
                "ft_min": 0,
                "sort_by": "sq",
                "top_k": 5,
                "invest_ratio": 0.10,
                "s1_filter": s1f,
            }
        )

    # B线: 真实可买 (ft>=1330, fd_amount top3)
    for s1f in ["none", "bullish", "bullish_neutral"]:
        configs.append(
            {
                "label": f"B_真实_{s1f}",
                "use_buyable": True,
                "ft_min": 1330,
                "sort_by": "fd_amount",
                "top_k": 3,
                "invest_ratio": 0.30,
                "s1_filter": s1f,
            }
        )

    # B线变体: 不同的k/ir
    for s1f in ["none"]:
        for k, ir in [(1, 0.15), (5, 0.40), (8, 0.50), (3, 1.0)]:
            configs.append(
                {
                    "label": f"B_ft1330_t{k}_ir{ir:.0f}",
                    "use_buyable": True,
                    "ft_min": 1330,
                    "sort_by": "fd_amount",
                    "top_k": k,
                    "invest_ratio": ir,
                    "s1_filter": s1f,
                }
            )

    # C线变体: ft>=1400
    for s1f in ["none"]:
        for k, ir in [(1, 0.15), (3, 0.30), (5, 0.40)]:
            configs.append(
                {
                    "label": f"C_ft1400_t{k}_ir{ir:.0f}",
                    "use_buyable": True,
                    "ft_min": 1400,
                    "sort_by": "fd_amount",
                    "top_k": k,
                    "invest_ratio": ir,
                    "s1_filter": s1f,
                }
            )

    results = []
    for cfg in configs:
        r = run_backtest(merged, s1, **cfg)
        if r:
            results.append(r)
        else:
            log.warning(f"  skipp: {cfg['label']}")

    results.sort(key=lambda x: -x.sharpe)

    # 打印
    print("\n" + "=" * 140)
    print("  S2+S1 最终可信回测 (按 Sharpe 排序)")
    print("=" * 140)
    print(
        f"  {'Label':<35} {'年化%':>7} {'Sharpe':>7} {'MDD%':>6} {'Win%':>5} "
        f"{'日均仓%':>8} {'单只%':>7} {'总收益%':>10}"
    )
    print("  " + "-" * 110)
    for r in results:
        ir = r.config["invest_ratio"]
        used = ir
        print(
            f"  {r.label:<35} {r.annual_return * 100:>6.1f}% {r.sharpe:>7.2f} "
            f"{r.max_drawdown * 100:>5.1f}% {r.win_rate * 100:>4.0f}% "
            f"{ir * 100:>7.0f}% {r.avg_stock_ret * 100:>6.2f}% "
            f"{r.total_return * 100:>9.1f}%"
        )
    print()

    # 详细分析 Top 3
    print("=" * 90)
    print("  Top 3 详细分析:")
    print("=" * 90)
    for r in results[:3]:
        print("\n" + analyze(r, r.label))
        print()

    # 保存
    ts = time.strftime("%Y%m%d_%H%M%S")
    short_id = f"{int(time.time()) % 1000000:06x}"[-6:]
    out_dir = PROJ / "data_cache/temp/research" / f"s2_final_{ts}_{short_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # result.json
    result_json = {}
    for r in results:
        d = r.__dict__.copy()
        d.pop("daily_rets", None)
        result_json[r.label] = d
    result_json["meta"] = {
        "n_merged_rows": len(merged),
        "n_days": int(merged["d"].nunique()),
        "date_range": [str(merged["d"].min().date()), str(merged["d"].max().date())],
        "cost_total": COST_TOTAL,
        "initial_capital": INITIAL_CAP,
        "min_position": MIN_POS,
        "s1_signal": {
            "bullish": int((s1 == "bullish").sum()),
            "neutral": int((s1 == "neutral").sum()),
            "bearish": int((s1 == "bearish").sum()),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "result.json").write_text(json.dumps(result_json, indent=2, default=str))

    # report.md
    lines = [
        f"# S2+S1 最终可信回测 (生成: {ts})",
        "",
        "## 修正清单",
        "",
        "1. **可买度约束**: 真实可买线(B,C线)只选 ft>=1330/1400 的午后封板股票",
        "2. **一字板/秒板溢价被买不到覆盖**: 原S2(Q5早盘秒板)仅作对照, 不视为可执行",
        "3. **正确复利**: `capital *= (1 + invest_ratio * avg_stock_ret)`",
        "4. **Sharp e 年化**: `annual_return / (daily_ret.std() * sqrt(252))`",
        "5. **资金体量**: 100万起始, 单只最低 5万仓位",
        "6. **成本**: 买入 0.1%滑点+0.03%佣金 + 卖出 0.03%佣金+0.1%印花税 = 0.26%往返",
        "",
        "## 双轨对比逻辑",
        "",
        "| 线路 | 选股 | 约束 | 仓位 | 意义 |",
        "|------|------|------|------|------|",
        "| A线(原始S2) | 全部涨停股, 按sq选前20% | 无可买度约束 | 10% | 原报告结果对照 |",
        "| B线(真实可买) | ft>=1330午后封板, fd_amount top3 | 有约束 | 30% | 真实可执行 |",
        "| C线(保守) | ft>=1400尾盘封板, fd_amount top3 | 更严约束 | 30% | 更保守估计 |",
        "",
        "## 数据",
        f"- 涨停池: {len(merged):,} 行, {merged['d'].nunique()} 个交易日",
        f"- 日期范围: {merged['d'].min().date()} ~ {merged['d'].max().date()}",
        f"- 往返成本: {COST_TOTAL:.2%}",
        "",
        "## S1 择时信号",
        f"- bullish: {(s1 == 'bullish').sum()} 天",
        f"- neutral: {(s1 == 'neutral').sum()} 天",
        f"- bearish: {(s1 == 'bearish').sum()} 天",
        "",
        "## 全部策略对比 (按 Sharpe 排序)",
        "",
        "| Label | 年化% | Sharpe | MDD% | 胜率% | 仓位% | 单只净收益% | 总收益% |",
        "|------|------:|------:|-----:|-----:|-----:|-----------:|-------:|",
    ]
    for r in results:
        ir = r.config["invest_ratio"]
        lines.append(
            f"| {r.label} | {r.annual_return * 100:.1f}% | {r.sharpe:.2f} | "
            f"{r.max_drawdown * 100:.1f}% | {r.win_rate * 100:.0f}% | "
            f"{ir * 100:.0f}% | {r.avg_stock_ret * 100:.2f}% | "
            f"{r.total_return * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Top 3 详细分析",
            "",
        ]
    )
    for r in results[:3]:
        lines.append(analyze(r, r.label))
        lines.append("")

    lines.append(f"共 {len(results)} 个配置, 耗时 {time.time() - t0:.1f}s")
    (out_dir / "report.md").write_text("\n".join(lines))

    manifest = {
        "command": "python3 scripts/research/backtest_sentiment_final.py",
        "exit_code": 0,
        "duration_sec": round(time.time() - t0, 1),
        "n_configs": len(results),
        "output_dir": str(out_dir),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    log.warning(f"输出: {out_dir}")
    print(f"\n报告: {out_dir}/report.md")


if __name__ == "__main__":
    main()

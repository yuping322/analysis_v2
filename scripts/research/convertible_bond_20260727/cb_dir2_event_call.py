"""方向2 — 事件驱动：强赎（call）信号。

cb_call 有 1888 条强赎记录。已知规律：强赎公告后 5-10 日内
正股可能因 "赎回预期" 拉涨，转债跟涨。

策略：call 公告日 → 做多近call_ann_date 的转债 → 持有 20 日。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import ROOT, RunContext, setup_logging

CB_CACHE_DIR = (
    ROOT / "data_cache" / "temp" / "research" / "convertible_bond_20260727" / "cb_cache"
)


def _load_cached(table: str) -> pd.DataFrame | None:
    fpath = CB_CACHE_DIR / f"{table}.parquet"
    if fpath.exists():
        return pd.read_parquet(fpath)
    return None


def analyze_call_events(
    daily: pd.DataFrame, terms: pd.DataFrame, hold_days: int = 20
) -> dict:
    """计算 call 公告前/后 hold_days 的涨幅。"""
    terms = terms.copy()
    terms["ann_date"] = pd.to_datetime(terms.get("ann_date"), errors="coerce")
    terms["call_type"] = terms.get("event_type", terms.get("call_type"))
    terms = terms[terms["ann_date"].notna()]
    if terms.empty:
        return {"error": "no call events with ann_date"}

    daily = daily.copy()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    records = []
    for _, row in terms.iterrows():
        ts_code = row.get("ts_code", "")
        ann_dt = row["ann_date"]
        if not ts_code or pd.isna(ann_dt):
            continue

        bond = daily[daily["ts_code"] == ts_code].sort_values("trade_date")
        if bond.empty:
            continue

        bond = bond.set_index("trade_date")
        pre_mask = (bond.index >= ann_dt - pd.Timedelta(days=hold_days)) & (
            bond.index < ann_dt
        )
        post_mask = (bond.index >= ann_dt) & (
            bond.index <= ann_dt + pd.Timedelta(days=hold_days)
        )

        pre = bond.loc[pre_mask, "close"].dropna()
        post = bond.loc[post_mask, "close"].dropna()
        if len(pre) < 2 or len(post) < 2:
            continue

        pre_ret = pre.iloc[-1] / pre.iloc[0] - 1
        post_ret = post.iloc[-1] / post.iloc[0] - 1

        records.append(
            {
                "ts_code": ts_code,
                "call_type": row.get("call_type"),
                "ann_date": ann_dt.strftime("%Y-%m-%d"),
                "pre_ret": float(pre_ret),
                "post_ret": float(post_ret),
                "call_price": float(row.get("call_price", 0))
                if pd.notna(row.get("call_price"))
                else 0,
            }
        )

    if not records:
        return {"error": "no valid events"}

    df = pd.DataFrame(records)
    stats = {
        "n_events": len(df),
        "by_type": {},
        "overall": {
            "pre_ret_mean": float(df["pre_ret"].mean()),
            "pre_ret_median": float(df["pre_ret"].median()),
            "post_ret_mean": float(df["post_ret"].mean()),
            "post_ret_median": float(df["post_ret"].median()),
            "post_ret_hit_rate": float((df["post_ret"] > 0).mean()),
            "post_ret_p25": float(df["post_ret"].quantile(0.25)),
            "post_ret_p75": float(df["post_ret"].quantile(0.75)),
        },
    }

    for t in df["call_type"].unique():
        sub = df[df["call_type"] == t]
        stats["by_type"][str(t)] = {
            "n": len(sub),
            "post_ret_mean": float(sub["post_ret"].mean()),
            "post_ret_median": float(sub["post_ret"].median()),
            "hit_rate": float((sub["post_ret"] > 0).mean()),
        }

    return stats


def event_strategy_backtest(
    daily: pd.DataFrame, terms: pd.DataFrame, hold_days: int = 10
) -> dict:
    """做多 call 公告后的所有债券（等权），持有 hold_days。"""
    terms = terms.copy()
    terms["ann_date"] = pd.to_datetime(terms.get("ann_date"), errors="coerce")
    terms = terms[terms["ann_date"].notna()]

    daily = daily.copy()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    # 按 ann_date 排序，每天一个组合（等权）
    portfolio_returns = []
    for ann_dt in terms["ann_date"].unique():
        if pd.isna(ann_dt):
            continue
        # 取公告当日持仓债券（仅含 daily 数据的）
        codes_in_window = (
            terms[terms["ann_date"] == ann_dt]["ts_code"].dropna().tolist()
        )
        valid_codes = [c for c in codes_in_window if c in daily["ts_code"].unique()]
        if not valid_codes:
            continue

        # 计算 hold_days 内收益
        bond = daily[daily["ts_code"].isin(valid_codes)].copy()
        if bond.empty:
            continue
        bond = bond.pivot_table(
            index="trade_date", columns="ts_code", values="close", aggfunc="first"
        )
        window_mask = (bond.index > ann_dt) & (
            bond.index <= ann_dt + pd.Timedelta(days=hold_days)
        )
        window = bond.loc[window_mask]
        if window.shape[0] < 2:
            continue
        ret = (
            float(window.iloc[-1].dropna().iloc[0])
            / float(window.iloc[0].dropna().iloc[0])
            - 1
        )
        portfolio_returns.append(
            {"ann_date": ann_dt, "n_bonds": len(valid_codes), "ret": float(ret)}
        )

    if not portfolio_returns:
        return {"error": "no events"}

    pdf = pd.DataFrame(portfolio_returns)
    return {
        "n_events": len(pdf),
        "avg_ret_per_event": float(pdf["ret"].mean()),
        "median_ret": float(pdf["ret"].median()),
        "hit_rate": float((pdf["ret"] > 0).mean()),
        "p25": float(pdf["ret"].quantile(0.25)),
        "p75": float(pdf["ret"].quantile(0.75)),
        "std": float(pdf["ret"].std()),
        "events": pdf.head(20).to_dict("records"),
    }


def main() -> int:
    run = RunContext.create("research", "cb_event_call")
    logger = setup_logging("cb_event", run.log_path)
    logger.info("方向2: 事件驱动 - 强赎信号")

    start = "2020-01-01"
    end = "2026-06-30"

    daily = _load_cached("convert_bond_daily")
    terms = _load_cached("convert_bond_terms")

    if daily is None or daily.empty or terms is None or terms.empty:
        logger.error("data missing")
        run.finish(1)
        return 1

    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    # 分析
    event_stats = analyze_call_events(daily, terms, hold_days=20)
    strategy_stats_10d = event_strategy_backtest(daily, terms, hold_days=10)
    strategy_stats_20d = event_strategy_backtest(daily, terms, hold_days=20)

    # Kill criteria: hold_rate(post_ret>0) > 0.55 AND mean_ret > 0.02
    hit_rate = strategy_stats_10d.get("hit_rate", 0)
    avg_ret = strategy_stats_10d.get("avg_ret_per_event", 0)
    kill_pass = hit_rate > 0.55 and avg_ret > 0.02

    payload = {
        "phase": "dir2_event",
        "kill_pass": kill_pass,
        "event_analysis": event_stats,
        "strategy_10d": strategy_stats_10d,
        "strategy_20d": strategy_stats_20d,
        "start": start,
        "end": end,
    }
    run.write_result_json(payload)

    md = [
        "# 方向2 — 事件驱动：强赎信号",
        "",
        f"## Kill: {'PASS' if kill_pass else 'FAIL'}",
        "",
        "### 事件统计 (20 日窗口)",
        "",
    ]
    if "overall" in event_stats:
        s = event_stats["overall"]
        md += [
            f"- 事件数: {event_stats.get('n_events', 0)}",
            f"- 前 20 日均价: {s.get('pre_ret_mean', 0):.4f}",
            f"- 后 20 日均价: {s.get('post_ret_mean', 0):.4f}",
            f"- 后 20 日命中 (收益>0): {s.get('post_ret_hit_rate', 0):.1%}",
            "",
            "**按事件类型**:",
        ]
        for t, stats in event_stats.get("by_type", {}).items():
            md.append(
                f"- {t}: n={stats.get('n', 0)}, 均值={stats.get('post_ret_mean', 0):.4f}, hit={stats.get('hit_rate', 0):.1%}"
            )
        md.append("")
    md += [
        "### 策略回测 (10 日持有)",
        f"- 事件数: {strategy_stats_10d.get('n_events', 0)}",
        f"- 平均收益/事件: {strategy_stats_10d.get('avg_ret_per_event', 0):.4f}",
        f"- 命中率: {strategy_stats_10d.get('hit_rate', 0):.1%}",
        f"- std: {strategy_stats_10d.get('std', 0):.4f}",
        "",
    ]
    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

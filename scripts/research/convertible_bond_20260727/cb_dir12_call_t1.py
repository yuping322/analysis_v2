"""方向 12 — 优化方向 2（强赎）: t+1 框架 + 按事件类型分层 + 扩样本。

策略：call 公告 T-0（收盘） → T+1 开盘建仓 → 持有 10/20 日
区分 "到赎" (第一次达到触发价) vs "强赎" (正式公告强赎)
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


def event_strategy_t1(
    daily: pd.DataFrame, terms: pd.DataFrame, hold_days: int = 10
) -> dict:
    """t+1 建仓：在公告次日买入，持有 hold_days。"""
    terms = terms.copy()
    terms["ann_date"] = pd.to_datetime(terms.get("ann_date"), errors="coerce")
    terms["event_type"] = terms.get("event_type", terms.get("call_type", "unknown"))
    terms = terms[terms["ann_date"].notna()].sort_values("ann_date")

    daily = daily.copy()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])
    daily_by_code = {
        c: df.set_index("trade_date").sort_index() for c, df in daily.groupby("ts_code")
    }

    records = []
    for _, row in terms.iterrows():
        ts_code = row.get("ts_code", "")
        ann_dt = row["ann_date"]
        etype = row.get("event_type", "unknown")

        if not ts_code or ts_code not in daily_by_code:
            continue
        bond = daily_by_code[ts_code]
        if bond.empty:
            continue

        # t+1 建仓
        future = bond[bond.index > ann_dt]
        if len(future) < hold_days + 1:
            continue

        entry_date = future.index[0]
        entry_price = float(future.iloc[0]["close"])
        exit_idx = min(hold_days, len(future) - 1)
        exit_price = float(future.iloc[exit_idx]["close"])
        exit_date = future.index[exit_idx]
        ret = exit_price / entry_price - 1

        records.append(
            {
                "ts_code": ts_code,
                "event_type": str(etype),
                "ann_date": ann_dt.strftime("%Y-%m-%d"),
                "entry_date": entry_date.strftime("%Y-%m-%d"),
                "exit_date": exit_date.strftime("%Y-%m-%d"),
                "entry_price": entry_price,
                "exit_price": exit_price,
                "ret": ret,
                "hold_days": (exit_date - entry_date).days,
            }
        )

    if not records:
        return {"error": "no valid events"}

    df = pd.DataFrame(records)
    summary = {
        "n_events": len(df),
        "n_by_type": {},
        "overall": {
            "avg_ret": float(df["ret"].mean()),
            "median_ret": float(df["ret"].median()),
            "hit_rate": float((df["ret"] > 0).mean()),
            "p25": float(df["ret"].quantile(0.25)),
            "p75": float(df["ret"].quantile(0.75)),
            "std": float(df["ret"].std()),
        },
    }
    for t in df["event_type"].unique():
        sub = df[df["event_type"] == t]
        summary["n_by_type"][t] = {
            "n": len(sub),
            "avg_ret": float(sub["ret"].mean()),
            "hit_rate": float((sub["ret"] > 0).mean()),
        }

    return summary


def main() -> int:
    run = RunContext.create("research", "cb_dir12_call_t1")
    logger = setup_logging("cb_call2", run.log_path)
    logger.info("方向12: 强赎事件 (t+1 框架)")

    daily = _load_cached("convert_bond_daily")
    terms = _load_cached("convert_bond_terms")

    if daily is None or terms is None:
        logger.error("data missing")
        run.finish(1)
        return 1

    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    # 多持有期测试
    results = {}
    for hold in [5, 10, 20]:
        stats = event_strategy_t1(daily, terms, hold_days=hold)
        results[f"hold_{hold}d"] = stats

    # Kill criteria: any hold period with hit_rate > 0.55 AND avg_ret > 0.02
    kill_pass = False
    best_by_hold = {}
    for key, stats in results.items():
        if "hit_rate" not in stats:
            continue
        best_by_hold[key] = stats
        hr = stats["hit_rate"]
        avg = stats["overall"]["avg_ret"]
        logger.info(f"  {key}: hit_rate={hr:.1%}, avg_ret={avg:.4f}")
        if hr > 0.55 and avg > 0.02:
            kill_pass = True

    payload = {
        "phase": "dir12_call_t1",
        "kill_pass": kill_pass,
        "results_by_hold": results,
        "best_by_hold": best_by_hold,
    }
    run.write_result_json(payload)

    md = [
        "# 方向12 — 强赎事件 (t+1 框架)",
        "",
        f"## Kill: {'PASS' if kill_pass else 'FAIL'}",
        "",
        "### 2024-08 修复后结果（t+1建仓）",
    ]
    for key, stats in best_by_hold.items():
        h = 5 if "hold_5d" in key else (10 if "hold_10d" in key else 20)
        md.append(f"\n**{key}**:")
        md.append(f"- 事件数: {stats['n_events']}")
        for et, s2 in stats["n_by_type"].items():
            md.append(
                f"- {et}: n={s2['n']}, avg_ret={s2['avg_ret']:.4f}, hit={s2['hit_rate']:.1%}"
            )
        md.append(
            f"- 整体: hit_rate={stats['overall']['hit_rate']:.1%}, avg_ret={stats['overall']['avg_ret']:.4f}"
        )

    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

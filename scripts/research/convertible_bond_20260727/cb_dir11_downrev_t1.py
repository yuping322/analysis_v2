"""方向 11 — 优化方向 3（下修）: t+1 框架 + 扩样本。

修复原方向 3 的两个问题：
1. t+1 交易框架：原版在 ann_date 当天建仓，但实战应在公告次日开盘建仓
2. 扩样本：用 cb_share 的 PIT convert_price 历史，遍历所有 1154 券

策略：每只券首次 conv_price 下调 → 次日开盘买入 → 持有 20 日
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


def find_down_revisions(share: pd.DataFrame) -> list:
    """遍历所有券，找到 convert_price 下调时间点。"""
    share = share.copy()
    share["publish_date"] = pd.to_datetime(share.get("publish_date"), errors="coerce")
    share["convert_price"] = pd.to_numeric(share["convert_price"], errors="coerce")
    share = share[share["publish_date"].notna() & share["convert_price"].notna()]
    share = share.sort_values(["ts_code", "publish_date"])

    events = []
    for ts_code, grp in share.groupby("ts_code"):
        prices = grp["convert_price"].values
        dates = grp["publish_date"].values
        for i in range(1, len(prices)):
            if prices[i] < prices[i - 1] * 0.99:  # 下调幅度 > 1%
                events.append(
                    {
                        "ts_code": ts_code,
                        "down_date": pd.Timestamp(dates[i]),
                        "old_conv_price": float(prices[i - 1]),
                        "new_conv_price": float(prices[i]),
                        "down_pct": float((prices[i - 1] - prices[i]) / prices[i - 1]),
                    }
                )
    return events


def analyze_down_revision_t1(
    daily: pd.DataFrame, events: list, hold_days: int = 20
) -> dict:
    """t+1 建仓：在公告次日开盘买入，持有 hold_days。"""
    if not events:
        return {"error": "no down-revision events"}

    daily = daily.copy()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])
    daily_by_code = {
        c: df.set_index("trade_date").sort_index() for c, df in daily.groupby("ts_code")
    }

    records = []
    for ev in events:
        ts_code = ev["ts_code"]
        if ts_code not in daily_by_code:
            continue
        bond = daily_by_code[ts_code]
        if bond.empty:
            continue

        # t+1 建仓：公告次日的 close 入场
        next_dates = bond[bond.index > ev["down_date"]]
        if len(next_dates) < 2:
            continue

        entry_date = next_dates.index[0]
        entry_price = float(next_dates.iloc[0]["close"])

        # 持有 hold_days
        hold_window = next_dates.iloc[1 : hold_days + 1]
        if hold_window.empty:
            continue

        exit_price = float(hold_window.iloc[-1]["close"])
        exit_date = hold_window.index[-1]
        ret = exit_price / entry_price - 1

        records.append(
            {
                "ts_code": ts_code,
                "ann_date": ev["down_date"].strftime("%Y-%m-%d"),
                "entry_date": entry_date.strftime("%Y-%m-%d"),
                "exit_date": exit_date.strftime("%Y-%m-%d"),
                "entry_price": entry_price,
                "exit_price": exit_price,
                "ret": ret,
                "down_pct": ev["down_pct"],
                "hold_days_actual": (exit_date - entry_date).days,
            }
        )

    if not records:
        return {"error": "no valid events with daily data"}

    df = pd.DataFrame(records)
    return {
        "n_events": len(df),
        "n_unique_bonds": int(df["ts_code"].nunique()),
        "avg_pre_ret": float(df["ret"].mean()),
        "median_pre_ret": float(df["ret"].median()),
        "hit_rate": float((df["ret"] > 0).mean()),
        "p25": float(df["ret"].quantile(0.25)),
        "p75": float(df["ret"].quantile(0.75)),
        "n_profitable": int((df["ret"] > 0).sum()),
        "n_loss": int((df["ret"] <= 0).sum()),
        "events_sample": df.head(30).to_dict("records"),
    }


def main() -> int:
    run = RunContext.create("research", "cb_dir11_downrev_t1")
    logger = setup_logging("cb_downrev2", run.log_path)
    logger.info("方向11: 下修博弈 (t+1 + 扩样本)")

    daily = _load_cached("convert_bond_daily")
    share = _load_cached("convert_bond_share")

    if daily is None or share is None:
        logger.error("data missing")
        run.finish(1)
        return 1

    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    # 找出所有下调事件
    events = find_down_revisions(share)
    logger.info(f"found {len(events)} down-revision events")

    # t+1 分析
    stats = analyze_down_revision_t1(daily, events, hold_days=20)

    kill_pass = False
    if "hit_rate" in stats:
        kill_pass = stats["hit_rate"] > 0.55 and stats["avg_pre_ret"] > 0.02

    payload = {
        "phase": "dir11_downrev_t1",
        "kill_pass": kill_pass,
        "stats": stats,
        "framework": "t+1 (entry at next day close after announcement)",
        "total_events_detected": len(events),
    }
    run.write_result_json(payload)

    md = [
        "# 方向11 — 下修博弈 (t+1 框架)",
        "",
        f"## Kill: {'PASS' if kill_pass else 'FAIL'}",
        "",
        f"- 检测到下调事件总数: {len(events)}",
        "",
    ]
    if "error" in stats:
        md.append(f"**错误**: {stats['error']}")
    else:
        md += [
            f"- t+1 后参与事件数: {stats['n_events']}",
            f"- 涉及券数: {stats['n_unique_bonds']}",
            f"- 平均收益: {stats['avg_pre_ret']:.4f}",
            f"- 中位收益: {stats['median_pre_ret']:.4f}",
            f"- 命中率: {stats['hit_rate']:.1%}",
            f"- 盈利事件: {stats['n_profitable']}",
            f"- 亏损事件: {stats['n_loss']}",
            "",
            "### 前 10 事件样本",
        ]
        for e in stats.get("events_sample", [])[:10]:
            md.append(
                f"- {e['ann_date']} {e['ts_code']}: "
                f"ann→{e['entry_date']}→{e['exit_date']} "
                f"({e['entry_price']:.1f}→{e['exit_price']:.1f}, "
                f"{e['ret']:.4f}, 下调{e['down_pct']:.1%})"
            )

    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""方向6 — 兑付退市前 30 日窗口。

逻辑：临近到期（maturity_date < 30 日）的转债，
价格会向面值（100元）+ 剩余利息收敛。
策略：到期前 30 日买入，持有到期。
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


def analyze_maturity_convergence(
    daily: pd.DataFrame, universe: pd.DataFrame, window: int = 30
) -> dict:
    """分析临近到期日的债券收益分布。"""
    universe = universe.copy()
    universe["maturity_date"] = pd.to_datetime(
        universe.get("maturity_date"), errors="coerce"
    )
    universe = universe[universe["maturity_date"].notna()]

    if universe.empty:
        return {"error": "无 maturity_date 数据"}

    daily = daily.copy()
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    records = []
    for _, row in universe.iterrows():
        ts_code = row.get("ts_code", "")
        maturity = row["maturity_date"]
        if not ts_code:
            continue

        bond = daily[daily["ts_code"] == ts_code].sort_values("trade_date")
        if bond.empty:
            continue

        bond = bond.set_index("trade_date")
        maturity_ts = pd.Timestamp(maturity)
        window_data = bond[
            (bond.index > maturity_ts - pd.Timedelta(days=window))
            & (bond.index <= maturity_ts)
        ]
        if len(window_data) < 2:
            continue

        start_close = window_data["close"].iloc[0]
        end_close = window_data["close"].iloc[-1]
        days_held = (window_data.index[-1] - window_data.index[0]).days

        records.append(
            {
                "ts_code": ts_code,
                "maturity_date": maturity_ts.strftime("%Y-%m-%d"),
                "start_price": float(start_close),
                "end_price": float(end_close),
                "ret": float(end_close / start_close - 1),
                "days_held": int(days_held),
            }
        )

    if not records:
        return {"error": "无足够临到期样本"}

    df = pd.DataFrame(records)
    df = df[df["start_price"] > 50]

    return {
        "n_events": len(df),
        "n_unique_bonds": int(df["ts_code"].nunique()),
        "avg_ret": float(df["ret"].mean()),
        "median_ret": float(df["ret"].median()),
        "hit_rate": float((df["ret"] > 0).mean()),
        "avg_start_price": float(df["start_price"].mean()),
        "avg_end_price": float(df["end_price"].mean()),
        "p25": float(df["ret"].quantile(0.25)),
        "p75": float(df["ret"].quantile(0.75)),
        "events": df.head(20).to_dict("records"),
    }


def main() -> int:
    run = RunContext.create("research", "cb_maturity_converge")
    logger = setup_logging("cb_maturity", run.log_path)
    logger.info("方向6: 临到期收敛")

    daily = _load_cached("convert_bond_daily")
    universe = _load_cached("convert_bond_universe")

    if daily is None or universe is None:
        logger.error("data missing")
        run.finish(1)
        return 1

    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    stats = analyze_maturity_convergence(daily, universe, window=30)

    kill_pass = False
    if "hit_rate" in stats and "avg_ret" in stats:
        kill_pass = stats["hit_rate"] > 0.6 and stats["avg_ret"] > 0.005

    payload = {
        "phase": "dir6_maturity",
        "kill_pass": kill_pass,
        "stats": stats,
    }
    run.write_result_json(payload)

    md = [
        "# 方向6 — 临到期收敛套利",
        "",
        f"## Kill: {'PASS' if kill_pass else 'FAIL'}",
        "",
    ]
    if "error" in stats:
        md.append(f"**错误**: {stats['error']}")
    else:
        md += [
            f"- 事件数: {stats['n_events']}",
            f"- 涉及券数: {stats['n_unique_bonds']}",
            f"- 平均收益: {stats['avg_ret']:.4f}",
            f"- 中位收益: {stats['median_ret']:.4f}",
            f"- 命中率: {stats['hit_rate']:.1%}",
            f"- 平均起始价: {stats['avg_start_price']:.2f}",
            f"- 平均到期价: {stats['avg_end_price']:.2f}",
            "",
            "### 事件样本",
        ]
        for e in stats.get("events", [])[:10]:
            md.append(
                f"- {e['maturity_date']} {e['ts_code']}: "
                f"start={e['start_price']:.1f} → end={e['end_price']:.1f} "
                f"({e['ret']:.4f})"
            )

    run.write_report_md("\n".join(md))
    run.finish(0 if kill_pass else 1)
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

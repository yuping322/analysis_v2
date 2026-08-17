"""D3：真实竞价价与日线 open 代理的执行误差重放。"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.core.store.parquet import write_atomic_parquet

SH_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")


def build_replay(auction: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """按股票和交易日对齐竞价价、日线 open 与次日收盘。"""
    required_auction = {"symbol", "trade_date", "price"}
    required_daily = {"symbol", "trade_date", "open", "close"}
    if not required_auction <= set(auction.columns):
        return pd.DataFrame()
    if not required_daily <= set(daily.columns):
        return pd.DataFrame()

    a = auction.copy()
    d = daily.copy()
    for frame in (a, d):
        frame["symbol"] = frame["symbol"].astype(str).str.upper()
        frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.normalize()
    a["auction_price"] = pd.to_numeric(a["price"], errors="coerce")
    d["open"] = pd.to_numeric(d["open"], errors="coerce")
    d["close"] = pd.to_numeric(d["close"], errors="coerce")
    d = d.sort_values(["symbol", "trade_date"])
    d["next_close"] = d.groupby("symbol", sort=False)["close"].shift(-1)
    keep = ["symbol", "trade_date", "open", "next_close"]
    result = a.merge(d[keep], on=["symbol", "trade_date"], how="left")
    result["actual_return"] = result["next_close"] / result["auction_price"] - 1
    result["proxy_return"] = result["next_close"] / result["open"] - 1
    result["return_error"] = result["actual_return"] - result["proxy_return"]
    result["absolute_error"] = result["return_error"].abs()
    if "limit_up" in result:
        result["limit_up"] = pd.to_numeric(result["limit_up"], errors="coerce")
        result["auction_at_limit_up"] = (
            result["auction_price"] - result["limit_up"]
        ).abs() <= 1e-6
    return result.dropna(subset=["actual_return", "proxy_return"])


def summarize_replay(replay: pd.DataFrame) -> dict[str, Any]:
    """生成 D3 报告所需的稳定摘要。"""
    if replay.empty:
        return {"status": "no_data", "rows": 0}
    summary: dict[str, Any] = {
        "status": "ok",
        "rows": len(replay),
        "symbols": int(replay["symbol"].nunique()),
        "dates": int(replay["trade_date"].nunique()),
        "mean_actual_return": float(replay["actual_return"].mean()),
        "mean_proxy_return": float(replay["proxy_return"].mean()),
        "mean_return_error": float(replay["return_error"].mean()),
        "median_absolute_error": float(replay["absolute_error"].median()),
        "p95_absolute_error": float(replay["absolute_error"].quantile(0.95)),
    }
    if "auction_at_limit_up" in replay:
        summary["auction_at_limit_up_ratio"] = float(
            replay["auction_at_limit_up"].mean()
        )
    return summary


def load_daily_from_cache(auction: pd.DataFrame) -> pd.DataFrame:
    """通过 FactorCache 加载竞价日期及下一交易日所需的行情。"""
    if auction.empty or "trade_date" not in auction:
        return pd.DataFrame()
    dates = pd.to_datetime(auction["trade_date"], errors="coerce").dropna()
    if dates.empty:
        return pd.DataFrame()
    start = dates.min().strftime("%Y-%m-%d")
    end = (dates.max() + pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    panels = FactorCache().load_market_panel(start, end, columns=["open", "close"])
    if "open" not in panels or "close" not in panels:
        return pd.DataFrame()
    rows = []
    for column in ("open", "close"):
        panel = panels[column].copy()
        long = (
            panel.rename_axis("trade_date")
            .reset_index()
            .melt(id_vars="trade_date", var_name="symbol", value_name=column)
        )
        rows.append(long)
    return rows[0].merge(rows[1], on=["trade_date", "symbol"], how="outer")


def _write_run(summary: dict[str, Any], replay: pd.DataFrame, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "result.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    write_atomic_parquet(replay, output / "replay.parquet")
    lines = ["# 日线近似误差报告", "", f"- 样本数: {summary.get('rows', 0)}"]
    if summary.get("status") == "ok":
        lines.extend(
            [
                f"- 真实竞价平均收益: {summary['mean_actual_return']:.6f}",
                f"- 日线 open 代理平均收益: {summary['mean_proxy_return']:.6f}",
                f"- 平均收益误差（真实 - 代理）: {summary['mean_return_error']:.6f}",
                f"- 绝对误差中位数: {summary['median_absolute_error']:.6f}",
                f"- 绝对误差 P95: {summary['p95_absolute_error']:.6f}",
            ]
        )
    else:
        lines.append("- 当前没有可对齐的前向竞价样本；未做任何推断。")
    (output / "report.md").write_text("\n".join(lines) + "\n")
    manifest = {
        "created_at": datetime.now(SH_TZ).isoformat(),
        "command": "execution_replay",
        "status": summary.get("status"),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="重放真实竞价价 vs 日线 open 代理")
    parser.add_argument("--auction-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    auction = pd.read_parquet(args.auction_file)
    replay = build_replay(auction, load_daily_from_cache(auction))
    summary = summarize_replay(replay)
    _write_run(summary, replay, args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

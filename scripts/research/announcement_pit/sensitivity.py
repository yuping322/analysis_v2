"""D3 PEAD/LHB known_at sensitivity replay using cached daily OHLCV."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, time, timedelta, timezone
from typing import TYPE_CHECKING, Any, cast

import pandas as pd

from analysis_v2.core.config import TEMP_DIR
from analysis_v2.core.factor_cache import FactorCache

if TYPE_CHECKING:
    from pathlib import Path

try:
    from .contract import read_events
except ImportError:  # direct ``python sensitivity.py`` execution
    from contract import read_events  # type: ignore[no-redef]

_SH_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")
_PEAD_TYPES = {"performance_forecast", "performance_express", "periodic_report"}
_REPLAY_TYPES = _PEAD_TYPES | {"dragon_tiger"}


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _event_position(index: pd.DatetimeIndex, ann_date: pd.Timestamp) -> tuple[int, str]:
    """Return the announcement position and whether its date is a trading day."""

    exact = index.get_indexer([ann_date.normalize()])[0]
    if exact >= 0:
        return exact, "trading_day"
    next_position = int(index.searchsorted(ann_date.normalize(), side="left"))
    return next_position, "non_trading_day"


def _bucket(published_at: Any, precision: str) -> str:
    if precision != "minute" or pd.isna(published_at):
        return "after_close_date_only"
    stamp = pd.Timestamp(published_at)
    clock = stamp.time()
    if clock < time(9, 30):
        return "pre_open"
    if clock <= time(15, 0):
        return "during_session"
    return "after_close"


def _deduplicate(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events
    selected = events[events["event_type"].isin(_REPLAY_TYPES)].copy()
    if selected.empty:
        return selected
    selected["_minute_rank"] = (selected["precision"] == "minute").astype(int)
    selected = selected.sort_values(
        ["_minute_rank", "published_at"], ascending=[False, True], na_position="last"
    )
    return selected.drop_duplicates(
        ["ts_code", "event_type", "ann_date", "title_hash"], keep="first"
    ).drop(columns="_minute_rank")


def _returns_for_event(
    row: pd.Series,
    *,
    close: pd.DataFrame,
    open_panel: pd.DataFrame,
    model: str,
    horizons: tuple[int, ...],
) -> list[dict[str, Any]]:
    symbol = str(row.get("ts_code", "")).lower()
    close_column = next(
        (column for column in close.columns if str(column).lower() == symbol), None
    )
    if close_column is None:
        return []
    ann_date = pd.Timestamp(row["ann_date"])
    index = close.index
    event_pos, date_kind = _event_position(index, ann_date)
    if event_pos >= len(index):
        return []
    bucket = _bucket(row.get("published_at"), str(row.get("precision", "date")))
    use_same_day = model == "known_at" and bucket == "pre_open"
    if use_same_day:
        entry_pos = event_pos
        base = open_panel.iloc[entry_pos].get(close_column)
        entry_policy = "same_day_open"
    else:
        entry_pos = event_pos if date_kind == "non_trading_day" else event_pos + 1
        if entry_pos >= len(index):
            return []
        base = open_panel.iloc[entry_pos].get(close_column)
        entry_policy = "next_trading_open"
    if pd.isna(base) or float(base) == 0:
        return []
    output: list[dict[str, Any]] = []
    for horizon in horizons:
        future_pos = entry_pos + horizon - 1
        if future_pos >= len(index):
            continue
        terminal = close.iloc[future_pos].get(close_column)
        if pd.isna(terminal):
            continue
        output.append(
            {
                "event_id": row["event_id"],
                "ts_code": row["ts_code"],
                "event_type": row["event_type"],
                "ann_date": row["ann_date"],
                "published_at": row.get("published_at"),
                "precision": row.get("precision"),
                "known_at_bucket": bucket,
                "model": model,
                "entry_policy": entry_policy,
                "entry_date": index[entry_pos],
                "horizon": horizon,
                "forward_return": float(terminal) / float(base) - 1.0,
                "source": row.get("source", ""),
            }
        )
    return output


def replay(
    events: pd.DataFrame,
    *,
    start: str,
    end: str,
    horizons: tuple[int, ...] = (1, 3, 5),
    min_symbols: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    selected = _deduplicate(events)
    cache = FactorCache()
    panels = cache.load_market_panel(
        start,
        end,
        columns=["open", "close"],
        min_symbols=min_symbols,
    )
    close = panels.get("close", pd.DataFrame())
    open_panel = panels.get("open", pd.DataFrame())
    if close.empty or open_panel.empty:
        return pd.DataFrame(), {
            "status": "no_market_data",
            "event_rows": len(selected),
            "market_dates": 0,
        }
    common_dates = close.index.intersection(open_panel.index).sort_values()
    close = close.reindex(common_dates)
    open_panel = open_panel.reindex(common_dates)
    close.columns = close.columns.astype(str).str.lower()
    open_panel.columns = open_panel.columns.astype(str).str.lower()
    rows: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        for model in ("legacy_all_t1", "known_at"):
            rows.extend(
                _returns_for_event(
                    row,
                    close=close,
                    open_panel=open_panel,
                    model=model,
                    horizons=horizons,
                )
            )
    analysis = pd.DataFrame(rows)
    if analysis.empty:
        return analysis, {
            "status": "no_matching_returns",
            "event_rows": len(selected),
            "market_dates": len(common_dates),
        }
    summary_rows: list[dict[str, Any]] = []
    grouped = analysis.groupby(["model", "event_type", "horizon"], dropna=False)
    for (model, event_type, horizon), group in grouped:
        returns = group["forward_return"].dropna()
        summary_rows.append(
            {
                "model": model,
                "event_type": event_type,
                "horizon": int(horizon),
                "n": len(returns),
                "mean_return": float(returns.mean()),
                "median_return": float(returns.median()),
                "hit_rate": float((returns > 0).mean()),
            }
        )
    summary = {
        "status": "ok",
        "event_rows": len(selected),
        "analysis_rows": len(analysis),
        "market_dates": len(common_dates),
        "groups": summary_rows,
    }
    return analysis, summary


def _run_id() -> str:
    stamp = pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None)
    suffix = hashlib.sha256(stamp.isoformat().encode()).hexdigest()[:6]
    return f"announcement_pit_d3_{stamp:%Y%m%d_%H%M%S}_{suffix}"


def run(
    start: str,
    end: str,
    *,
    event_root: Path | None = None,
    min_symbols: int = 0,
) -> Path:
    events = read_events(start, end, root=event_root)
    analysis, summary = replay(
        events,
        start=start,
        end=end,
        min_symbols=min_symbols,
    )
    run_id = _run_id()
    output = TEMP_DIR / "research" / run_id
    output.mkdir(parents=True, exist_ok=True)
    if not analysis.empty:
        analysis.to_csv(output / "known_at_returns.csv", index=False)
    else:
        pd.DataFrame().to_csv(output / "known_at_returns.csv", index=False)
    result = {
        "run_id": run_id,
        "window": {"start": start, "end": end},
        "event_types": sorted(_REPLAY_TYPES),
        "summary": summary,
        "definitions": {
            "legacy_all_t1": "all events enter on the next trading day open",
            "known_at": "minute-level pre-open events enter same-day open; all other events enter next trading-day open",
            "during_session": "kept as next-day-open proxy because daily OHLCV has no intraday entry price",
            "date_only": "kept as after-close/date-only; no timestamp is fabricated",
        },
    }
    (output / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    report = [
        f"# known_at 敏感性报告 — {start} 至 {end}",
        "",
        "本报告用日线 OHLCV 做执行代理：分钟级盘前事件用当日开盘，盘中事件因无分钟价格而用次日开盘代理；日期级事件不伪造时刻，按盘后 / 次日开盘处理。",
        "",
        f"- 事件行：`{summary.get('event_rows', 0)}`",
        f"- 回放行：`{summary.get('analysis_rows', 0)}`",
        f"- 状态：`{summary.get('status')}`",
        "",
        "## 汇总",
        "",
        "| model | event_type | horizon | n | mean | median | hit rate |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    report.extend(
        "| {model} | {event_type} | {horizon} | {n} | {mean_return:.4%} | {median_return:.4%} | {hit_rate:.2%} |".format(
            **item
        )
        for item in summary.get("groups", [])
    )
    report.extend(
        [
            "",
            "## 解释",
            "",
            "- `known_at - legacy_all_t1` 是入场时点敏感性，不是新增 alpha 的证明。",
            "- 若两者差异大，原有 PEAD/LHB 日期级结果对入场假设敏感；若差异小，时点假设对日线结论影响较小。",
            "- 只有 `published_at` 明确含分钟的事件才会进入 `pre_open`；`first_seen_at` 永不替代它。",
        ]
    )
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "command": "sensitivity.py",
        "params": {"start": start, "end": end, "min_symbols": min_symbols},
        "started_at": datetime.now(_SH_TZ).isoformat(),
        "finished_at": datetime.now(_SH_TZ).isoformat(),
        "exit_code": 0,
        "git_sha": _git_sha(),
        "outputs": [
            "result.json",
            "report.md",
            "manifest.json",
            "known_at_returns.csv",
        ],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return cast("Path", output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="公告 PIT known_at 敏感性回放")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default=datetime.now(_SH_TZ).strftime("%Y-%m-%d"))
    parser.add_argument("--min-symbols", type=int, default=0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    output = run(args.start, args.end, min_symbols=args.min_symbols)
    if args.json:
        print((output / "result.json").read_text(encoding="utf-8"))
    else:
        print(f"D3 完成：{output / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

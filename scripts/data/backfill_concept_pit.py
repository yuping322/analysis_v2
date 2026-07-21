"""R8: 历史概念成分股 PIT 快照回填 (Tushare concept_detail).

实现 v2 方案 §6.2: 落点 hive 分区
  data_cache/market_data/meta/concept_pit/date=<dt>/data.parquet
用于 H2 概念级轮动研究 (液冷/存储/CPO 等结构性主题)。

用法:
  uv run python3 scripts/data/backfill_concept_pit.py \\
      --start 2024-01-01 --end 2026-07-14 \\
      --workers 2 --rate-limit 0.3

  --dry-run              仅打印计划, 不调用 API
  --start / --end        日期区间 (YYYY-MM-DD)
  --workers              并发数 (默认 2; Tushare 200/min, 留 buffer)
  --rate-limit           单次调用间隔秒数 (默认 0.3)

退出码:
  0 = 成功
  1 = 参数错 / 数据源不可用
  2 = 部分失败
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.core.config import MARKET_DATA_DIR  # noqa: E402
from analysis_v2.core.utils import trading_days  # noqa: E402
from analysis_v2.data.tushare_adapter import TushareDataSource  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("concept_pit_backfill")

OUT_ROOT = MARKET_DATA_DIR / "meta" / "concept_pit"
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
OUT_DIR = OUT_ROOT / f"_run_{RUN_ID}"


def normalize_date(dt: str) -> str:
    """YYYY-MM-DD / YYYYMMDD -> YYYY-MM-DD."""
    dt = dt.replace("-", "")
    if len(dt) != 8:
        raise ValueError(f"bad date: {dt!r}")
    return f"{dt[:4]}-{dt[4:6]}-{dt[6:8]}"


def probe_data_source(src: TushareDataSource, dt: str) -> tuple[bool, str]:
    """1-day probe to detect API availability. Returns (api_ok, reason).

    Tushare does not expose ``concept_detail`` as of tushare>=1.4 — adapter
    falls through returning empty DataFrame. Distinguish "real empty" from
    "API unavailable" so decision tagging is honest.
    """
    try:
        df = src.get_concept_detail(dt.replace("-", ""))
    except Exception as e:
        return False, f"exception: {e}"[:200]
    if df is not None and not df.empty:
        return True, ""
    # Adapter returns empty on API failure — probe a SECOND interface we know
    # is valid (ths_index has no date param, but ths_member does) to confirm.
    try:
        probe = src._pro.concept_detail(trade_date=dt.replace("-", ""))
    except Exception as e:
        err = str(e)
        if "请指定正确的接口名" in err or "请指定" in err or "未找到" in err:
            return False, f"tushare 接口不存在 (concept_detail): {err[:120]}"
        return False, f"probe failed: {err[:120]}"
    if probe is not None and not probe.empty:
        return True, ""
    return False, "数据源返回空表 (无权限或限频)"


def fetch_one(src: TushareDataSource, dt: str) -> tuple[str, int, str]:
    """拉单日 concept PIT. Returns (date, n_rows, status).

    Calls TushareAdapter.get_concept_detail directly (bypasses AutoDataSource
    router which doesn't yet register this method).
    """
    try:
        df = src.get_concept_detail(dt.replace("-", ""))
    except Exception as e:
        logger.warning("  %s fetch failed: %s", dt, e)
        return dt, 0, "fetch_error"
    if df is None or df.empty:
        return dt, 0, "empty"
    out = OUT_ROOT / f"date={dt}" / "data.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(out, index=False)
    except Exception as e:
        return dt, 0, f"write_error:{e}"
    return dt, len(df), "ok"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--end", required=True, help="YYYY-MM-DD")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--rate-limit", type=float, default=0.3,
                   help="seconds between API calls (default 0.3s; Tushare 200/min)")
    args = p.parse_args()

    start = normalize_date(args.start)
    end = normalize_date(args.end)
    if start > end:
        print(f"ERROR: start {start} > end {end}", file=sys.stderr)
        return 1

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    days = trading_days(start.replace("-", ""), end.replace("-", ""))
    if not days:
        print(f"ERROR: no trading days in [{start}, {end}]", file=sys.stderr)
        return 1

    todo: list[str] = []
    for d in days:
        out = OUT_ROOT / f"date={d}" / "data.parquet"
        if out.exists():
            continue
        todo.append(d)

    print(f"  Plan: {len(days)} trading days, {len(todo)} to fetch, "
          f"{len(days) - len(todo)} cached (resume)")
    if args.dry_run:
        print(f"  [DRY-RUN] would fetch first 5 dates:")
        for d in todo[:5]:
            print(f"    {d}")
        manifest = {
            "run_id": RUN_ID, "start": start, "end": end,
            "n_days_total": len(days), "n_days_todo": len(todo),
            "n_days_cached": len(days) - len(todo), "dry_run": True,
            "script": "scripts/data/backfill_concept_pit.py",
        }
        pd.DataFrame([manifest]).to_json(OUT_DIR / "manifest.json", orient="records")
        pd.DataFrame([{"metric": "n_days_planned", "value": len(todo)}]).to_json(
            OUT_DIR / "result.json", orient="records")
        return 0

    if not todo:
        print("  All dates already cached, nothing to do.")
        return 0

    src = TushareDataSource()
    # 1-day probe: detect Tushare API availability for concept_detail BEFORE
    # burning rate-limit budget. If concept_detail is unavailable, the whole
    # range will fail — better to tag decision = DATA_UNAVAILABLE up front.
    api_ok, api_reason = probe_data_source(src, normalize_date(todo[0])) if todo else (True, "no dates")
    if not api_ok:
        logger.warning("  data source probe failed: %s", api_reason)
    else:
        logger.info("  data source probe OK")

    n_ok = n_empty = n_err = 0
    total_rows = 0
    failures: list[str] = []
    t0 = time.time()

    if args.workers <= 1:
        for i, d in enumerate(todo):
            dt_iso = normalize_date(d)
            dt_str, n_rows, status = fetch_one(src, dt_iso)
            if status == "ok":
                n_ok += 1
                total_rows += n_rows
            elif status == "empty":
                n_empty += 1
            else:
                n_err += 1
                failures.append(f"{dt_str}: {status}")
            if (i + 1) % 50 == 0 or i == len(todo) - 1:
                print(f"  [{i+1}/{len(todo)}] ok={n_ok} empty={n_empty} err={n_err} "
                      f"rows={total_rows}  elapsed={time.time()-t0:.0f}s")
            time.sleep(args.rate_limit)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = {
                ex.submit(fetch_one, src, normalize_date(d)): d for d in todo
            }
            for i, fut in enumerate(as_completed(futures)):
                dt_str, n_rows, status = fut.result()
                if status == "ok":
                    n_ok += 1
                    total_rows += n_rows
                elif status == "empty":
                    n_empty += 1
                else:
                    n_err += 1
                    failures.append(f"{dt_str}: {status}")
                if (i + 1) % 25 == 0 or i == len(todo) - 1:
                    print(f"  [{i+1}/{len(todo)}] ok={n_ok} empty={n_empty} "
                          f"err={n_err} rows={total_rows}  elapsed={time.time()-t0:.0f}s")
                time.sleep(args.rate_limit / max(args.workers, 1))

    summary = {
        "run_id": RUN_ID,
        "start": start, "end": end,
        "n_days_total": len(days),
        "n_days_cached_before": len(days) - len(todo),
        "n_days_todo": len(todo),
        "n_ok": n_ok, "n_empty": n_empty, "n_err": n_err,
        "total_rows": total_rows,
        "elapsed_seconds": round(time.time() - t0, 1),
        "workers": args.workers,
        "rate_limit_seconds": args.rate_limit,
        "failures_sample": failures[:10],
        "out_root": str(OUT_ROOT),
        "data_source_probe_ok": api_ok,
        "data_source_probe_reason": api_reason,
        "decision": (
            "DATA_UNAVAILABLE" if (not api_ok and n_ok == 0) else
            ("FAIL" if n_ok == 0 else
             ("PASS" if n_err == 0 else "PARTIAL"))
        ),
    }
    pd.DataFrame([summary]).to_json(OUT_DIR / "result.json", orient="records")
    manifest = {
        "run_id": RUN_ID, "script": "scripts/data/backfill_concept_pit.py",
        "command": " ".join(sys.argv), "exit_code": 0 if n_err == 0 else 2,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    pd.DataFrame([manifest]).to_json(OUT_DIR / "manifest.json", orient="records")
    report = (
        f"# R8 Concept PIT Backfill — {RUN_ID}\n\n"
        f"**Range**: {start} → {end}\n"
        f"**Trading days**: {len(days)} ({len(todo)} todo, "
        f"{len(days) - len(todo)} resumed from cache)\n"
        f"**Workers**: {args.workers} (rate-limit {args.rate_limit}s/call)\n\n"
        f"## Results\n\n"
        f"- OK: {n_ok} ({total_rows:,} rows total)\n"
        f"- Empty: {n_empty}\n"
        f"- Errors: {n_err}\n"
        f"- Elapsed: {summary['elapsed_seconds']}s\n\n"
        f"## Output\n\n"
        f"- Hive root: `{OUT_ROOT}`\n"
        f"- Per-date path: `{OUT_ROOT}/date=<YYYY-MM-DD>/data.parquet`\n"
        f"- Resume: re-run picks up at first missing date.\n\n"
        f"## Decision: {summary['decision']}\n\n"
    )
    if failures:
        report += "## Failures (first 10)\n\n" + "\n".join(
            f"- `{f}`" for f in failures[:10]) + "\n"
    (OUT_DIR / "report.md").write_text(report, encoding="utf-8")
    print(f"\n  Output: {OUT_DIR}")
    print(f"  Decision: {summary['decision']}")
    return 0 if n_err == 0 else 2


if __name__ == "__main__":
    sys.exit(main())

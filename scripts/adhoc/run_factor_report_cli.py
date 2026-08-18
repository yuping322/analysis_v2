"""Batch runner: invoke `analysis-v2 research html-report` for all factors.

Each factor runs in its own subprocess so FactorReport memory is freed
between runs. Uses the production CLI command exactly as the user specified.

Usage:
    uv run --no-sync python scripts/adhoc/run_factor_report_cli.py \\
        [--input /tmp/factors.json] [--workers 4] [--timeout 180] [--chunk 200]
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CLI_PREFIX = ["analysis-v2", "research", "html-report", "--no-backtest"]


def run_one(factor: str, start: str, end: str, syms: int, timeout: int) -> tuple:
    t0 = time.time()
    cmd = [
        "uv",
        "run",
        "--no-sync",
        *CLI_PREFIX,
        "--factor",
        factor,
        "--start",
        start,
        "--end",
        end,
        "--syms",
        str(syms),
    ]
    try:
        p = subprocess.run(
            cmd,
            cwd=str(REPO),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        tail = (p.stdout + p.stderr)[-500:]
        return (factor, time.time() - t0, p.returncode, tail)
    except subprocess.TimeoutExpired:
        return (factor, time.time() - t0, 124, "TIMEOUT")
    except Exception as e:
        return (factor, time.time() - t0, 1, repr(e))


def classify(rc: int, tail: str) -> str:
    if rc == 0:
        return "OK"
    if rc == 1:
        if "not found in cache" in tail:
            return "NO_DATA"
        if "no data between" in tail:
            return "NO_DATA_IN_RANGE"
        return "FAIL_rc=1"
    if rc == 124:
        return "TIMEOUT"
    return f"FAIL_rc={rc}"


def _scan_factor_dates(factors: list[str]) -> dict[str, tuple[str, str]]:
    """Scan parquet schemas to find actual date range for each factor."""
    from collections import defaultdict

    import pyarrow.parquet as pq

    factor_cache = REPO / "data_cache" / "factors"
    factor_dates: dict[str, list[str]] = defaultdict(list)
    factor_set = set(factors)
    # Scan ALL year directories, not just 2023-2026
    yr_dirs = sorted(
        d
        for d in factor_cache.iterdir()
        if d.is_dir() and d.name.isdigit() and len(d.name) == 4
    )
    for yr_dir in yr_dirs:
        for ddir in sorted(yr_dir.iterdir()):
            if not ddir.is_dir() or not ddir.name[0].isdigit():
                continue
            for pf in sorted(ddir.glob("*.parquet")):
                try:
                    schema = pq.read_schema(str(pf))
                    for col in schema.names:
                        if col in factor_set:
                            factor_dates[col].append(ddir.name)
                except Exception:
                    pass
    result = {}
    for f, dates in factor_dates.items():
        uniq = sorted(set(dates))
        if len(uniq) >= 10:
            result[f] = (uniq[0], uniq[-1])
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=None,
        help="JSON list of factor names; if absent, derive from registry",
    )
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--syms", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--chunk", type=int, default=200)
    parser.add_argument(
        "--no-adaptive",
        action="store_true",
        help="Disable adaptive date range scanning; use --start/--end for all factors",
    )
    parser.add_argument(
        "--fixable-tsv",
        default=str(REPO / "data_cache" / "temp" / "fixable_factors.tsv"),
        help="Path to fixable_factors.tsv with known data_start/data_end per factor "
        "(default: data_cache/temp/fixable_factors.tsv). Pass empty string '' to disable.",
    )
    parser.add_argument(
        "--no-fixable-tsv",
        action="store_true",
        help="Skip loading fixable_factors.tsv even if it exists",
    )
    parser.add_argument(
        "--only-missing",
        action="store_true",
        help="Skip factors that already have a report",
    )
    parser.add_argument("--log", default=None)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        stream=sys.stdout,
    )
    log = logging.getLogger("batch")
    log_path = (
        Path(args.log)
        if args.log
        else REPO / "logs" / f"html_report_cli_batch_{int(time.time())}.log"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_path)
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(fh)

    if args.input:
        todo = json.loads(Path(args.input).read_text())
        log.info("loaded %d factors from %s", len(todo), args.input)
    else:
        from analysis_v2.factors import FactorRegistry

        todo = sorted(FactorRegistry.list_factors())
        log.info("loaded %d factors from FactorRegistry", len(todo))

    if args.only_missing:
        REPORTS_DIR = REPO / "data_cache" / "temp" / "reports"
        have_reports = {
            p.name[: -len("_report.html")] for p in REPORTS_DIR.glob("*_report.html")
        }
        have_lower = {h.lower() for h in have_reports}
        before = len(todo)
        todo = [f for f in todo if f.lower() not in have_lower]
        log.info(
            "filter only-missing: %d -> %d (skipped %d with reports)",
            before,
            len(todo),
            before - len(todo),
        )

    fixable_ranges = {}
    if args.fixable_tsv and not args.no_fixable_tsv:
        fixable_path = Path(args.fixable_tsv)
        if fixable_path.exists():
            with fixable_path.open() as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) >= 4:
                        fname, n_dates_str, data_start, data_end = (
                            parts[0],
                            parts[1],
                            parts[2],
                            parts[3],
                        )
                        fixable_ranges[fname] = (data_start, data_end)
            log.info(
                "loaded %d fixed ranges from %s", len(fixable_ranges), args.fixable_tsv
            )
            # warn if stale (>7 days); user may want to refresh via /tmp/refresh_fixable.py
            import time as _t

            age_days = (_t.time() - fixable_path.stat().st_mtime) / 86400
            if age_days > 7:
                log.warning(
                    "fixable_tsv is %.1f days old; consider refreshing", age_days
                )
        else:
            log.warning("fixable_tsv not found: %s", args.fixable_tsv)
    elif args.no_fixable_tsv:
        log.info("fixable_tsv loading disabled by --no-fixable-tsv")

    # Adaptive scanning: now default (opt-out via --no-adaptive)
    if not args.no_adaptive:
        scan_input = sorted(set(todo))
        log.info(
            "adaptive: scanning %d factors for actual date ranges", len(scan_input)
        )
        factor_dates = _scan_factor_dates(scan_input)
        log.info(
            "adaptive: scanned %d factors, %d have data in parquet",
            len(scan_input),
            len(factor_dates),
        )
        # Merge fixable ranges into adaptive ranges (fixable tsv takes precedence)
        for f, (s, e) in fixable_ranges.items():
            factor_dates[f] = (s, e)
        log.info("adaptive + fixable: %d factors have known ranges", len(factor_dates))
        # Do NOT drop factors without data from todo — let them pass to CLI for proper error
        _adaptive_ranges = factor_dates
    else:
        _adaptive_ranges = {}
        log.info(
            "adaptive scanning disabled by --no-adaptive, using fixed --start/--end"
        )
    todo = todo[: args.chunk]
    log.info(
        "BATCH start n=%d workers=%d timeout=%d start=%s end=%s syms=%d",
        len(todo),
        args.workers,
        args.timeout,
        args.start,
        args.end,
        args.syms,
    )

    done = {"ok": 0, "no_data": 0, "no_data_in_range": 0, "fail": 0, "timeout": 0}
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:

        def _get_dates(f):
            if f in fixable_ranges:
                return fixable_ranges[f][0], fixable_ranges[f][1]
            if not args.no_adaptive and f in _adaptive_ranges:
                return _adaptive_ranges[f][0], _adaptive_ranges[f][1]
            return args.start, args.end

        futs = {}
        for f in todo:
            s, e = _get_dates(f)
            futs[ex.submit(run_one, f, s, e, args.syms, args.timeout)] = f
        for fut in as_completed(futs):
            factor, elapsed, rc, tail = fut.result()
            verdict = classify(rc, tail)
            tally_key = {
                "OK": "ok",
                "NO_DATA": "no_data",
                "NO_DATA_IN_RANGE": "no_data_in_range",
                "TIMEOUT": "timeout",
            }.get(verdict, "fail")
            done[tally_key] += 1
            log.info(
                "%-40s rc=%-4s t=%6.1fs verdict=%-18s | %s",
                factor,
                rc,
                elapsed,
                verdict,
                tail.replace("\\n", " ")[:160],
            )
            log.info(
                "totals ok=%d no_data=%d no_data_in_range=%d fail=%d timeout=%d elapsed=%.1fs",
                done["ok"],
                done["no_data"],
                done["no_data_in_range"],
                done["fail"],
                done["timeout"],
                time.time() - t_start,
            )
    log.info("DONE log=%s", log_path)
    print(
        f"FINISHED log={log_path} ok={done['ok']} no_data={done['no_data']} "
        f"no_data_in_range={done['no_data_in_range']} fail={done['fail']} "
        f"timeout={done['timeout']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

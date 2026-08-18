"""Adhoc batch runner: process a JSON list of factors and generate HTML reports.

Reads factor names from a JSON array file (default ``/tmp/analysis_v2_todo_factors.json``)
and runs ``scripts/adhoc/run_factor_report.py`` for each one in a parallel pool.
Each factor runs in its own ``uv run`` subprocess so FactorReport memory is freed.

Usage:
    uv run --no-sync python scripts/adhoc/run_factor_report_batch.py \
        [--input /tmp/analysis_v2_todo_factors.json] [--workers 4] [--timeout 240]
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("batch")

REPO = Path(__file__).resolve().parents[2]
RUNNER = REPO / "scripts" / "adhoc" / "run_factor_report.py"


def run_one(factor: str, timeout: int) -> tuple[str, float, int, str]:
    t0 = time.time()
    try:
        p = subprocess.run(
            ["uv", "run", "--no-sync", "python", str(RUNNER), factor],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return (factor, time.time() - t0, p.returncode, (p.stdout + p.stderr)[-400:])
    except subprocess.TimeoutExpired:
        return (factor, time.time() - t0, 124, "TIMEOUT")
    except Exception as e:
        return (factor, time.time() - t0, 1, repr(e))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="/tmp/analysis_v2_todo_factors.json")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--chunk", type=int, default=40)
    p.add_argument("--log", default=None)
    args = p.parse_args()

    log_path = (
        Path(args.log)
        if args.log
        else REPO / "logs" / f"factor_report_batch_{int(time.time())}.log"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_path)
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(fh)

    todo = json.loads(Path(args.input).read_text())
    todo = todo[: args.chunk]
    log.info(
        "batch start n=%d workers=%d timeout=%d", len(todo), args.workers, args.timeout
    )

    done = {"ok": 0, "fail": 0, "timeout": 0, "no_data": 0}
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, f, args.timeout): f for f in todo}
        for fut in as_completed(futs):
            factor, elapsed, rc, tail = fut.result()
            if rc == 0:
                verdict = "OK"
                done["ok"] += 1
            elif rc == 2:
                verdict = "NO_DATA"
                done["no_data"] += 1
            elif rc == 3:
                verdict = "ALL_NA"
                done["fail"] += 1
            elif rc == 124:
                verdict = "TIMEOUT"
                done["timeout"] += 1
            else:
                verdict = "FAIL"
                done["fail"] += 1
            log.info(
                "%-40s rc=%-4s t=%6.1fs verdict=%s | %s",
                factor,
                rc,
                elapsed,
                verdict,
                tail.replace("\n", " ")[:200],
            )
            log.info(
                "totals ok=%d fail=%d no_data=%d timeout=%d elapsed=%.1fs",
                done["ok"],
                done["fail"],
                done["no_data"],
                done["timeout"],
                time.time() - t_start,
            )
    log.info("DONE log=%s", log_path)
    print(
        f"FINISHED log={log_path} ok={done['ok']} fail={done['fail']} no_data={done['no_data']} timeout={done['timeout']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

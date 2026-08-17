#!/usr/bin/env python3
"""后台启动 fix_empty_factors.py 任务。"""

import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
args = sys.argv[1:]
category, start, end = args[0], args[1], args[2]
pool = args[3] if len(args) > 3 else "SMALL"

log_dir = ROOT / "logs" / "factor_batch"
log_dir.mkdir(parents=True, exist_ok=True)
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
log_path = log_dir / f"fix_empty_{category}_{start}_{end}_{ts}.log"
log_f = open(log_path, "w")

proc = subprocess.Popen(
    [str(ROOT / "scripts/diag/run_fix_empty_bg.sh"), category, start, end, pool],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    cwd=str(ROOT),
    start_new_session=True,
)
print(f"Launched: cat={category} {start}..{end} pool={pool} PID={proc.pid}")
print(f"Log: {log_path}")

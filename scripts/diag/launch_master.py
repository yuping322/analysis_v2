#!/usr/bin/env python3
"""后台启动 master_fix_runner.sh 串行执行多个 category 修复。"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
args = sys.argv[1:]
if len(args) < 3:
    print("Usage: launch_master.py <start> <end> <cat1> [cat2] [cat3] ... [workers=N]")
    sys.exit(1)

start, end = args[0], args[1]
cats = [a for a in args[2:] if not a.startswith("workers=")]
workers = "3"
for a in args[2:]:
    if a.startswith("workers="):
        workers = a.split("=", 1)[1]

log_dir = ROOT / "logs" / "factor_batch"
log_dir.mkdir(parents=True, exist_ok=True)

from datetime import datetime

ts = datetime.now().strftime("%Y%m%d_%H%M%S")
log_path = log_dir / f"master_{start}_{end}_{ts}.log"
log_f = open(log_path, "w")

env = os.environ.copy()
env["WORKERS"] = workers

proc = subprocess.Popen(
    ["bash", str(ROOT / "scripts/diag/master_fix_runner.sh"), start, end, *cats],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    cwd=str(ROOT),
    start_new_session=True,
    env=env,
)
print(f"Master launched: {start}..{end} cats={cats} workers={workers} PID={proc.pid}")
print(f"Log: {log_path}")

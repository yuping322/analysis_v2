#!/usr/bin/env python3
"""启动后台修复任务，用 Python subprocess 脱离当前会话。
用法: python3 scripts/diag/launch_bg.py <category> <start> <end> [workers]
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
category = sys.argv[1]
start = sys.argv[2]
end = sys.argv[3]
workers = sys.argv[4] if len(sys.argv) > 4 else "3"

log_dir = ROOT / "logs" / "factor_batch"
log_dir.mkdir(parents=True, exist_ok=True)

from datetime import datetime

ts = datetime.now().strftime("%Y%m%d_%H%M%S")
log_path = log_dir / f"fix_{category}_{start}_{end}_{ts}.log"
log_f = open(log_path, "w")

# 直接 fork 整个 bash 命令到独立进程组
proc = subprocess.Popen(
    [
        str(ROOT / "scripts/diag/run_fix_batch.sh"),
        category,
        start,
        end,
        workers,
    ],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    cwd=str(ROOT),
    start_new_session=True,
)
print(f"Launched: cat={category} {start}..{end} workers={workers} PID={proc.pid}")
print(f"Log: {log_path}")

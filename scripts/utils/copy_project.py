#!/usr/bin/env python3
"""
Copy project from nice-fiber worktree to current directory
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import os
import shutil
from pathlib import Path

def main():
    src_root = Path("/Users/fengzhi/Downloads/git2/analysis_v2/.kilo/worktrees/nice-fiber")
    dst_root = Path("/Users/fengzhi/Downloads/git2/analysis_v2")

    # Copy analysis_v2 package
    src_analysis = src_root / "analysis_v2"
    dst_analysis = dst_root / "analysis_v2"

    if dst_analysis.exists():
        shutil.rmtree(dst_analysis)

    shutil.copytree(src_analysis, dst_analysis)
    print(f"Copied analysis_v2 to {dst_analysis}")

    # Copy docs directory
    src_docs = src_root / "docs"
    dst_docs = dst_root / "docs"

    if dst_docs.exists():
        shutil.rmtree(dst_docs)

    if src_docs.exists():
        shutil.copytree(src_docs, dst_docs)
        print(f"Copied docs to {dst_docs}")

    # Copy validation scripts
    for script_name in ["run_validation.py", "run_validation_fixed.py", "run_validation_v2.py"]:
        src_script = src_analysis / "factors" / script_name
        dst_script = dst_analysis / "factors" / script_name

        if src_script.exists() and not dst_script.exists():
            shutil.copy(src_script, dst_script)
            print(f"Copied {script_name}")

    print("Done!")

if __name__ == "__main__":
    main()

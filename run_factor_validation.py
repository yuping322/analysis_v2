#!/usr/bin/env python3
"""Wrapper: delegates to analysis-v2 CLI."""
import sys
import subprocess
import shutil

if __name__ == "__main__":
    if shutil.which("analysis-v2") is None:
        print("Error: 'analysis-v2' CLI not found. Install it or use the original script directly.", file=sys.stderr)
        sys.exit(1)
    cmd = ["analysis-v2", "factor", "validate"] + sys.argv[1:]
    sys.exit(subprocess.call(cmd))

#!/usr/bin/env python3
"""Wrapper: delegates to analysis-v2 CLI."""
import sys
import subprocess
import shutil

if __name__ == "__main__":
    if shutil.which("analysis-v2") is None:
        print("Error: 'analysis-v2' CLI not found. Install it or use the original script directly.", file=sys.stderr)
        sys.exit(1)

    args = sys.argv[1:]
    for arg in args:
        if any(ch in arg for ch in (';', '|', '&&', '$', '`')):
            print(f"Error: unsafe argument: {arg}", file=sys.stderr)
            sys.exit(1)

    cmd = ["analysis-v2", "factor", "compute"] + args
    sys.exit(subprocess.call(cmd))

"""Build patched python-leveldb for macOS Python 3.12."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    print("=== Building patched python-leveldb for macOS ===")

    # check if already installed
    check = subprocess.run(
        [sys.executable, "-c", "import leveldb; print('ok')"],
        capture_output=True,
        text=True,
        check=False,
    )
    if check.returncode == 0:
        print("leveldb already works, no build needed.")
        return

    # try building from patched source
    patch_dir = Path("/tmp/leveldb_pypi/leveldb-0.201")
    if patch_dir.exists():
        print(f"Found patched source at {patch_dir}")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-build-isolation",
                str(patch_dir),
            ],
            check=True,
        )
    else:
        print(
            "No patched source found. Attempting direct build (may fail on Python 3.12)..."
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "leveldb==0.201"],
            check=False,
        )

    # verify
    verify = subprocess.run(
        [sys.executable, "-c", "import leveldb; print('leveldb', leveldb.__version__)"],
        capture_output=True,
        text=True,
        check=False,
    )
    if verify.returncode == 0:
        print(f"OK: {verify.stdout.strip()}")
    else:
        print("FAILED: leveldb import error. See instructions in README.")
        sys.exit(1)


if __name__ == "__main__":
    main()

"""
Backfill historical strategy CSVs by running predictor on all weekly factor files.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# Ensure project root is on path
ROOT = Path(__file__).parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis_v2.ml.v2.live.predictor import run, save_outputs


def backfill(data_dir: str | Path, strategy: str = "A"):
    data_path = Path(data_dir)
    files = sorted(data_path.glob("factors_*_all.csv"))
    logger.info(f"Found {len(files)} weekly factor files in {data_path}")

    count = 0
    for fpath in files:
        date_str = fpath.stem.replace("factors_", "").replace("_all", "")
        logger.info(f"[{count + 1}/{len(files)}] Processing {date_str}...")
        try:
            df_a, df_b, df_c = run(fpath)
            if strategy == "A":
                save_outputs(df_a, pd.DataFrame(), pd.DataFrame(), date_str)
            elif strategy == "B":
                save_outputs(pd.DataFrame(), df_b, pd.DataFrame(), date_str)
            elif strategy == "C":
                save_outputs(pd.DataFrame(), pd.DataFrame(), df_c, date_str)
            else:
                save_outputs(df_a, df_b, df_c, date_str)
            count += 1
        except Exception as e:
            logger.warning(f"Skipping {date_str}: {e}")

    logger.info(f"Done. Generated signal CSVs for {count} weeks.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir", default=None, help="Path to weekly factor files directory"
    )
    parser.add_argument("--strategy", default="A", choices=["A", "B", "C"])
    args = parser.parse_args()

    if args.data_dir:
        data_dir = args.data_dir
    else:
        from analysis_v2.ml.v2.live.predictor import DATA_DIR

        data_dir = DATA_DIR

    backfill(data_dir, args.strategy)

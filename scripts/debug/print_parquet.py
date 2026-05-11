#!/usr/bin/env python3
"""Print Parquet files to console (pretty table), CSV, or Markdown."""

import argparse
import sys
from pathlib import Path

import pandas as pd


def read_parquet(path: str, nrows: int | None) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        sys.exit(1)
    df = pd.read_parquet(p)
    if nrows is not None:
        df = df.head(nrows)
    return df


def print_info(df: pd.DataFrame, name: str) -> None:
    print(f"--- {name} ---")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    dtypes = ", ".join(f"{c}: {df[c].dtype!s}" for c in df.columns)
    print(f"Dtypes: {dtypes}")
    print()


def to_console(df: pd.DataFrame, max_rows: int, max_colwidth: int) -> None:
    pd.set_option("display.max_rows", max_rows)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    pd.set_option("display.max_colwidth", max_colwidth)
    print(df.to_string(index=False))
    print()


def to_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)
    print(f"CSV saved: {path}")


def to_markdown(df: pd.DataFrame, path: str | None) -> None:
    md = df.to_markdown(index=False, numalign="right", stralign="right")
    if path:
        Path(path).write_text(md)
        print(f"Markdown saved: {path}")
    else:
        print(md)


def _guess_output_path(parquet_path: str, ext: str) -> str:
    return str(Path(parquet_path).with_suffix(ext))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pretty-print Parquet files to console / CSV / Markdown."
    )
    parser.add_argument("file", help="Path to Parquet file")
    parser.add_argument("-n", "--nrows", type=int, help="Only print first N rows")
    parser.add_argument(
        "--max-rows", type=int, default=200, help="Max console rows (default 200)"
    )
    parser.add_argument(
        "--max-colwidth", type=int, default=50, help="Max column width (default 50)"
    )
    parser.add_argument(
        "--info", action="store_true", help="Print shape/dtypes only, no data"
    )

    out = parser.add_argument_group("output formats")
    out.add_argument(
        "--csv", nargs="?", const=None, help="Export to CSV (path, or auto-derived)"
    )
    out.add_argument(
        "--md", nargs="?", const=None, help="Export to Markdown (path, or auto-derived)"
    )

    args = parser.parse_args()

    df = read_parquet(args.file, args.nrows)
    name = args.file

    if args.info:
        print_info(df, name)
        return

    if not (args.csv or args.md):
        print_info(df, name)
        to_console(df, args.max_rows, args.max_colwidth)
        return

    if args.csv is not None:
        csv_path = args.csv if args.csv else _guess_output_path(args.file, ".csv")
        to_csv(df, csv_path)

    if args.md is not None:
        md_path = args.md if args.md else _guess_output_path(args.file, ".md")
        to_markdown(df, md_path)

    if args.csv is None and args.md is None:
        print_info(df, name)
        to_console(df, args.max_rows, args.max_colwidth)


if __name__ == "__main__":
    main()

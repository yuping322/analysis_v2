"""扫描因子缓存 (data_cache/factors/) 的真实数据区间，生成/刷新 fixable_factors.tsv。

输出: data_cache/temp/fixable_factors.tsv
格式: factor_name<TAB>coverage<TAB>data_start<TAB>data_end

常用选项:
  --output PATH    输出路径 (默认 data_cache/temp/fixable_factors.tsv)
  --min-dates N    最少日期数 (默认 10，避免稀疏条目)
  --all-factors    也输出 <10 日期的因子 (默认 False)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

REPO = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
FACTOR_CACHE = REPO / "data_cache" / "factors"

_argparser = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
_argparser.add_argument(
    "--output", default=str(REPO / "data_cache" / "temp" / "fixable_factors.tsv")
)
_argparser.add_argument("--min-dates", type=int, default=10)
_argparser.add_argument("--all-factors", action="store_true")


def _scan_parquet_for_factor_dates(all_reg: set[str]) -> dict[str, set[str]]:
    """每行 parquet 扫一次，只挑在 all_reg 里的列；用 duckdb 抽 one-count 检查列里是否有数据。"""
    factor_dates: dict[str, set[str]] = defaultdict(set)
    yr_dirs = sorted(
        d
        for d in FACTOR_CACHE.iterdir()
        if d.is_dir() and d.name.isdigit() and len(d.name) == 4
    )
    print(f"scanning {len(yr_dirs)} years: {[y.name for y in yr_dirs]}")
    for yr in yr_dirs:
        for ddir in sorted(yr.iterdir()):
            if not ddir.is_dir() or not ddir.name.startswith("20"):
                continue
            for pf in sorted(ddir.glob("*.parquet")):
                try:
                    schema = pq.read_schema(str(pf))
                    cols = [c for c in schema.names if c in all_reg]
                    if not cols:
                        continue
                    sample = duckdb.sql(
                        f"SELECT COUNT(*) FROM read_parquet('{pf}') WHERE \"{cols[0]}\" IS NOT NULL"
                    ).fetchone()[0]
                    if sample > 0:
                        for c in cols:
                            factor_dates[c].add(ddir.name)
                except Exception:
                    pass
    return factor_dates


def _diff_old_new(out: list[tuple], output: Path) -> None:
    new_set = {r[0] for r in out}
    if not output.exists():
        print(f"NEW fixable: {len(new_set)}  (no prior file to diff)")
        return
    old_set: set[str] = set()
    old_map: dict[str, tuple[str, str]] = {}
    with output.open() as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if parts:
                old_set.add(parts[0])
            if len(parts) >= 4:
                old_map[parts[0]] = (parts[2], parts[3])
    print(f"OLD fixable: {len(old_set)}")
    print(f"NEW fixable: {len(new_set)}")
    print(f"  new (added): {len(new_set - old_set)}")
    print(f"  disappeared (removed/changed): {len(old_set - new_set)}")
    print(f"  intersection: {len(old_set & new_set)}")
    new_map = {r[0]: (r[2], r[3]) for r in out}
    matches = sum(1 for f in old_set & new_set if new_map[f] == old_map.get(f))
    print(f"  date range matches: {matches}")
    print(f"  date range changes: {len(old_set & new_set) - matches}")


def main() -> None:
    from analysis_v2.factors import FactorRegistry

    args = _argparser.parse_args()
    output = Path(args.output)
    all_reg = set(FactorRegistry.list_factors())
    factor_dates = _scan_parquet_for_factor_dates(all_reg)
    out: list[tuple] = []
    for f in all_reg:
        dates = sorted(factor_dates.get(f, set()))
        if len(dates) >= args.min_dates:
            out.append((f, len(dates), dates[0], dates[-1]))
    if args.all_factors:
        for col in set(factor_dates) - all_reg:
            dates = sorted(factor_dates[col])
            if len(dates) >= args.min_dates:
                out.append((col, len(dates), dates[0], dates[-1]))
    _diff_old_new(out, output)
    with output.open("w") as fh:
        for name, cov, s, e in sorted(out):
            fh.write(f"{name}\t{cov}\t{s}\t{e}\n")
    print(f"WROTE {output} with {len(out)} entries")


if __name__ == "__main__":
    main()

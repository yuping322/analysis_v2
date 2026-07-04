"""因子 Parquet 合并工具 — 将日期分组的因子 parquet 合并为 consolidated 格式。

这个模块将 data_cache/factors/<year>/<date>/ 中的多文件因子面板
合并为单文件格式，输出到 data_cache/factors/consolidated/<year>/factors_YYYYMMDD.parquet。

用法（CLI）:
    uv run python -m analysis_v2.factor_batch.consolidation.merge \\
        --factor-root data_cache/factors \\
        --output-dir data_cache/factors/consolidated \\
        --start-date 2024-01-01 --end-date 2024-12-31

作为模块导入:
    from analysis_v2.factor_batch.consolidation import merge_factors
    merge_factors(["--factor-root", ..., "--output-dir", ...])
"""

from analysis_v2.factor_batch.consolidation.merge import main as merge_factors

__all__ = ["merge_factors"]

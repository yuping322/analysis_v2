"""DimScoreCache — 13 维 z-score 逐日缓存层.

存储: data_cache/dim_scores/{year}/{date}.parquet
格式: index=symbol (lowercase), columns=13 维 (float z-score)

API:
    cache = DimScoreCache()
    smb = cache.get("小盘SMB(SMB)", "2024-01-01", "2026-07-01")
    scores = cache.get_many(["小盘SMB", "现金流"], "2024-01-01", "2026-07-01")
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.config import CACHE_DIR

FACTORS_DIR = CACHE_DIR.parent / "data_cache/ml_data/factors_all"
# 如果没有外部 CACHE_DIR, fallback
try:
    ROOT = CACHE_DIR.parent
except NameError:
    ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
    FACTORS_DIR = ROOT / "data_cache/ml_data/factors_all"

DIM_SCORE_DIR = CACHE_DIR / "dim_scores" if "CACHE_DIR" in dir() else ROOT / "data_cache/dim_scores"


def _get_dimension_mapping():
    from analysis_v2.evaluation.statistics.dimension_mapping import (
        batch_map_precise,
        get_all_dims,
    )
    return batch_map_precise, get_all_dims


def _get_dims_all():
    _, get_all_dims = _get_dimension_mapping()
    return get_all_dims()


DIMS_ALL = _get_dims_all()


class DimScoreCache:
    """13 维 z-score 逐日缓存.

    懒加载: 首次 get() 时才算缺失日.
    全量: 调用 build_all() 补齐全部区间.
    """

    def __init__(self) -> None:
        self._cache_dir = Path(str(DIM_SCORE_DIR))
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._loaded: dict[str, pd.DataFrame] = {}  # "dim_name" → DataFrame(date×symbol)

    # ── 内部构建 (单日 z-score) ──

    def _compute_single_day(self, date_str: str) -> pd.DataFrame | None:
        """计算某一天的 13 维 z-score."""
        year = date_str[:4]
        path = FACTORS_DIR / year / f"factors_{date_str.replace('-','')}.parquet"
        if not path.exists():
            return None
        df = pd.read_parquet(path)
        df.columns = [c.strip().lower() for c in df.columns]
        if "symbol" not in df.columns:
            return None
        df.index = df["symbol"].astype(str).str.lower()

        # 精确映射
        batch_map_precise, _ = _get_dimension_mapping()
        factor_names = [c for c in df.columns if c not in ("symbol", "date")]
        batch_map_precise, _ = _get_dimension_mapping()
        mapping = batch_map_precise(factor_names)

        # 逐维 z-score
        result = pd.DataFrame(index=df.index, columns=DIMS_ALL, dtype=float)
        result[:] = np.nan

        for dim in DIMS_ALL:
            cols = [c for c, ds in mapping.items() if ds and ds[0] == dim and c in df.columns]
            if not cols:
                continue
            sub = df[cols].apply(pd.to_numeric, errors="coerce")
            z = sub.sub(sub.mean(axis=0), axis=1).div(
                sub.std(axis=0).replace(0, float("nan")), axis=1
            )
            z = z.clip(-3, 3)
            result[dim] = z.mean(axis=1)
        return result.fillna(0)

    def _cache_path(self, date_str: str) -> Path:
        year = date_str[:4]
        self._cache_dir.joinpath(year).mkdir(parents=True, exist_ok=True)
        return self._cache_dir / year / f"{date_str.replace('-','')}.parquet"

    def _ensure_day(self, date_str: str) -> bool:
        """确保某天的 dim_scores 已缓存."""
        cp = self._cache_path(date_str)
        if cp.exists():
            return True
        scores = self._compute_single_day(date_str)
        if scores is None:
            return False
        scores.to_parquet(cp)
        return True

    # ── 公共 API ──

    def get(self, dim_name: str, start: str, end: str) -> pd.DataFrame:
        """获取一个维度的时序面板 → DataFrame(date×symbol)."""
        # 对 dim_name 做消歧: 支持简写
        dim = self._resolve_dim(dim_name)
        if dim is None:
            raise ValueError(f"未知维度名: {dim_name}, 可选: {DIMS_ALL}")

        # 计算日期范围
        dates = pd.date_range(start, end, freq="D")
        panels: list[pd.DataFrame] = []
        for d in dates:
            ds = d.strftime("%Y-%m-%d")
            if self._ensure_day(ds):
                cp = self._cache_path(ds)
                day_df = pd.read_parquet(cp)
                if dim in day_df.columns:
                    series = day_df[dim].rename(ds)
                    panels.append(pd.DataFrame(series).T)
        if not panels:
            return pd.DataFrame()
        result = pd.concat(panels)
        result.index = pd.to_datetime(result.index)
        return result.sort_index()

    def get_many(self, dim_names: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
        """批量获取多个维度的面板."""
        return {d: self.get(d, start, end) for d in dim_names}

    def build_all(self, start: str | None = None, end: str | None = None) -> int:
        """全量构建缺失缓存, 返回新生成天数."""
        import os
        # 扫描 factors_all 获得所有可用日期
        all_dates = set()
        for year_dir in sorted(FACTORS_DIR.iterdir()):
            if not year_dir.is_dir() or not year_dir.name.isdigit():
                continue
            for f in sorted(year_dir.glob("factors_*.parquet")):
                ds = f.stem.replace("factors_", "")
                all_dates.add(f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}")

        count = 0
        for ds in sorted(all_dates):
            if start and ds < start:
                continue
            if end and ds > end:
                continue
            cp = self._cache_path(ds)
            if not cp.exists():
                if self._ensure_day(ds):
                    count += 1
                    if count % 100 == 0:
                        print(f"  dim score built: {ds} (累计 {count})")
        return count

    @staticmethod
    def list_dims() -> list[str]:
        return list(DIMS_ALL)

    @staticmethod
    def _resolve_dim(name: str) -> str | None:
        name_lower = name.lower().strip()
        for d in DIMS_ALL:
            if name_lower in d.lower():
                return d
        return None


def cli_build(start: str | None = None, end: str | None = None) -> int:
    """CLI 入口: 构建 dim_scores 缓存."""
    cache = DimScoreCache()
    n = cache.build_all(start=start, end=end)
    return n


def cli_export(dim: str, start: str, end: str, output: str | None = None) -> None:
    """CLI 入口: 导出某维度 z-score 为 CSV."""
    cache = DimScoreCache()
    df = cache.get(dim, start, end)
    if df.empty:
        print(f"无数据: {dim} {start} ~ {end}")
        return
    if output:
        df.to_csv(output)
        print(f"导出: {output} ({df.shape})")
    else:
        print(df.head(10).to_string())

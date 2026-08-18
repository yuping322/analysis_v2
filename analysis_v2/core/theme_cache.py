"""主题验证缓存管理 — ALL data written to parquet/json, READ from cache by default.

Design principle: "都写到数据里。缓存到文件中。以后都从文件拿。"

Every CLI command writes its results to cache files.
Every CLI command reads from cache files by default.
Use --refresh to force recompute.

Caching strategy:
  - Structured data → Parquet (DataFrame)
  - Summary/metrics → JSON (dict)
  - Both written simultaneously for flexibility

Cache location:
  Primary:   data_cache/cache/theme/     (stable)
  Fallback:  data_cache/temp/theme/      (backward compat)

CLI conventions:
  Every command defaults to reading cache.
  --refresh flag overrides cache and forces recompute.
  --json flag outputs structured JSON.

缓存结构:
  data_cache/cache/theme/
  ├── theme_list.json           # theme list 缓存
  ├── theme_config.json         # Stage 1 摘要
  ├── market_data.json          # Stage 2 摘要
  ├── synergy.parquet           # Stage 3 结构化结果
  ├── event_study.parquet       # Stage 4 结构化结果
  ├── attribution_summary.json  # Stage 5 摘要
  ├── attribution_verify.json   # attribution verify 缓存
  ├── attribution_report.json   # attribution report 缓存
  ├── latest_verify_result.json # theme verify 完整结果缓存
  └── _meta.json                # 各阶段生成时间

Usage:
    from analysis_v2.core.theme_cache import (
        cached_or_compute, get_dict, set_dict,
        get_dataframe, set_dataframe, is_cached,
        get_meta, mark_refreshed, invalidate,
        CACHE_DIR, CACHE_TS, cache_file_path,
    )

    # Default: read from cache
    result = cached_or_compute("stage_name", force_refresh=False, compute_fn=my_fn)
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import TEMP_DIR
from .config import THEME_CACHE_DIR as _BASE_CACHE

logger = logging.getLogger(__name__)

# ── Primary cache location (stable, persistent) ─────────────────
CACHE_DIR: Path = _BASE_CACHE

# ── Fallback for backward compatibility ─────────────────────────
_OLD_CACHE_DIR: Path = TEMP_DIR / "theme"


def _ensure_dirs() -> None:
    """Ensure all cache directories exist."""
    for d in [CACHE_DIR, _OLD_CACHE_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def cache_file_path(stage: str, ext: str = "json") -> Path:
    """Return the expected cache file path (primary location)."""
    return CACHE_DIR / f"{stage}.{ext}"


def get_dataframe(stage: str) -> Any:
    """从 parquet 缓存读取 stage 数据。不存在 / 损坏返回 None。"""
    import pandas as pd

    for base_dir in [CACHE_DIR, _OLD_CACHE_DIR]:
        fp = base_dir / f"{stage}.parquet"
        if fp.exists():
            try:
                return pd.read_parquet(fp)
            except Exception as e:
                logger.debug("theme_cache: failed to read %s: %s", fp, e)
                return None
    return None


def set_dataframe(stage: str, df: Any) -> None:
    """写入 stage 的 parquet 缓存（写入新旧两个位置）。"""
    _ensure_dirs()

    # Primary location
    fp = CACHE_DIR / f"{stage}.parquet"
    df.to_parquet(fp, index=False)
    logger.debug("theme_cache: wrote %s (%d rows)", fp, len(df))

    # Fallback location
    try:
        old_fp = _OLD_CACHE_DIR / f"{stage}.parquet"
        df.to_parquet(old_fp, index=False)
    except Exception:
        pass


def get_dict(stage: str) -> dict | None:
    """从 JSON 缓存读取 stage 摘要。不存在 / 损坏返回 None。"""
    for base_dir in [CACHE_DIR, _OLD_CACHE_DIR]:
        fp = base_dir / f"{stage}.json"
        if fp.exists():
            try:
                return json.loads(fp.read_text())
            except Exception as e:
                logger.debug("theme_cache: failed to read %s: %s", fp, e)
                return None
    return None


def set_dict(stage: str, data: dict) -> None:
    """写入 stage 的 JSON 摘要（写入新旧两个位置）。"""
    _ensure_dirs()
    content = json.dumps(data, indent=2, ensure_ascii=False)

    # Primary
    fp = CACHE_DIR / f"{stage}.json"
    fp.write_text(content)
    logger.debug("theme_cache: wrote %s", fp)

    # Fallback
    try:
        old_fp = _OLD_CACHE_DIR / f"{stage}.json"
        old_fp.parent.mkdir(parents=True, exist_ok=True)
        old_fp.write_text(content)
    except Exception:
        pass


def is_cached(stage: str) -> bool:
    """检查 stage 是否有缓存（在新旧位置都查找）。"""
    for base_dir in [CACHE_DIR, _OLD_CACHE_DIR]:
        p = base_dir / f"{stage}.parquet"
        j = base_dir / f"{stage}.json"
        if p.exists() or j.exists():
            return True
    return False


def mark_refreshed(stage: str) -> None:
    """记录 stage 的刷新时间到 _meta.json（写入新旧两个位置）。"""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for base_dir in [CACHE_DIR, _OLD_CACHE_DIR]:
        fp = base_dir / "_meta.json"
        base_dir.mkdir(parents=True, exist_ok=True)
        meta: dict = {}
        if fp.exists():
            try:
                meta = json.loads(fp.read_text())
            except Exception:
                meta = {}
        meta[stage] = ts
        fp.write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def get_meta() -> dict[str, str]:
    """读取全部缓存的最近刷新时间（合并新旧位置）。"""
    meta: dict[str, str] = {}
    for base_dir in [CACHE_DIR, _OLD_CACHE_DIR]:
        fp = base_dir / "_meta.json"
        if fp.exists():
            try:
                meta.update(json.loads(fp.read_text()))
            except Exception:
                pass
    return meta


def invalidate(stage: str | None = None) -> None:
    """删除指定 stage 的缓存，stage=None 则清空全部主题缓存。"""
    import shutil

    for base_dir in [CACHE_DIR, _OLD_CACHE_DIR]:
        if not base_dir.exists():
            continue
        if stage:
            for ext in [".parquet", ".json"]:
                fp = base_dir / f"{stage}{ext}"
                if fp.exists():
                    fp.unlink()
        # Clear contents but keep directory
        elif base_dir.exists():
            for item in base_dir.iterdir():
                if item.is_file():
                    item.unlink()
                elif item.is_dir():
                    shutil.rmtree(item)
    if stage:
        logger.info("theme_cache: invalidated stage '%s'", stage)
    else:
        logger.info("theme_cache: invalidated all caches")


def CACHE_TS(stage: str) -> str:
    """Return the cache timestamp for a stage, or empty string."""
    meta = get_meta()
    return meta.get(stage, "")


def cached_or_compute(
    stage: str,
    force_refresh: bool,
    compute_fn: Callable,
    *args,
    **kwargs,
):
    """缓存优先模式 — 默认从缓存读，--refresh 时重新计算并写缓存。

    This is the unified entry point for ALL stage computations.
    Every CLI command MUST use this pattern:

        result = cached_or_compute("my_stage", args.refresh, my_fn, arg1, arg2)

    Args:
        stage: Unique stage name for this computation.
        force_refresh: If True, skip cache and recompute.
        compute_fn: Function to compute the result.
        *args, **kwargs: Passed to compute_fn.

    Returns:
        The computed or cached result (dict or DataFrame).
    """
    if not force_refresh:
        # Try parquet first (more structured)
        df = get_dataframe(stage)
        if df is not None:
            logger.info(
                "theme_cache: cache HIT for '%s' (%d rows)",
                stage,
                len(df) if hasattr(df, "__len__") else -1,
            )
            mark_refreshed(stage)
            return df

        # Fallback to JSON summary
        cached_dict = get_dict(stage)
        if cached_dict is not None:
            logger.info("theme_cache: cache HIT for '%s' (json summary)", stage)
            mark_refreshed(stage)
            return cached_dict

    logger.info("theme_cache: cache MISS for '%s', computing...", stage)
    result = compute_fn(*args, **kwargs)

    # Write to cache based on result type
    if isinstance(result, dict):
        set_dict(stage, result)
    else:
        import pandas as pd

        if isinstance(result, pd.DataFrame):
            set_dataframe(stage, result)
        else:
            logger.warning(
                "theme_cache: unknown result type %s, storing as json",
                type(result).__name__,
            )
            try:
                data = {"result": str(result)}
                set_dict(stage, data)
            except Exception:
                pass

    mark_refreshed(stage)
    return result

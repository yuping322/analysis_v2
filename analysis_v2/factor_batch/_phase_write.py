"""因子写入阶段

从 pipeline.py 拆分 — 纯移动，不改行为。

包含:
- Phase 4: 归一化 & 写入 (_phase4_normalize_write)
- Phase 5: 后处理 (_apply_postprocess)
- Phase 6: 慢变因子回填 (_phase6_backfill)
- 写入工具: _write_factor_result, _write_factors_merge
- 检查工具: _get_existing_cols, _filter_existing_factors
"""

from __future__ import annotations

import glob as _glob
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pyarrow.parquet as pq

from analysis_v2.schemas.factor_schemas import FACTOR_BASE_SCHEMA

from ..core.config import FACTOR_CACHE_DIR
from ..core.store.normalize import normalize_for_storage
from ..core.store.parquet import write_atomic_parquet
from ._audit import _detect_nan_columns, _detect_sparse_columns, _write_audit_log
from ._pipeline_helpers import get_write_lock
from .data_normalize import normalize_factors_cross_sectional
from .types import BatchConfig, BatchResult

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 写入核心
# ═══════════════════════════════════════════════════════════════


# 新写入列数低于旧文件此比例时视为"瘦身覆盖"，改为写 _partial 路径
# 防止增量任务只注册少量因子时把 100+ 列的 factors_<category>.parquet 覆盖成 3 列。
_THIN_OVERWRITE_RATIO = 0.5


def _partial_write_path(file_path: str) -> str:
    """生成护栏重定向路径：_partial_factors_<cat>_<ts>_<pid>.parquet（前导下划线）。

    读侧 glob 模式是 "factors_*.parquet"，前导下划线保证 partial 文件
    不会被 FactorCache 当成正式组文件读取。

    文件名带 pid：秒级时间戳在多进程并发触发同一护栏时会撞名
    （如两个 factor compute 进程同一秒都命中小宇宙护栏），撞名会让
    第二个进程的 os.replace 静默覆盖第一个进程刚写的 partial 文件，
    白白丢掉一份因子结果。
    """
    ts = time.strftime("%Y%m%d_%H%M%S")
    stem = os.path.basename(file_path).replace(".parquet", "")
    return os.path.join(
        os.path.dirname(file_path), f"_partial_{stem}_{ts}_{os.getpid()}.parquet"
    )


def _resolve_guarded_write_path(
    file_path: str, new_factor_cols: set[str]
) -> tuple[str, int, int]:
    """若目标 parquet 已存在且新列数显著少于旧列数，改为 _partial 路径。

    返回 (target_path, old_factor_count, new_factor_count)。
    - target_path == file_path 表示可直接覆盖写（安全）
    - target_path 为 _partial 路径表示瘦身覆盖场景，原始文件保留
    """
    if not os.path.exists(file_path):
        return file_path, 0, len(new_factor_cols)
    try:
        old_cols = set(pq.ParquetFile(file_path).schema_arrow.names)
    except Exception:
        return file_path, 0, len(new_factor_cols)
    old_factor_cols = {c for c in old_cols if c not in ("date", "symbol")}
    if not old_factor_cols or not new_factor_cols:
        return file_path, len(old_factor_cols), len(new_factor_cols)
    if len(new_factor_cols) >= int(len(old_factor_cols) * _THIN_OVERWRITE_RATIO):
        return file_path, len(old_factor_cols), len(new_factor_cols)
    return _partial_write_path(file_path), len(old_factor_cols), len(new_factor_cols)


def _write_factor_result(
    df: pd.DataFrame,
    file_path: str,
) -> None:
    normalized = normalize_for_storage(
        df,
        schema=FACTOR_BASE_SCHEMA,
        primary_key=["symbol", "date"],
        preserve_extra=True,
    )
    new_factor_cols = {c for c in normalized.columns if c not in ("date", "symbol")}
    target, old_n, new_n = _resolve_guarded_write_path(file_path, new_factor_cols)
    if target != file_path:
        logger.warning(
            "Thin overwrite guard: existing %s has %d factor cols, "
            "new has %d (< %.0f%%). Redirecting write to %s",
            os.path.basename(file_path),
            old_n,
            new_n,
            _THIN_OVERWRITE_RATIO * 100,
            os.path.basename(target),
        )
    write_atomic_parquet(normalized, target, schema=FACTOR_BASE_SCHEMA)
    _write_audit_log(
        "factor_write",
        {
            "path": target,
            "rows": len(normalized),
            "factor_cols": len(new_factor_cols),
            "redirected": target != file_path,
        },
    )


# ═══════════════════════════════════════════════════════════════
# Phase 4: 最终归一化 & 写入
# ═══════════════════════════════════════════════════════════════


def _phase4_normalize_write(
    config: BatchConfig,
    dates: list[str],
    result: BatchResult,
    output_dir: str,
) -> None:
    """Phase 4: 读盘 → 归一化 → 写盘。"""
    if not dates:
        return

    s3_read = 0.0
    s3_normalize = 0.0
    s3_write = 0.0
    s3_nan_detect = 0.0
    _lock = threading.Lock()

    def _process_one_date(date: str) -> tuple[str, int, float, float, float, float]:
        date_dir = os.path.join(output_dir, date[:4], date)
        file_count = 0
        _read = 0.0
        _norm = 0.0
        _write = 0.0
        _nan = 0.0

        if not os.path.isdir(date_dir):
            return date, 0, 0.0, 0.0, 0.0, 0.0
        t = time.time()
        entries = [
            (p, pd.read_parquet(p))
            for p in _glob.glob(os.path.join(date_dir, "*.parquet"))
            # _partial_* 是护栏重定向的暂存文件，不参与归一化/回写
            if not os.path.basename(p).startswith("_partial_")
        ]
        _read = time.time() - t

        for path_or_category, df in entries:
            try:
                if "date" not in df.columns or "symbol" not in df.columns:
                    continue

                parquet_file = str(path_or_category)
                factor_cols = [c for c in df.columns if c not in ("date", "symbol")]
                if not factor_cols:
                    continue

                t = time.time()

                # 列消歧：data_normalize 已做基础归一化，此处只做别名去重。
                # 名称归一化后冲突的变体（如 gross_profit_ttm vs grossprofitt tm），
                # 保留非 NaN 最多的列，避免字母序碰巧留下全 NaN 变体。
                groups: dict[str, list[str]] = {}
                for c in sorted(factor_cols):
                    groups.setdefault(c.lower().replace("_", ""), []).append(c)
                dedup_cols: list[str] = ["date", "symbol"]
                for key, variants in groups.items():
                    if len(variants) == 1:
                        dedup_cols.append(variants[0])
                        continue
                    best = max(variants, key=lambda c: int(df[c].notna().sum()))
                    dropped = [v for v in variants if v != best]
                    logger.info(
                        "[%s] dedup %s: keep %s (non-NaN %d), drop %s",
                        date,
                        key,
                        best,
                        int(df[best].notna().sum()),
                        dropped,
                    )
                    dedup_cols.append(best)

                processed = df
                if len(dedup_cols) < len(processed.columns):
                    processed = processed.loc[:, dedup_cols]

                if config.normalize_method != "none":
                    processed = normalize_factors_cross_sectional(
                        processed,
                        method=config.normalize_method,
                    )
                _norm += time.time() - t

                try:
                    t = time.time()
                    # 原子写：先写 .tmp 再 rename，避免写过程中崩溃损坏 parquet
                    processed = normalize_for_storage(
                        processed,
                        schema=FACTOR_BASE_SCHEMA,
                        primary_key=["symbol", "date"],
                        preserve_extra=True,
                    )
                    # 原地回写，不走瘦身护栏：本阶段内容源自同一文件
                    # （新列集 ⊆ 旧列集），去重已按非 NaN 最多保留变体，
                    # 回写是持久化去重的唯一途径；重定向只会累积 _partial 垃圾。
                    write_atomic_parquet(
                        processed, parquet_file, schema=FACTOR_BASE_SCHEMA
                    )
                    _write += time.time() - t

                    t = time.time()
                    nan_cols = _detect_nan_columns(
                        date,
                        parquet_file,
                        {c for c in processed.columns if c not in ("date", "symbol")},
                    )
                    _nan += time.time() - t
                    if nan_cols:
                        logger.warning(
                            "[%s] %d all-NaN columns remain after compute: %s",
                            date,
                            len(nan_cols),
                            sorted(nan_cols)[:10],
                        )
                except Exception as e:
                    logger.warning("Write failed for %s: %s", parquet_file, e)

                file_count += 1
            except Exception as e:
                logger.warning(
                    "Phase 4: %s normalize failed: %s",
                    date,
                    e,
                )

        return date, file_count, _read, _norm, _write, _nan

    workers = min(len(dates), (os.cpu_count() or 4), 8)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_process_one_date, date) for date in dates]
        for fut in futures:
            date, file_count, _r, _n, _w, _nan = fut.result()
            with _lock:
                s3_read += _r
                s3_normalize += _n
                s3_write += _w
                s3_nan_detect += _nan
            logger.info("Phase 4: %s done (%d files)", date, file_count)

    result.phase_timings["stage3_write/read"] = s3_read
    result.phase_timings["stage3_write/normalize"] = s3_normalize
    result.phase_timings["stage3_write/write"] = s3_write
    result.phase_timings["stage3_write/nan_detect"] = s3_nan_detect
    logger.info("Phase 4 done: normalized %d date directories", len(dates))


# ═══════════════════════════════════════════════════════════════
# Phase 5: 后处理
# ═══════════════════════════════════════════════════════════════


def _apply_postprocess(
    config: BatchConfig,
    dates: list[str],
    output_dir: str,
    result: BatchResult,
) -> None:
    """后处理：winsorize / demean"""
    pp = config.postprocess
    if not pp:
        return

    def factor_cols(df):
        return [c for c in df.columns if c not in ("date", "symbol")]

    s2post_read = 0.0
    s2post_compute = 0.0
    s2post_write = 0.0

    for i, date in enumerate(dates):
        t_date = time.time()
        file_count = 0

        date_dir = os.path.join(output_dir, date[:4], date)
        if not os.path.isdir(date_dir):
            logger.info("Phase 5: %s skipped (no dir) [%d/%d]", date, i + 1, len(dates))
            continue
        for parquet_file in _glob.glob(os.path.join(date_dir, "*.parquet")):
            try:
                t = time.time()
                df = pd.read_parquet(parquet_file)
                s2post_read += time.time() - t
                if df.empty:
                    continue

                t = time.time()
                if pp.get("winsorize"):
                    for col in factor_cols(df):
                        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
                        df[col] = df[col].clip(lo, hi)
                if pp.get("demean"):
                    for col in factor_cols(df):
                        df[col] = df[col] - df[col].mean()
                s2post_compute += time.time() - t

                t = time.time()
                df = normalize_for_storage(
                    df,
                    schema=FACTOR_BASE_SCHEMA,
                    primary_key=["symbol", "date"],
                    preserve_extra=True,
                )
                write_atomic_parquet(df, parquet_file, schema=FACTOR_BASE_SCHEMA)
                s2post_write += time.time() - t
                file_count += 1
            except Exception as e:
                logger.warning(
                    "Phase 5: %s postprocess failed for %s: %s",
                    date,
                    parquet_file,
                    e,
                )
        logger.info(
            "Phase 5: %s done (%d files, %.1fs) [%d/%d]",
            date,
            file_count,
            time.time() - t_date,
            i + 1,
            len(dates),
        )

    result.phase_timings["stage2_postprocess/read"] = s2post_read
    result.phase_timings["stage2_postprocess/compute"] = s2post_compute
    result.phase_timings["stage2_postprocess/write"] = s2post_write
    logger.info("Phase 5 done: postprocess applied")


# ═══════════════════════════════════════════════════════════════
# 运维检测: 损坏 parquet / 别名消歧
# ═══════════════════════════════════════════════════════════════


def _get_existing_cols(
    date: str, output_dir: str, exclude_nan: bool = True
) -> tuple[set, set, bool]:
    """检查日期对应的已有 parquet 文件，返回 (existing_cols, nan_cols, is_corrupted)。

    遍历 factors.parquet + factors_*.parquet 合并结果。
    exclude_nan=True 时 all-NaN 列不视为"已存在"。
    损坏的 parquet 自动重命名。
    """
    date_dir = os.path.join(output_dir, date[:4], date)
    if not os.path.isdir(date_dir):
        return set(), set(), False

    all_cols: set = set()
    all_nan: set = set()
    seen_corrupted = False
    for parquet_file in _glob.glob(os.path.join(date_dir, "*.parquet")):
        # _partial_* 是护栏重定向的暂存文件（小宇宙/瘦身覆盖），不代表该日期
        # 因子已完整计算——若计入 existing_cols 会让增量运行跳过重算，令正式
        # factors_*.parquet 永远补不齐这些列（与读侧 glob 语义保持一致）。
        if os.path.basename(parquet_file).startswith("_partial_"):
            continue
        try:
            pf = pq.ParquetFile(parquet_file)
            cols = set(pf.schema_arrow.names) - {"date", "symbol"}
            if pf.metadata.num_row_groups > 0:
                pf.read_row_group(0, columns=list(cols)[:1] if cols else None)
        except FileNotFoundError:
            continue
        except Exception as e:
            corrupted_path = parquet_file + f".corrupted.{int(time.time())}.parquet"
            try:
                os.replace(parquet_file, corrupted_path)
                logger.warning(
                    "[%s] Corrupted parquet renamed to %s: %s", date, corrupted_path, e
                )
                _write_audit_log(
                    "corrupted_parquet",
                    {
                        "date": date,
                        "original": parquet_file,
                        "renamed_to": corrupted_path,
                        "error": str(e),
                    },
                )
            except Exception:
                logger.error(
                    "[%s] Rename failed for corrupted %s",
                    date,
                    parquet_file,
                )
            seen_corrupted = True
            continue

        if exclude_nan and cols:
            nan_cols = _detect_nan_columns(date, parquet_file, cols)
            sparse_cols = _detect_sparse_columns(date, parquet_file, cols)
            bad_cols = nan_cols | sparse_cols
            all_cols.update(c for c in cols if c not in bad_cols)
            all_nan.update(bad_cols)
        else:
            all_cols.update(cols)

    return all_cols, all_nan, seen_corrupted


def _filter_existing_factors(
    factors: list[str],
    date: str,
    fg_name: str,
    output_dir: str,
) -> list[str]:
    """按列级别检查已有数据，只返回尚未计算的因子。

    委托 _get_existing_cols（基于 Parquet metadata statistics），
    避免重读数据采样导致的脆弱 NaN 检测和文件损坏时跳过全量计算的风险。
    """
    existing_cols, _, _ = _get_existing_cols(date, output_dir, exclude_nan=True)
    return [f for f in factors if f not in existing_cols]


# ═══════════════════════════════════════════════════════════════
# 写入工具
# ═══════════════════════════════════════════════════════════════


def _write_factors_merge(
    df: pd.DataFrame,
    date: str,
    category: str,
    result: BatchResult | None,
    output_dir: str | None = None,
) -> None:
    """将因子 DataFrame 写入 parquet 文件，与已有数据合并。

    如果目标文件已存在且有不在 df 中的列，先读取已有数据 merge 进去
    再写入，避免增量模式下覆写丢列。
    """
    if output_dir is None:
        output_dir = str(FACTOR_CACHE_DIR)

    year = date[:4]
    date_dir = os.path.join(output_dir, year, date)
    os.makedirs(date_dir, exist_ok=True)

    file_name = (
        f"factors_{category}.parquet" if category != "factors" else "factors.parquet"
    )
    file_path = os.path.join(date_dir, file_name)

    # 小宇宙护栏：目标文件不存在时，pool 运行 (行数远少于全市场)
    # 直写会让该日期文件看起来"完整"，后续运行把它当全量数据跳过。
    # 重定向到 _partial 路径（前导下划线，读侧 glob 不可见），
    # 由全量运行正规建立首版文件。
    min_new_file_rows = 1000
    if not os.path.exists(file_path) and 0 < len(df) < min_new_file_rows:
        partial_path = _partial_write_path(file_path)
        logger.warning(
            "Small-universe guard: %s does not exist and new df has only %d rows "
            "(< %d). Redirecting write to %s",
            os.path.basename(file_path),
            len(df),
            min_new_file_rows,
            os.path.basename(partial_path),
        )
        file_path = partial_path

    lock = get_write_lock(file_path)
    with lock:
        write_df = df
        target_path = file_path
        merge_failed = False
        if os.path.exists(file_path):
            try:
                existing_cols = set(pq.ParquetFile(file_path).schema.names)
                new_cols = set(df.columns) - {"date", "symbol"}
                other_cols = existing_cols - new_cols - {"date", "symbol"}

                if other_cols:
                    existing = pd.read_parquet(file_path)
                    if "date" in existing.columns:
                        existing["date"] = pd.to_datetime(
                            existing["date"], errors="coerce"
                        ).astype("datetime64[us]")
                    if "symbol" in existing.columns:
                        existing["symbol"] = existing["symbol"].astype(str).str.lower()
                    if "date" in df.columns:
                        df["date"] = pd.to_datetime(df["date"], errors="coerce").astype(
                            "datetime64[us]"
                        )
                    if "symbol" in df.columns:
                        df["symbol"] = df["symbol"].astype(str).str.lower()
                    merged = existing.merge(
                        df,
                        on=["date", "symbol"],
                        how="outer",
                        suffixes=("", "_new"),
                    )
                    if not isinstance(merged, pd.DataFrame):
                        try:
                            merged = merged.to_frame().T
                        except (AttributeError, ValueError):
                            pass

                    if isinstance(merged, pd.DataFrame):
                        merged = merged.drop_duplicates(
                            subset=["date", "symbol"], keep="last"
                        ).reset_index(drop=True)
                        write_df = merged
                        for col in new_cols:
                            new_col = col + "_new"
                            if new_col in write_df.columns and col in write_df.columns:
                                mask = write_df[new_col].notna()
                                mask = mask.reindex(write_df.index, fill_value=False)
                                write_df.loc[mask, col] = write_df.loc[mask, new_col]
                                write_df = write_df.drop(columns=[new_col])
            except Exception as e:
                # 合并失败时绝不能拿只含本次新数据的 write_df 直接覆盖 file_path——
                # 那会把已有文件里其余全部因子列静默抹掉（P0 数据完整性缺陷）。
                # 改为重定向到 _partial 路径隔离：真实文件保持原样不动，
                # 本次新算的因子进 quarantine 等人工/后续全量运行处理。
                merge_failed = True
                write_df = df
                logger.error(
                    "[%s] Merge failed for %s: %s. NOT overwriting %s — "
                    "redirecting this run's data to a _partial quarantine file instead.",
                    date,
                    category,
                    e,
                    os.path.basename(file_path),
                )

        if merge_failed:
            target_path = _partial_write_path(file_path)

        _write_factor_result(write_df, target_path)
        if result:
            result.rows_written += len(df)
            if merge_failed:
                result.warnings.append(
                    f"{date}/{category}: factor merge failed, redirected to "
                    f"{os.path.basename(target_path)} (real file untouched, "
                    f"needs manual recovery)"
                )


# ═══════════════════════════════════════════════════════════════
# Phase 6: 慢变因子回填
# ═══════════════════════════════════════════════════════════════


def _phase6_backfill(dates: list[str], output_dir: str) -> None:
    """Phase 6: 慢变因子自动回填 — 跨日期值传播。

    对 BACKFILL_CATEGORIES 中定义的季报/年报驱动型因子，
    按 symbol + date 排序后仅做 ffill（不做 bfill，避免用未来
    财报值回填历史空白），将已发布的报告值向后传播到下一次
    财报发布前的所有日期。
    """
    from .backfill import backfill_slow_factors

    backfill_slow_factors(dates, output_dir)

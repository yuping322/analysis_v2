"""
factor_compute 逻辑与流程问题深度测试

测试边界情况、错误处理、潜在逻辑问题。
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

from analysis_v2.core.config import CACHE_DIR, FACTOR_CACHE_DIR

logger = logging.getLogger(__name__)

TEST_DATE = "2026-05-08"
TEST_SYMBOLS = ["000001.SZ", "600519.SH", "000858.SZ"]


# ══════════════════════════════════════════════════════════════════════════════
# Issue 1: backfill_date 重复写入 parquet
# ══════════════════════════════════════════════════════════════════════════════


def test_backfill_date_write_count():
    """检查 backfill_date 是否会产生重复写入"""
    from analysis_v2.factor_compute.backfill import (
        _precompute_batch_columns,
        backfill_date,
    )
    from analysis_v2.core.cache import FactorStore

    dates = [TEST_DATE]
    factor_cache_dir = CACHE_DIR / "factors"

    daily, C = _precompute_batch_columns(dates)

    # 检查 parquet 是否存在
    parquet_path = factor_cache_dir / TEST_DATE[:4] / TEST_DATE / "factors.parquet"
    logger.info(f"  Parquet 存在: {parquet_path.exists()}")
    if not parquet_path.exists():
        logger.warning("  Parquet 不存在，跳过测试")
        return {"status": "skipped"}

    # 读取原始列数
    import pandas as pd
    df_before = pd.read_parquet(parquet_path)
    cols_before = len(df_before.columns)

    # 执行回填
    result = backfill_date(TEST_DATE, daily, C, factor_cache_dir)
    logger.info(f"  回填结果: {result}")

    # 检查回填后的列数
    df_after = pd.read_parquet(parquet_path)
    cols_after = len(df_after.columns)

    logger.info(f"  列数变化: {cols_before} -> {cols_after}")

    # 问题：backfill_date 每次都调用 merge_and_write，即使没有变化
    # 验证：检查是否真的写入了
    if result["overwritten"] > 0:
        logger.warning(
            "  ⚠️ backfill_date 每次调用都会写入，即使只有 overwritten (无新增列)"
        )
        logger.warning("  ⚠️ 这可能导致不必要的磁盘 I/O 和文件膨胀")

    return {
        "status": "ok",
        "cols_before": cols_before,
        "cols_after": cols_after,
        "overwritten": result.get("overwritten", 0),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Issue 2: complete_financial 硬编码日期 "2026-05-09"
# ══════════════════════════════════════════════════════════════════════════════


def test_complete_financial_hardcoded_date():
    """检查 complete_financial 是否存在硬编码日期"""
    import inspect

    from analysis_v2.factor_compute.complete_financial import backfill_missing_financial

    source = inspect.getsource(backfill_missing_financial)

    hardcoded_dates = []
    for line in source.split("\n"):
        if '"2026-' in line or "'2026-" in line:
            hardcoded_dates.append(line.strip())

    if hardcoded_dates:
        logger.warning("  ⚠️ 硬编码日期发现:")
        for d in hardcoded_dates:
            logger.warning(f"    {d}")
        return {"status": "warning", "hardcoded": hardcoded_dates}

    return {"status": "ok", "hardcoded": []}


# ══════════════════════════════════════════════════════════════════════════════
# Issue 3: recompute 路径使用相对路径 "data_cache/market_data"
# ══════════════════════════════════════════════════════════════════════════════


def test_recompute_hardcoded_path():
    """检查 recompute 是否使用相对路径"""
    import inspect

    from analysis_v2.factor_compute.recompute import compute_date_factors

    source = inspect.getsource(compute_date_factors)

    hardcoded_paths = []
    for line in source.split("\n"):
        if "data_cache" in line and not line.strip().startswith("#"):
            hardcoded_paths.append(line.strip())

    if hardcoded_paths:
        logger.warning("  ⚠️ 相对路径发现:")
        for p in hardcoded_paths:
            logger.warning(f"    {p}")
        return {
            "status": "warning",
            "reason": "使用相对路径 'data_cache/market_data' 而非 CACHE_DIR",
            "hardcoded_paths": hardcoded_paths,
        }

    return {"status": "ok"}


# ══════════════════════════════════════════════════════════════════════════════
# Issue 4: FactorComputer 的 _BATCH_COMPUTABLE_FACTORS 白名单完整性
# ══════════════════════════════════════════════════════════════════════════════


def test_batch_factor_coverage():
    """检查 batch 向量化的因子覆盖度"""
    from analysis_v2.factors.base import FactorRegistry

    from analysis_v2.factor_compute.computer import (
        _BATCH_CATEGORIES,
        _BATCH_COMPUTABLE_FACTORS,
    )

    # 统计各分类的因子数量
    all_factors = FactorRegistry.list_factors()
    categories = {}

    for name in all_factors:
        try:
            f = FactorRegistry.get(name)
            cat = getattr(f, "category", "unknown")
            if cat not in categories:
                categories[cat] = {"total": 0, "in_batch": 0}
            categories[cat]["total"] += 1
            if name in _BATCH_COMPUTABLE_FACTORS:
                categories[cat]["in_batch"] += 1
        except Exception:
            pass

    logger.info("  因子分类覆盖:")
    for cat, counts in sorted(categories.items()):
        pct = counts["in_batch"] / counts["total"] * 100 if counts["total"] > 0 else 0
        logger.info(
            f"    {cat:<20} {counts['in_batch']:4d}/{counts['total']:<4d} ({pct:5.1f}%)"
        )

    # 检查是否有遗漏的可向量化因子
    batch_computable_cats = {"technical", "volume", "momentum", "volatility", "return_derived"}
    missing = []
    for name in all_factors:
        try:
            f = FactorRegistry.get(name)
            cat = getattr(f, "category", "unknown")
            if cat in batch_computable_cats and name not in _BATCH_COMPUTABLE_FACTORS:
                # 检查是否在 batch_compute 中实现
                missing.append((name, cat))
        except Exception:
            pass

    if missing:
        logger.warning(f"  ⚠️ {len(missing)} 个可向量化因子不在白名单中:")
        for name, cat in missing[:10]:
            logger.warning(f"    {name} ({cat})")
        if len(missing) > 10:
            logger.warning(f"    ... 还有 {len(missing) - 10} 个")

    return {
        "status": "ok" if len(missing) == 0 else "warning",
        "categories": categories,
        "missing_count": len(missing),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Issue 5: runner.compute_factors 中的 merge_and_write 幂等性
# ══════════════════════════════════════════════════════════════════════════════


def test_compute_factors_idempotency():
    """测试 compute_factors 的幂等性"""
    from analysis_v2.factor_compute.runner import compute_factors

    logger.info("  第一次计算...")
    r1 = compute_factors(TEST_DATE, TEST_SYMBOLS, force=False)
    logger.info(f"    结果: {r1.get('status')}")

    logger.info("  第二次计算（非 force）...")
    r2 = compute_factors(TEST_DATE, TEST_SYMBOLS, force=False)
    logger.info(f"    结果: {r2.get('status')}")

    logger.info("  第三次计算（force=True）...")
    r3 = compute_factors(TEST_DATE, TEST_SYMBOLS, force=True)
    logger.info(f"    结果: {r3.get('status')}")

    # 检查元数据是否一致
    meta1 = r1.get("meta", {})
    meta2 = r2.get("meta", {})
    meta3 = r3.get("meta", {})

    logger.info(f"    非 force 元数据: {meta1}")
    logger.info(f"    非 force 元数据: {meta2}")
    logger.info(f"    force 元数据:    {meta3}")

    # 问题：非 force 模式下，两次计算应该产生相同结果
    issues = []
    if meta1.get("symbol_count") != meta2.get("symbol_count"):
        issues.append("symbol_count 不一致")
    if meta1.get("factor_count") != meta2.get("factor_count"):
        issues.append("factor_count 不一致")

    if issues:
        logger.warning(f"  ⚠️ 幂等性问题: {issues}")
        return {"status": "warning", "issues": issues}

    return {"status": "ok"}


# ══════════════════════════════════════════════════════════════════════════════
# Issue 6: FactorStore.merge_and_write 的 merge 逻辑
# ══════════════════════════════════════════════════════════════════════════════


def test_factor_store_merge():
    """测试 FactorStore 的合并逻辑"""
    from analysis_v2.core.cache import FactorStore

    store = FactorStore(FACTOR_CACHE_DIR)

    parquet_path = FACTOR_CACHE_DIR / TEST_DATE[:4] / TEST_DATE / "factors.parquet"
    if not parquet_path.exists():
        logger.warning("  Parquet 不存在，跳过测试")
        return {"status": "skipped"}

    import pandas as pd

    df = pd.read_parquet(parquet_path)
    logger.info(f"  Parquet 列数: {len(df.columns)}")
    logger.info(f"  行数: {len(df)}")

    # 检查是否有重复列（_x, _y 后缀）
    x_cols = [c for c in df.columns if c.endswith("_x")]
    y_cols = [c for c in df.columns if c.endswith("_y")]

    if x_cols or y_cols:
        logger.warning("  ⚠️ 发现重复列后缀 (_x, _y)，merge 可能未完全去重")
        logger.warning(f"    _x 列: {x_cols[:5]}")
        logger.warning(f"    _y 列: {y_cols[:5]}")

    # 检查是否有空列
    empty_cols = [c for c in df.columns if df[c].notna().sum() == 0]
    if empty_cols:
        logger.warning(f"  ⚠️ {len(empty_cols)} 个全空列")

    return {
        "status": "ok" if not (x_cols or y_cols or empty_cols) else "warning",
        "x_cols": len(x_cols),
        "y_cols": len(y_cols),
        "empty_cols": len(empty_cols),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Issue 7: CLI adapter 注册的完整性检查
# ══════════════════════════════════════════════════════════════════════════════


def test_cli_adapter_coverage():
    """检查 CLI adapter 的命令覆盖"""
    import inspect

    from analysis_v2.factor_compute.cli.adapter import register

    source = inspect.getsource(register)

    # 统计注册的子命令
    subparsers = []
    for line in source.split("\n"):
        if "add_parser" in line or "add_subparsers" in line:
            subparsers.append(line.strip())

    logger.info(f"  CLI 子命令数量: {len(subparsers)}")

    # 检查是否有遗漏的 CLI 模块
    expected_cmds = ["_compute_cmds", "_eval_cmds", "_meta_cmds"]
    for cmd in expected_cmds:
        if cmd in source:
            logger.info(f"    ✓ {cmd} 已注册")
        else:
            logger.warning(f"    ✗ {cmd} 未注册")

    return {"status": "ok", "subparsers": len(subparsers)}


# ══════════════════════════════════════════════════════════════════════════════
# Issue 8: SessionDataSource 的内存占用
# ══════════════════════════════════════════════════════════════════════════════


def test_session_cache_memory():
    """测试 SessionDataSource 的缓存行为"""
    from analysis_v2.data.abstract_data_source import DataSourceContext
    from analysis_v2.data.session_cache import SessionDataSource

    from analysis_v2.factor_compute.data import init_data_source

    base_ds = init_data_source()

    logger.info("  创建 SessionDataSource (5股票, 250天)...")
    session = SessionDataSource(base_ds, TEST_SYMBOLS, end_date=TEST_DATE)
    DataSourceContext.set_data_source(session)

    # 访问数据触发缓存
    for sym in TEST_SYMBOLS:
        daily = session.get_daily(sym, end_date=TEST_DATE)
        logger.info(f"    {sym}: {len(daily)} 行" if daily is not None else f"    {sym}: 无数据")

    # 检查缓存大小
    if hasattr(session, "_cache"):
        cache_size = len(session._cache)
        logger.info(f"  缓存条目数: {cache_size}")

    DataSourceContext.set_data_source(base_ds)

    return {"status": "ok"}


# ══════════════════════════════════════════════════════════════════════════════
# Issue 9: 验证 validation 模块的参数兼容性
# ══════════════════════════════════════════════════════════════════════════════


def test_validation_api_compatibility():
    """检查 validation 模块的 API 兼容性"""
    from analysis_v2.evaluation.factor_quality import run_basic_validation

    import inspect

    sig = inspect.signature(run_basic_validation)
    params = list(sig.parameters.keys())
    logger.info(f"  run_basic_validation 参数: {params}")

    # 测试不同的调用方式
    test_cases = [
        {"date": TEST_DATE},
        {"date_count": 3},
        {"random_count": 20},
        {},
    ]

    for i, kwargs in enumerate(test_cases):
        try:
            logger.info(f"  测试 {i + 1}: {kwargs}")
            # 不实际执行，只检查参数
            sig.bind(**kwargs)
            logger.info(f"    ✓ 参数兼容")
        except TypeError as e:
            logger.warning(f"    ✗ 参数不兼容: {e}")

    return {"status": "ok"}


# ══════════════════════════════════════════════════════════════════════════════
# Issue 10: 并发安全的检查
# ══════════════════════════════════════════════════════════════════════════════


def test_concurrency_safety():
    """检查并发场景下的安全问题"""
    from analysis_v2.factor_compute.backfill import run_batch_backfill

    logger.info("  检查 run_batch_backfill 的并发安全性...")
    import inspect

    source = inspect.getsource(run_batch_backfill)

    # 检查是否有共享状态修改
    has_global_state = False
    issues = []

    if "global" in source:
        has_global_state = True
        issues.append("使用 global 变量")

    # 检查是否有文件锁
    if "fcntl" not in source and "Lock" not in source:
        logger.warning("  ⚠️ 未发现文件锁机制，多进程可能产生竞态条件")

    if issues:
        return {"status": "warning", "issues": issues}

    return {"status": "ok"}


# ══════════════════════════════════════════════════════════════════════════════
# 主测试函数
# ══════════════════════════════════════════════════════════════════════════════


def run_all_tests():
    """运行所有逻辑和流程测试"""
    print("\n" + "=" * 70)
    print("  factor_compute 逻辑与流程问题深度测试")
    print("=" * 70 + "\n")

    results = {}

    tests = [
        ("backfill_date_write", "backfill_date 写入次数检查", test_backfill_date_write_count),
        ("hardcoded_date", "complete_financial 硬编码日期", test_complete_financial_hardcoded_date),
        ("hardcoded_path", "recompute 相对路径问题", test_recompute_hardcoded_path),
        ("batch_coverage", "batch 向量化覆盖度", test_batch_factor_coverage),
        ("idempotency", "compute_factors 幂等性", test_compute_factors_idempotency),
        ("store_merge", "FactorStore merge 逻辑", test_factor_store_merge),
        ("cli_adapter", "CLI adapter 完整性", test_cli_adapter_coverage),
        ("session_cache", "SessionDataSource 缓存", test_session_cache_memory),
        ("validation_api", "validation API 兼容性", test_validation_api_compatibility),
        ("concurrency", "并发安全检查", test_concurrency_safety),
    ]

    for test_id, test_name, test_func in tests:
        print(f"\n[{test_id}] {test_name}")
        try:
            result = test_func()
            results[test_id] = result

            status = result.get("status", "unknown")
            if status == "ok":
                print(f"  ✓ 通过")
            elif status == "warning":
                print(f"  ⚠️ 有警告")
            elif status == "skipped":
                print(f"  ~ 跳过")
            else:
                print(f"  ? 未知状态: {status}")

        except Exception as e:
            logger.error(f"  ✗ 测试异常: {e}")
            results[test_id] = {"status": "error", "error": str(e)}

    # 汇总
    print("\n" + "=" * 70)
    print("  测试结果汇总")
    print("=" * 70)

    ok_count = sum(1 for r in results.values() if r.get("status") == "ok")
    warn_count = sum(1 for r in results.values() if r.get("status") == "warning")
    skip_count = sum(1 for r in results.values() if r.get("status") == "skipped")
    err_count = sum(1 for r in results.values() if r.get("status") == "error")

    print(f"\n  通过: {ok_count}")
    print(f"  警告: {warn_count}")
    print(f"  跳过: {skip_count}")
    print(f"  错误: {err_count}")

    if warn_count > 0:
        print("\n  警告详情:")
        for test_id, result in results.items():
            if result.get("status") == "warning":
                print(f"    [{test_id}]")
                for key, value in result.items():
                    if key != "status" and value:
                        print(f"      {key}: {value}")

    print("=" * 70 + "\n")

    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    run_all_tests()
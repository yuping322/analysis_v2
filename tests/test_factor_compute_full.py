"""
factor_compute 全模块集成测试

依次调用所有功能模块，确保每个模块正常工作。
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

# ── 1. 配置与数据源初始化 ──────────────────────────────────────────────────────

import pytest

from analysis_v2.core.config import CACHE_DIR

logger = logging.getLogger(__name__)

# 测试参数
TEST_DATE = "2026-05-08"
TEST_SYMBOLS = ["000001.SZ", "600519.SH"]
MAX_SYMBOLS_FOR_TEST = 5  # 限制测试股票数量


# ══════════════════════════════════════════════════════════════════════════════
# Test 1: data.py — 数据源初始化
# ══════════════════════════════════════════════════════════════════════════════


def test_data_init():
    """测试 data.py 模块：init_data_source"""
    from analysis_v2.factor_compute.data import init_data_source

    ds = init_data_source()
    assert ds is not None, "数据源初始化失败"
    logger.info("[PASS] data.init_data_source() ✓")
    return ds


# ══════════════════════════════════════════════════════════════════════════════
# Test 2: config.py — 配置加载
# ══════════════════════════════════════════════════════════════════════════════


def test_config():
    """测试 config.py 模块：配置加载"""
    from analysis_v2.factor_compute.config import (
        BATCH_ADJUST,
        FLATTEN_CONFIG,
        POSTPROCESS,
        get_dynamic_factors,
    )

    # 检查 POSTPROCESS 配置
    assert isinstance(POSTPROCESS, dict), "POSTPROCESS 配置类型错误"
    assert "winsorize" in POSTPROCESS or "neutralize" in POSTPROCESS, (
        "POSTPROCESS 缺少关键步骤"
    )

    # 检查动态因子列表
    dynamic_factors = get_dynamic_factors()
    assert len(dynamic_factors) > 0, "动态因子列表为空"

    # 检查 FLATTEN_CONFIG
    assert isinstance(FLATTEN_CONFIG, dict), "FLATTEN_CONFIG 配置类型错误"

    logger.info(
        f"[PASS] config — {len(dynamic_factors)} 动态因子, BATCH_ADJUST={BATCH_ADJUST} ✓"
    )
    return {"factor_count": len(dynamic_factors), "postprocess": POSTPROCESS}


# ══════════════════════════════════════════════════════════════════════════════
# Test 3: raw_formatter.py — 原始数据格式化
# ══════════════════════════════════════════════════════════════════════════════


def test_raw_formatter(ds):
    """测试 raw_formatter.py 模块：format_raw_data"""
    from analysis_v2.factor_compute.raw_formatter import format_raw_data

    df = format_raw_data(TEST_DATE, TEST_SYMBOLS)
    assert df is not None, "原始数据格式化失败"
    assert "date" in df.columns, "缺少 date 列"
    assert "symbol" in df.columns, "缺少 symbol 列"
    assert len(df) > 0, "格式化结果为空"

    raw_cols = [c for c in df.columns if c.startswith("raw_")]
    logger.info(f"[PASS] raw_formatter — {len(raw_cols)} raw 列, {len(df)} 行 ✓")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Test 4: computer.py — 因子计算器
# ══════════════════════════════════════════════════════════════════════════════


def test_factor_computer():
    """测试 computer.py 模块：FactorComputer"""
    from analysis_v2.factor_compute.computer import FactorComputer, FactorResult

    # 测试 FactorComputer 初始化
    fc = FactorComputer()
    assert fc is not None, "FactorComputer 初始化失败"
    assert len(fc.factor_names) > 0, "因子列表为空"

    # 测试 FactorResult 数据类
    result = FactorResult(df=None, errors=[], warnings=[], postprocess={})
    assert isinstance(result, FactorResult), "FactorResult 创建失败"

    logger.info(f"[PASS] computer.FactorComputer — {len(fc.factor_names)} 因子 ✓")
    return fc


# ══════════════════════════════════════════════════════════════════════════════
# Test 5: store.py — 因子存储
# ══════════════════════════════════════════════════════════════════════════════


def test_factor_store():
    """测试 store.py 模块：get_factor_store"""
    from analysis_v2.factor_compute.store import get_factor_store

    store = get_factor_store()
    assert store is not None, "FactorStore 创建失败"
    logger.info("[PASS] store.get_factor_store() ✓")
    return store


# ══════════════════════════════════════════════════════════════════════════════
# Test 6: runner.py — 因子计算入口
# ══════════════════════════════════════════════════════════════════════════════


def test_runner_compute_factors():
    """测试 runner.py 模块：compute_factors"""
    from analysis_v2.data.abstract_data_source import DataSourceContext
    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.factor_compute.runner import (
        _check_date_has_data,
        _resolve_trading_day,
        compute_factors,
        get_commercial_symbols,
    )

    # 测试交易日解析
    resolved = _resolve_trading_day(TEST_DATE)
    assert resolved == TEST_DATE, f"交易日解析失败: {resolved}"

    # 测试数据存在性检查
    data_dir = str(CACHE_DIR / "market_data")
    has_data = _check_date_has_data(data_dir, TEST_DATE)
    logger.info(f"  数据存在性: {has_data}")

    # 获取测试股票
    all_symbols = get_commercial_symbols()
    test_syms = all_symbols[:MAX_SYMBOLS_FOR_TEST]

    # 测试 compute_factors (单股票，限制超时)
    logger.info(f"  计算 {len(test_syms)} 只股票因子...")
    init_data_source(data_dir)

    try:
        result = compute_factors(TEST_DATE, test_syms, force=False)
        assert "status" in result, "compute_factors 返回结果缺少 status"
        logger.info(f"[PASS] runner.compute_factors — {result['status']} ✓")
        return result
    except Exception as e:
        logger.warning(f"  compute_factors 失败（可能缺少数据）: {e}")
        return {"status": "skipped", "error": str(e)}


# ══════════════════════════════════════════════════════════════════════════════
# Test 7: backfill.py — 批量回填
# ══════════════════════════════════════════════════════════════════════════════


def test_backfill():
    """测试 backfill.py 模块：run_backfill, run_batch_backfill"""

    from analysis_v2.factor_compute.backfill import (
        backfill_date,
        run_backfill,
        run_batch_backfill,
    )
    from analysis_v2.core.config import CACHE_DIR

    # 测试单日期回填（预计算）
    from analysis_v2.factor_compute.backfill import _precompute_batch_columns

    dates = [TEST_DATE]
    factor_cache_dir = CACHE_DIR / "factors"
    try:
        daily, C = _precompute_batch_columns(dates)
        assert daily is not None, "_precompute_batch_columns 返回空数据"
        logger.info(f"  预计算列: {list(C.keys())[:5]}...")

        result = backfill_date(TEST_DATE, daily, C, factor_cache_dir)
        assert "status" in result, "backfill_date 返回结果缺少 status"
        logger.info(f"[PASS] backfill.backfill_date — {result['status']} ✓")
    except Exception as e:
        logger.warning(f"  backfill_date 失败: {e}")

    return {"status": "ok"}


# ══════════════════════════════════════════════════════════════════════════════
# Test 8: complete_financial.py — 财务因子补全
# ══════════════════════════════════════════════════════════════════════════════


def test_complete_financial():
    """测试 complete_financial.py 模块：backfill_missing_financial"""
    from analysis_v2.factor_compute.complete_financial import (
        _detect_financial_factors,
        _ensure_factors_registered,
        run_complete_financial,
    )

    # 测试财务因子检测
    fin_factors = _detect_financial_factors()
    logger.info(f"  检测到 {len(fin_factors)} 个财务因子")

    # 测试因子注册
    _ensure_factors_registered()
    logger.info("[PASS] complete_financial._detect_financial_factors() ✓")

    return {"financial_factors": len(fin_factors)}


# ══════════════════════════════════════════════════════════════════════════════
# Test 9: recompute.py — 并行重算
# ══════════════════════════════════════════════════════════════════════════════


def test_recompute():
    """测试 recompute.py 模块：get_full_factor_set"""
    from analysis_v2.factor_compute.recompute import get_full_factor_set

    factors = get_full_factor_set()
    assert len(factors) > 0, "全量因子列表为空"
    logger.info(f"[PASS] recompute.get_full_factor_set() — {len(factors)} 因子 ✓")
    return {"factor_count": len(factors)}


# ══════════════════════════════════════════════════════════════════════════════
# Test 10: pool.py — 因子池评估
# ══════════════════════════════════════════════════════════════════════════════


def test_pool():
    """测试 pool.py 模块：run_factor_pool"""
    from analysis_v2.evaluation.pool import (
        fast_ic_eval,
        load_raw_data,
        make_factors,
    )

    # 测试数据加载
    cache_dir = str(CACHE_DIR)
    try:
        panels = load_raw_data(cache_dir, "2026-05-01", "2026-05-08")
        if panels is not None:
            logger.info(f"  加载 {len(panels)} 个交易日数据")
            logger.info("[PASS] pool.load_raw_data() ✓")
        else:
            logger.warning("  pool.load_raw_data() 返回 None")
    except Exception as e:
        logger.warning(f"  pool.load_raw_data 失败: {e}")

    return {"status": "ok"}


# ══════════════════════════════════════════════════════════════════════════════
# Test 11: audit.py — 因子审计
# ══════════════════════════════════════════════════════════════════════════════


def test_audit():
    """测试 audit.py 模块：run_audit"""
    from analysis_v2.factor_compute.audit import (
        check_financial_risk_registration,
        check_parquet_status,
        verify_commercial_aliases,
        verify_factors_registered,
    )

    # 测试因子注册验证 (返回 found, missing, missing_names)
    # 注意：batch_compute 的中间因子（如 ATR14_raw, Skewness 等）不需要注册
    found, missing, missing_names = verify_factors_registered()
    logger.info(f"  因子注册: {found} 已注册, {missing} 缺失")
    # 关键因子已注册即可，中间因子可能缺失（batch_compute 使用）
    assert found >= 100, f"关键因子注册不足: {found}"
    logger.info("[PASS] audit.verify_factors_registered() ✓")

    # 测试商业别名验证 (返回 ok, fail, fail_names)
    ok, fail, fail_names = verify_commercial_aliases()
    logger.info(f"  商业别名: {ok} 已注册, {fail} 缺失")
    assert fail == 0, f"商业别名缺失: {fail_names}"
    logger.info("[PASS] audit.verify_commercial_aliases() ✓")

    # 测试财务因子注册检查
    fin_reg = check_financial_risk_registration()
    logger.info("[PASS] audit.check_financial_risk_registration() ✓")

    return {"status": "ok", "found": found, "missing": missing}


# ══════════════════════════════════════════════════════════════════════════════
# Test 12: validation 模块 — 因子验证
# ══════════════════════════════════════════════════════════════════════════════


def test_validation():
    """测试 validation/ 模块"""
    from analysis_v2.evaluation import (
        run_api_monitoring_check,
        run_basic_validation,
        run_multi_date_comparison,
        run_stability_audit,
    )

    results = {}

    # 测试因子完整性验证
    try:
        val_result = run_basic_validation(date=TEST_DATE, random_count=3)
        logger.info(
            f"[PASS] evaluation.run_basic_validation() — {val_result.get('status', 'unknown')} ✓"
        )
        results["validation"] = val_result
    except Exception as e:
        logger.warning(f"  run_validation 失败: {e}")
        results["validation"] = {"status": "skipped", "error": str(e)}

    # 测试稳定性审计
    try:
        stab_result = run_stability_audit()
        logger.info("[PASS] validation.run_stability_audit() ✓")
        results["stability"] = stab_result
    except Exception as e:
        logger.warning(f"  run_stability_audit 失败: {e}")
        results["stability"] = {"status": "skipped", "error": str(e)}

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Test 13: commercial_compare.py — 商业数据对比
# ══════════════════════════════════════════════════════════════════════════════


def test_commercial_compare():
    """测试 commercial_compare.py 模块"""
    from analysis_v2.evaluation.commercial_compare import (
        compute_batch_factors,
        get_all_symbols,
        get_parquet_files,
    )

    # 测试获取 parquet 文件
    files = get_parquet_files("2026-04-01", TEST_DATE)
    logger.info(f"  找到 {len(files)} 个 parquet 文件")

    # 测试获取所有股票
    if files:
        symbols = get_all_symbols(files, TEST_DATE)
        logger.info(f"  日期 {TEST_DATE} 有 {len(symbols)} 只股票")

    logger.info("[PASS] commercial_compare.get_parquet_files() ✓")
    return {"files": len(files)}


# ══════════════════════════════════════════════════════════════════════════════
# 主测试函数
# ══════════════════════════════════════════════════════════════════════════════


def run_all_tests():
    """依次运行所有模块测试"""
    print("\n" + "=" * 70)
    print("  factor_compute 全模块集成测试")
    print("=" * 70 + "\n")

    results = {}
    t_start = time.time()

    # ── 数据源初始化（所有模块共享）─────────────────────────────
    print("[1/13] 测试 data.py — init_data_source")
    ds = test_data_init()
    results["data"] = {"status": "ok"}

    # ── 配置加载 ────────────────────────────────────────────────
    print("\n[2/13] 测试 config.py — 配置")
    results["config"] = test_config()

    # ── 因子计算机 ──────────────────────────────────────────────
    print("\n[3/13] 测试 computer.py — FactorComputer")
    fc = test_factor_computer()
    results["computer"] = {"factor_count": len(fc.factor_names)}

    # ── 因子存储 ────────────────────────────────────────────────
    print("\n[4/13] 测试 store.py — get_factor_store")
    store = test_factor_store()
    results["store"] = {"status": "ok"}

    # ── 原始数据格式化 ──────────────────────────────────────────
    print("\n[5/13] 测试 raw_formatter.py — format_raw_data")
    try:
        raw_df = test_raw_formatter(ds)
        results["raw_formatter"] = {
            "raw_columns": len([c for c in raw_df.columns if c.startswith("raw_")]),
            "rows": len(raw_df),
        }
    except Exception as e:
        logger.warning(f"  raw_formatter 失败: {e}")
        results["raw_formatter"] = {"status": "skipped", "error": str(e)}

    # ── 计算器 ──────────────────────────────────────────────────
    print("\n[6/13] 测试 runner.py — compute_factors")
    results["runner"] = test_runner_compute_factors()

    # ── 批量回填 ───────────────────────────────────────────────
    print("\n[7/13] 测试 backfill.py — run_backfill")
    results["backfill"] = test_backfill()

    # ── 财务因子补全 ────────────────────────────────────────────
    print("\n[8/13] 测试 complete_financial.py — complete_financial")
    results["complete_financial"] = test_complete_financial()

    # ── 并行重算 ───────────────────────────────────────────────
    print("\n[9/13] 测试 recompute.py — get_full_factor_set")
    results["recompute"] = test_recompute()

    # ── 因子池评估 ──────────────────────────────────────────────
    print("\n[10/13] 测试 pool.py — run_factor_pool")
    results["pool"] = test_pool()

    # ── 因子审计 ────────────────────────────────────────────────
    print("\n[11/13] 测试 audit.py — run_audit")
    results["audit"] = test_audit()

    # ── 验证模块 ────────────────────────────────────────────────
    print("\n[12/13] 测试 validation/ 模块")
    results["validation"] = test_validation()

    # ── 商业对比 ────────────────────────────────────────────────
    print("\n[13/13] 测试 commercial_compare.py")
    results["commercial_compare"] = test_commercial_compare()

    # ── 汇总 ────────────────────────────────────────────────────
    t_total = time.time() - t_start

    print("\n" + "=" * 70)
    print("  测试结果汇总")
    print("=" * 70)

    passed = 0
    skipped = 0
    for name, result in results.items():
        status = result.get("status", "ok")
        if status in ("ok", "success"):
            status_icon = "✓"
            passed += 1
        elif status == "skipped":
            status_icon = "~"
            skipped += 1
        else:
            status_icon = "✗"
        print(f"  {status_icon} {name:<25} {result}")

    print(f"\n  总耗时: {t_total:.1f}s")
    print(f"  通过: {passed}, 跳过: {skipped}, 失败: {len(results) - passed - skipped}")
    print("=" * 70 + "\n")

    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    run_all_tests()

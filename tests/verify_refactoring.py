"""
重构验证测试 — 5 个测试覆盖不同风险角度

每个测试如果静默通过 = OK
如果报错 = 抓到了问题
"""
import sys
import os
import inspect
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT)

PASS = 0
FAIL = 0


def check(condition, msg):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  PASS: {msg}")
    else:
        FAIL += 1
        print(f"  FAIL: {msg}")


# ─────────────────────────────────────────────────────────
# 测试 1: Handler 注册完整性扫描
# ─────────────────────────────────────────────────────────
def test_handler_registry_integrity():
    """角度：装饰器丢失检测

    如果某个 @register_handler 装饰器在编辑中丢失（如 _fetch_index_valuation），
    对应的 handler 就不会出现在 _table_handlers 中。
    这个测试用 AST 扫描源代码，逐一核对。
    """
    print("\n=== [Test 1] Handler Registry Integrity ===")

    import ast

    fetcher_path = os.path.join(PROJECT, "analysis_v2/data_fetch/fetcher.py")
    with open(fetcher_path) as f:
        tree = ast.parse(f.read())

    decorator_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if (isinstance(dec, ast.Call) and
                        getattr(dec.func, 'id', None) == 'register_handler' and
                        dec.args):
                    name = dec.args[0].value if hasattr(dec.args[0], 'value') else str(dec.args[0])
                    decorator_names.add(name)

    from analysis_v2.data_fetch.fetcher import _table_handlers
    registered = set(_table_handlers.keys())

    missing = decorator_names - registered
    extra = registered - decorator_names

    check(len(missing) == 0,
          f"All {len(decorator_names)} @register_handler decorators have registered handlers"
          f"{' — MISSING: ' + str(missing) if missing else ''}")
    check(len(extra) == 0,
          f"No unexpected handlers in registry"
          f"{' — EXTRA: ' + str(extra) if extra else ''}")

    # 特别检查 index_valuation（编辑时曾丢失装饰器）
    check("index_valuation" in registered,
          "index_valuation handler IS registered")


# ─────────────────────────────────────────────────────────
# 测试 2: FileLock 身份一致性
# ─────────────────────────────────────────────────────────
def test_filelock_identity():
    """角度：重复代码消除验证

    确保 core.cache.store 和 store.manager 都使用 core.lock.FileLock，
    而不是各自维护一份拷贝。如果还有重复的 FileLock 类，这里会暴露。
    """
    print("\n=== [Test 2] FileLock Identity Check ===")

    from analysis_v2.core.lock import FileLock as LockCanonical
    from analysis_v2.core.cache.store import FileLock as LockFromCache
    from analysis_v2.store.manager import FileLock as LockFromStore

    # 身份检查：必须是同一个类（is），不是内容相同的不同类
    check(LockFromCache is LockCanonical,
          "core.cache.store.FileLock IS core.lock.FileLock")
    check(LockFromStore is LockCanonical,
          "store.manager.FileLock IS core.lock.FileLock")
    check(LockCanonical.__module__ == "analysis_v2.core.lock",
          f"FileLock lives in core.lock (module={LockCanonical.__module__})")

    # 确认没有任何文件中还有独立的 FileLock 类定义
    import ast
    lock_files = [
        "analysis_v2/core/lock.py",
        "analysis_v2/core/cache/store.py",
        "analysis_v2/store/manager.py",
    ]
    for rel in lock_files:
        fpath = os.path.join(PROJECT, rel)
        with open(fpath) as f:
            tree = ast.parse(f.read())
        class_defs = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "FileLock"]
        expected = 1 if "core/lock.py" in rel else 0
        check(len(class_defs) == expected,
              f"{rel}: {len(class_defs)} FileLock class definition(s) (expected {expected})")


# ─────────────────────────────────────────────────────────
# 测试 3: Config 值逐项校验
# ─────────────────────────────────────────────────────────
def test_config_value_parity():
    """角度：硬编码值提取正确性

    验证 data_fetch/config.py 中的每个值都不差毫厘地等于提取前的硬编码值。
    如果有任何一个值不对（如 typo、漏改），这个测试会立即暴露。
    """
    print("\n=== [Test 3] Config Value Parity ===")

    from analysis_v2.core.config import INDICES
    from analysis_v2.data_fetch.config import (
        DEFAULT_BASE_DIR,
        DEFAULT_SYMBOLS,
        DEFAULT_ADJUST,
        FETCH_MAX_WORKERS,
        BACKFILL_MAX_WORKERS,
        BACKFILL_YEARS,
        DEFAULT_COUNT_FALLBACK,
        FETCH_TRADING_DAYS_PER_YEAR,
        INDUSTRY_LEVEL,
        INDEX_VALUATION_CODES,
        CORE_TABLES,
    )

    check(DEFAULT_BASE_DIR == "data_cache/market_data",
          f"DEFAULT_BASE_DIR = {DEFAULT_BASE_DIR!r}")
    check(DEFAULT_SYMBOLS == ["000001.SZ", "000002.SZ", "600000.SH"],
          f"DEFAULT_SYMBOLS = {DEFAULT_SYMBOLS!r}")
    check(DEFAULT_ADJUST == "qfq",
          f"DEFAULT_ADJUST = {DEFAULT_ADJUST!r}")
    check(FETCH_MAX_WORKERS == 8,
          f"FETCH_MAX_WORKERS = {FETCH_MAX_WORKERS!r}")
    check(BACKFILL_MAX_WORKERS == 4,
          f"BACKFILL_MAX_WORKERS = {BACKFILL_MAX_WORKERS!r}")
    check(BACKFILL_YEARS == 5,
          f"BACKFILL_YEARS = {BACKFILL_YEARS!r}")
    check(DEFAULT_COUNT_FALLBACK == 400,
          f"DEFAULT_COUNT_FALLBACK = {DEFAULT_COUNT_FALLBACK!r}")
    check(FETCH_TRADING_DAYS_PER_YEAR == 250,
          f"FETCH_TRADING_DAYS_PER_YEAR = {FETCH_TRADING_DAYS_PER_YEAR!r}")
    check(INDUSTRY_LEVEL == "sw_l1",
          f"INDUSTRY_LEVEL = {INDUSTRY_LEVEL!r}")
    check(CORE_TABLES == frozenset({"stock_daily", "stock_valuation", "index_daily"}),
          f"CORE_TABLES = {CORE_TABLES!r}")

    # INDEX_VALUATION_CODES 必须等于 INDICES + ["000688.SH", "000852.SH"]
    expected_indices = INDICES + ["000688.SH", "000852.SH"]
    check(INDEX_VALUATION_CODES == expected_indices,
          f"INDEX_VALUATION_CODES matches INDICES + extra codes"
          f"{' — got: ' + str(INDEX_VALUATION_CODES) if INDEX_VALUATION_CODES != expected_indices else ''}")


# ─────────────────────────────────────────────────────────
# 测试 4: _date_range_to_count 行为等价性 + 边界值
# ─────────────────────────────────────────────────────────
def test_date_range_to_count_semantics():
    """角度：重构后方法语义不变

    旧方法有 base=250 参数且可被 override，新方法用 config 常量替换。
    验证对于所有实际调用方式，新方法输出 === 旧方法输出。
    """
    print("\n=== [Test 4] _date_range_to_count Behavioral Equivalence ===")

    from analysis_v2.data_fetch.fetcher import DataFetcher
    from analysis_v2.data_fetch.config import DEFAULT_COUNT_FALLBACK, FETCH_TRADING_DAYS_PER_YEAR

    # 旧方法（基线）
    def old_date_range_to_count(start_date, end_date, base=250):
        if start_date is None:
            return 400
        delta = end_date - start_date
        years = delta.days / 365.25
        return max(400, int(years * base + 100))

    # 新方法（反射调用 DataFetcher._date_range_to_count）
    fetcher = object.__new__(DataFetcher)
    new_method = fetcher._date_range_to_count

    test_cases = [
        ("single_day", None, datetime(2026, 5, 3)),
        ("same_day", datetime(2026, 5, 3), datetime(2026, 5, 3)),
        ("one_week", datetime(2026, 4, 26), datetime(2026, 5, 3)),
        ("one_month", datetime(2026, 4, 3), datetime(2026, 5, 3)),
        ("one_year", datetime(2025, 5, 3), datetime(2026, 5, 3)),
        ("three_years", datetime(2023, 5, 3), datetime(2026, 5, 3)),
        ("five_years", datetime(2021, 5, 3), datetime(2026, 5, 3)),
        ("ten_years", datetime(2016, 5, 3), datetime(2026, 5, 3)),
    ]

    for name, start, end in test_cases:
        old = old_date_range_to_count(start, end)
        new = new_method(start, end)
        check(old == new,
              f"{name}: old={old}, new={new}{' *** DIFF ***' if old != new else ''}")


# ─────────────────────────────────────────────────────────
# 测试 5: 导入完整性和删除后影响
# ─────────────────────────────────────────────────────────
def test_import_integrity():
    """角度：删除 daily_job/ 后导入链路不中断

    - 老路径 import 必须报 ImportError
    - 新路径 import 必须成功
    - 所有被修改的脚本文件语法正确
    """
    print("\n=== [Test 5] Import Integrity ===")

    # 5a: daily_job 已不可导入
    try:
        __import__("analysis_v2.daily_job")
        check(False, "analysis_v2.daily_job should NOT be importable (but it is)")
    except ImportError:
        check(True, "analysis_v2.daily_job correctly raises ImportError")

    # 5b: 新路径全部可导入
    imports_ok = 0
    for mod in [
        "analysis_v2.core.lock",
        "analysis_v2.data_fetch.config",
        "analysis_v2.data_fetch.fetcher",
    ]:
        try:
            __import__(mod)
            imports_ok += 1
        except Exception as e:
            check(False, f"Import {mod} failed: {e}")
    check(imports_ok == 3, f"All 3 new import paths work ({imports_ok}/3)")

    # 5c: 被修改的脚本语法正确
    scripts = [
        "scripts/clean_duplicate_parquet_files.py",
        "run_factors_download.py",
        "scripts/download_history.py",
    ]
    import ast
    for rel in scripts:
        fpath = os.path.join(PROJECT, rel)
        try:
            with open(fpath) as f:
                ast.parse(f.read())
            check(True, f"{rel}: syntax OK")
        except SyntaxError as e:
            check(False, f"{rel}: syntax error: {e}")

    # 5d: numerical_audit_run.py 中的 _safe_divide 替换
    audit_path = os.path.join(PROJECT, "analysis_v2/numerical_audit_run.py")
    with open(audit_path) as f:
        content = f.read()
    check("def _safe_divide" not in content,
          "Local _safe_divide function removed from numerical_audit_run.py")
    check("from analysis_v2.core.utils import safe_divide" in content,
          "safe_divide import correctly placed")

    # 5e: shell 脚本路径正确
    bench_sh = os.path.join(PROJECT, "run_all_benchmarks.sh")
    with open(bench_sh) as f:
        content = f.read()
    check("analysis_v2.data_fetch.cli" in content,
          "run_all_benchmarks.sh references analysis_v2.data_fetch.cli")
    check("analysis_v2.daily_job" not in content,
          "run_all_benchmarks.sh has no daily_job references")

    # 5f: run_benchmark.sh 也已更新
    bench_single = os.path.join(PROJECT, "run_benchmark.sh")
    with open(bench_single) as f:
        content = f.read()
    check("analysis_v2.data_fetch.cli" in content,
          "run_benchmark.sh references analysis_v2.data_fetch.cli")
    check("analysis_v2.daily_job" not in content,
          "run_benchmark.sh has no daily_job references")


# ─────────────────────────────────────────────────────────
# 运行
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"{'='*60}")
    print(f"重构验证测试 — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*60}")

    test_handler_registry_integrity()
    test_filelock_identity()
    test_config_value_parity()
    test_date_range_to_count_semantics()
    test_import_integrity()

    print(f"\n{'='*60}")
    print(f"结果: {PASS} pass, {FAIL} fail, {PASS+FAIL} total")
    print(f"{'='*60}")
    sys.exit(1 if FAIL > 0 else 0)

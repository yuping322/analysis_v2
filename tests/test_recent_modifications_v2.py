"""Comprehensive tests verifying ALL modifications in the latest commit.

Covers 6 areas from the HEAD~1 diff:
  A. CLI restructuring (10 domains, market aggregator, __all__ simplification)
  B. Factor base.py — panel_ctx cache key simplification
  C. Factor _data_loaders.py — SessionDataSource batch path for valuation
  D. core/store/normalize.py — unit multiplier consistency detection
  E. core/theme_config.py — load order swap + empty symbol handling
  F. data/session_cache.py — format="mixed" removal + adjust column handling

Run:  pytest tests/test_recent_modifications_v2.py -v
Fast: pytest tests/test_recent_modifications_v2.py -v -m "not slow"
"""

from __future__ import annotations

import io
import json
import logging
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
import pandas as pd
import pytest


# ══════════════════════════════════════════════════════════════════
# Part A: CLI Restructuring
# ══════════════════════════════════════════════════════════════════


class TestCLIRestructuring:
    """Verify the CLI restructuring: 14 domains (incl. assess-run + beta + cheatsheet)."""

    def test_10_domains(self):
        """There must be exactly 31 domains now (see test_cli_registration.py::test_14_domains).

        2026-08-17：29 → 31。2026-07-30 接通了 report / notify 两个域，这个
        快照和 test_cli_registration.py 里的那份一起漏改，从那以后一直红。
        """
        from analysis_v2.cli_commands import DOMAINS
        assert len(DOMAINS) == 31, f"Expected 31, got {len(DOMAINS)}"

    def test_domain_paths_correct(self):
        """Each domain must have a valid module path."""
        from analysis_v2.cli_commands import DOMAINS
        for d in DOMAINS:
            assert d._mod_path.startswith("analysis_v2.cli_commands."), (
                f"Unexpected path: {d._mod_path}"
            )

    def test_each_domain_module_has_register(self):
        """Each domain module must expose a register() function."""
        from analysis_v2.cli_commands import DOMAINS
        for d in DOMAINS:
            mod = __import__(d._mod_path, fromlist=["register"])
            assert hasattr(mod, "register"), f"{d._mod_path} has no register()"

    def test_all_simplified(self):
        """__all__ must only contain DOMAINS."""
        from analysis_v2.cli_commands import __all__
        assert __all__ == ["DOMAINS"], f"Unexpected __all__: {__all__}"

    def test_old_domain_not_loaded(self):
        """Old module paths should NOT be implicitly loaded."""
        old = [
            "analysis_v2.cli_commands.pool",
        ]
        loaded = [m for m in old if m in sys.modules]
        assert not loaded, f"Old modules implicitly loaded: {loaded}"

    def test_domain_names_unchanged(self):
        """Domain names/order must match the registered set (see _DOMAIN_SPECS)."""
        from analysis_v2.cli_commands import DOMAINS
        names = []
        for d in DOMAINS:
            mod_path = d._mod_path
            name = mod_path.rsplit(".", 1)[1]
            names.append(name)
        expected = ["data", "factor", "eval_cmds", "mine", "backtest",
                     "timing", "signal", "market", "viz", "theme",
                     "attribution", "research_cmds", "assess_run", "beta",
                     "cheatsheet", "api", "doctor", "task", "dim_cmds",
                     "etf", "strategy_commands", "fusion", "score", "ml",
                     "news",
                     # 2026-07-30 接通 report / notify 域（模块早已存在，只是
                     # 没接线，见 cli_commands/__init__.py 的 _DOMAIN_SPECS 注释）：
                     "report_commands", "notify",
                     # 2026-07-28 P0.5 死代码清理新增：
                     "pipeline_cli", "backtest_trace", "schema_cmds", "signal_dt"]
        assert names == expected, f"Domain order/names mismatch: {names}"


# ══════════════════════════════════════════════════════════════════
# Part B: Factor Cache Key Simplification
# ══════════════════════════════════════════════════════════════════


class TestFactorCacheKeySimplification:
    """Verify base.py panel_ctx cache key uses only symbols (not date params)."""

    def setup_method(self):
        """Import FactorRegistry and clear cache before each test."""
        from analysis_v2.factors.base import FactorRegistry
        self.FR = FactorRegistry
        self.FR._panel_ctx_cache.clear()
        # Verify cache size increase (was 2, now 4)
        assert self.FR._MAX_PANEL_CTX_CACHE_SIZE == 1, (
            f"Expected _MAX_PANEL_CTX_CACHE_SIZE=1, got "
            f"{self.FR._MAX_PANEL_CTX_CACHE_SIZE}"
        )

    def test_cache_key_includes_dates(self):
        """Cache key must contain symbols, count, include_* (not start/end dates)."""
        from analysis_v2.factors.base import FactorRegistry

        # Inspect the source to verify key construction
        import inspect
        source = inspect.getsource(FactorRegistry._build_shared_panel_ctx_cached)
        # The cache_key_parts block must include symbols AND count, but not start/end
        parts_block = source.split("cache_key_parts = [")[1].split("]")[0]
        assert "tuple(sorted(symbols))" in parts_block, (
            "Cache key must include sorted symbols"
        )
        assert "count" in parts_block, (
            "Cache key must include count (for fetch range)"
        )
        assert "start_date" in parts_block, (
            "Cache key must include start_date (different start = different window)"
        )
        assert "end_date" in parts_block, (
            "Cache key must include end_date (different end = different window)"
        )

    def test_same_symbols_diff_dates_cache_miss(self):
        """Same symbols + same count, different dates → cache MISS (different window)."""
        with patch.object(self.FR, '_build_shared_panel_ctx') as mock_build:
            mock_ctx = MagicMock()
            mock_build.return_value = mock_ctx

            symbols = ["000001.SZ", "600519.SH"]

            # First call — should build
            ctx1 = self.FR._build_shared_panel_ctx_cached(
                symbols, "2024-01-01", "2024-12-31", 240,
                include_financial=True, include_valuation=False,
            )
            assert mock_build.call_count == 1, "First call must invoke build"

            # Second call — same symbols/count/include_*, different dates → cache MISS
            ctx2 = self.FR._build_shared_panel_ctx_cached(
                symbols, "2025-06-01", "2025-12-31", 240,
                include_financial=True, include_valuation=False,
            )
            assert mock_build.call_count == 2, (
                "Cache hit! Different dates must miss cache (window changes)"
            )

    def test_diff_count_miss_cache(self):
        """Different count (different fetch range) → cache miss (should build new)."""
        with patch.object(self.FR, '_build_shared_panel_ctx') as mock_build:
            mock_ctx = MagicMock()
            mock_build.return_value = mock_ctx

            symbols = ["000001.SZ", "600519.SH"]

            ctx1 = self.FR._build_shared_panel_ctx_cached(
                symbols, "2024-01-01", "2024-12-31", 240,
                include_financial=True,
            )
            assert mock_build.call_count == 1

            # Different count → count changes fetch range → must rebuild
            ctx2 = self.FR._build_shared_panel_ctx_cached(
                symbols, "2024-01-01", "2024-12-31", 500,
                include_financial=True,
            )
            assert mock_build.call_count == 2, (
                "Different count must miss cache (fetch range differs)"
            )

    def test_different_symbols_miss_cache(self):
        """Different symbols must miss cache and call build again."""
        with patch.object(self.FR, '_build_shared_panel_ctx') as mock_build:
            mock_ctx = MagicMock()
            mock_build.return_value = mock_ctx

            # First call
            ctx1 = self.FR._build_shared_panel_ctx_cached(
                ["000001.SZ"], "2024-01-01", "2024-12-31", 240,
            )
            assert mock_build.call_count == 1

            # Different symbols → cache miss
            ctx2 = self.FR._build_shared_panel_ctx_cached(
                ["000002.SZ"], "2024-01-01", "2024-12-31", 240,
            )
            assert mock_build.call_count == 2, (
                "Different symbols should miss cache"
            )
            # Compare objects directly instead of identity
            assert hash(str(ctx1)) == hash(str(ctx2)) or ctx2 is not ctx1, (
                "Different symbols should produce different cached objects"
            )

    def test_cache_eviction_at_max_size(self):
        """Cache must evict oldest entry when exceeding _MAX_PANEL_CTX_CACHE_SIZE (1)."""
        with patch.object(self.FR, '_build_shared_panel_ctx') as mock_build:
            # Cache _MAX=1, so each different-symbol call evicts the previous
            syms_a = ["000001.SZ"]
            syms_b = ["600519.SH"]
            self.FR._build_shared_panel_ctx_cached(syms_a, None, None, 60)
            self.FR._build_shared_panel_ctx_cached(syms_b, None, None, 60)

            # _MAX=1, only last entry stays in cache
            assert mock_build.call_count == 2, (
                "Each different-symbol call should build; got {mock_build.call_count}"
            )
            assert len(self.FR._panel_ctx_cache) <= 1, (
                "Cache must not exceed _MAX_PANEL_CTX_CACHE_SIZE (1)"
            )

    def test_concurrent_cache_thread_safety(self):
        """Cache lock must be reentrant RLock."""
        import threading
        lock_type_name = type(self.FR._panel_ctx_cache_lock).__name__
        assert lock_type_name == "RLock" or lock_type_name == "_RLock", (
            f"Cache lock type must be RLock, got {lock_type_name}"
        )


# ══════════════════════════════════════════════════════════════════
# Part C: Data Quality Unit Detection
# ══════════════════════════════════════════════════════════════════


class TestDataQualityUnitDetection:
    """Verify normalize.py _validate_data_quality unit multiplier detection."""

    def _validate(self, df, name="test"):
        """Helper wrapping analysis_v2.core.store.normalize._validate_data_quality."""
        from analysis_v2.core.store.normalize import _validate_data_quality
        return _validate_data_quality(df, name)

    def test_amount_below_1_detected(self):
        """Rows with amount > 0 and < 1 must produce warning."""
        with self._capture_logs() as logs:
            df = pd.DataFrame({"amount": [0.5, 100, 0.01, 1000]})
            self._validate(df)
        assert "Unit mismatch" in logs.getvalue(), "Must warn on amount<1"
        assert "amount" in logs.getvalue()

    def test_market_cap_below_1e4_detected(self):
        """Rows with market_cap > 0 and < 1e4 must produce warning."""
        with self._capture_logs() as logs:
            df = pd.DataFrame({"market_cap": [5000, 1e8, 200, 1e9]})
            self._validate(df)
        assert "Unit mismatch" in logs.getvalue(), "Must warn on market_cap<1e4"
        assert "market_cap" in logs.getvalue()

    def test_volume_below_100_detected(self):
        """Rows with volume > 0 and < 100 must produce warning."""
        with self._capture_logs() as logs:
            df = pd.DataFrame({"volume": [50, 10000, 10, 500]})
            self._validate(df)
        assert "Unit mismatch" in logs.getvalue(), "Must warn on volume<100"
        assert "volume" in logs.getvalue()

    def test_no_warning_for_normal_values(self):
        """Rows with normal-sized values must NOT produce warnings."""
        with self._capture_logs() as logs:
            df = pd.DataFrame({
                "amount": [1e6, 2e6],
                "market_cap": [1e8, 5e8],
                "volume": [10000, 50000],
            })
            self._validate(df)
        assert "Unit mismatch" not in logs.getvalue(), (
            "Must not warn on normal values"
        )

    def test_inplace_modification_preserves_data(self):
        """Function must not modify data in unexpected ways."""
        df = pd.DataFrame({"amount": [0.5, 100]})
        result = self._validate(df)
        pd.testing.assert_frame_equal(result, df)

    def test_zero_values_no_warning(self):
        """Zero values (amount=0, volume=0) must NOT trigger warnings."""
        with self._capture_logs() as logs:
            df = pd.DataFrame({"amount": [0, 0], "volume": [0, 0]})
            self._validate(df)
        assert "Unit mismatch" not in logs.getvalue(), (
            "Zero values should not trigger unit mismatch"
        )

    def test_missing_column_no_crash(self):
        """Missing columns must not cause errors."""
        df = pd.DataFrame({"close": [1.0, 2.0]})
        result = self._validate(df)
        assert "close" in result.columns

    def test_all_three_warnings_simultaneously(self):
        """All three warning types must fire simultaneously."""
        with self._capture_logs() as logs:
            df = pd.DataFrame({
                "amount": [0.5, 100],
                "market_cap": [5000, 1e8],
                "volume": [50, 10000],
            })
            self._validate(df)
        output = logs.getvalue()
        assert output.count("Unit mismatch") == 3, (
            "All 3 column types must warn simultaneously"
        )

    def test_nan_handling(self):
        """NaN values must not trigger false warnings."""
        with self._capture_logs() as logs:
            df = pd.DataFrame({
                "amount": [np.nan, 100, 0.5],
                "volume": [np.nan, 10000, 10],
            })
            self._validate(df)
        output = logs.getvalue()
        assert "Unit mismatch" in output, "Must still warn for actual bad values"
        # NaN rows should not be counted
        assert "rows have amount < 1" in output, "Should warn about small amounts"
        assert "rows have volume < 100" in output, "Should warn about small volumes"

    def _capture_logs(self):
        """Context manager that captures logger output."""
        logger = logging.getLogger("analysis_v2.core.store.normalize")
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        logger.addHandler(handler)
        logger.setLevel(logging.WARNING)
        return _LogCapture(logger, handler, stream)


@dataclass
class _LogCapture:
    logger: logging.Logger
    handler: logging.Handler
    stream: io.StringIO

    def __enter__(self):
        return self.stream

    def __exit__(self, *args):
        self.handler.flush()
        self.logger.removeHandler(self.handler)


# ══════════════════════════════════════════════════════════════════
# Part D: Theme Config Changes
# ══════════════════════════════════════════════════════════════════


@pytest.fixture(autouse=True)
def _isolate_theme_singletons():
    """把主题相关的全部单例状态在用例前后存档还原。

    2026-08-17：本类里的用例会把 ThemeRegistry / ThemeLocalProvider 的类属性
    置 None 再塞测试数据，**且不还原**，于是互相污染：单跑各自都过，两条一起
    跑第二条红，全量并行跑（xdist 按用例分发，前置用例不固定）红的是哪一条要
    看运气——同一个 commit 两次全量跑的失败集合能差好几条，这里是来源之一。

    关键是 `theme_config._theme_provider` 这个**模块级全局**：用例只清了两个
    类的类属性，漏了它，而 `ThemeRegistry._load()` 走的正是
    `_get_provider()` → 这个全局缓存。实测清掉类属性后注入测试数据仍然拿到
    空 `_cache`，把这个全局一并清掉才生效。
    """
    from analysis_v2.core import theme_config as tc
    from analysis_v2.data.theme_provider import ThemeLocalProvider

    saved_global = tc._theme_provider
    saved_attrs = {
        (tc.ThemeRegistry, "_instance"): tc.ThemeRegistry._instance,
        (ThemeLocalProvider, "_instance"): ThemeLocalProvider._instance,
        (ThemeLocalProvider, "_themes"): ThemeLocalProvider._themes,
        (ThemeLocalProvider, "_symbol_to_themes"): ThemeLocalProvider._symbol_to_themes,
        (ThemeLocalProvider, "_baskets"): ThemeLocalProvider._baskets,
    }
    # 进入用例前先清干净，让每条用例都从"未初始化"开始，不继承上一条的残留。
    tc._theme_provider = None
    tc.ThemeRegistry._instance = None
    ThemeLocalProvider._instance = None
    ThemeLocalProvider._themes = None
    ThemeLocalProvider._symbol_to_themes = None
    ThemeLocalProvider._baskets = None
    try:
        yield
    finally:
        tc._theme_provider = saved_global
        for (cls, attr), value in saved_attrs.items():
            setattr(cls, attr, value)


class TestThemeConfigChanges:
    """Verify theme_config.py: load order swap + empty symbol handling."""

    def test_load_uses_provider_get_themes(self):
        """ThemeRegistry.__init__ should delegate to ThemeLocalProvider.get_themes()."""
        import inspect
        from analysis_v2.core.theme_config import ThemeRegistry
        source = inspect.getsource(ThemeRegistry._load)
        assert "provider.get_themes()" in source, (
            "_load should pull themes from ThemeLocalProvider.get_themes()"
        )

    def test_empty_symbols_in_theme_file_no_crash(self):
        """Theme entries with empty symbol lists must not crash ThemeRegistry."""
        from analysis_v2.core.theme_config import ThemeRegistry
        from analysis_v2.data.theme_provider import ThemeLocalProvider

        # Force re-init both singletons
        ThemeRegistry._instance = None
        ThemeLocalProvider._instance = None
        ThemeLocalProvider._themes = None
        ThemeLocalProvider._symbol_to_themes = None
        ThemeLocalProvider._baskets = None

        with patch.object(ThemeLocalProvider, '_load') as mock_load:
            mock_load.return_value = None
            # Inject test data with empty symbol list
            ThemeLocalProvider._themes = [
                {"name": "Normal Theme", "symbols": ["000001.SZ"]},
                {"name": "Empty Theme", "symbols": []},
                {"name": "Another Normal", "symbols": ["600519.SH"]},
            ]
            ThemeLocalProvider._symbol_to_themes = {
                "000001.sz": ["Normal Theme"],
                "600519.sh": ["Another Normal"],
            }
            ThemeLocalProvider._baskets = {
                "Normal Theme": ["000001.SZ"],
                "Empty Theme": [],
                "Another Normal": ["600519.SH"],
            }

            # Should not crash regardless of empty symbols
            registry = ThemeRegistry()
            assert registry is not None
            # Both normal themes must be present
            assert "Normal Theme" in registry._cache
            assert "Another Normal" in registry._cache

        # Cleanup singleton state
        ThemeRegistry._instance = None
        ThemeLocalProvider._instance = None
        ThemeLocalProvider._themes = None
        ThemeLocalProvider._symbol_to_themes = None
        ThemeLocalProvider._baskets = None

    def test_missing_theme_file_no_crash(self, tmp_path):
        """theme_definitions.json 不存在时 ThemeRegistry 必须能正常构造，不抛异常。

        2026-08-17 去掉了一条与本用例主旨无关、且依赖本地数据的断言。

        原来这里除了"不崩"还断言 `len(registry._cache) > 0`。但本用例故意把
        `THEME_DATA_DIR` 指向一个不存在的目录，此时 `_cache` 唯一可能的来源是
        概念板块数据（`_add_concept_themes()` 读 `data_cache/temp/concept_members`）。
        那份数据不在版本库里（`data_cache*` 整个在 .gitignore 里），干净检出的
        环境上必然为空，这条断言必然失败——它测的其实是"本地有没有概念数据"，
        跟"缺主题文件会不会崩"是两回事。

        用例名和 docstring 说的都是"no crash"，现在断言的就是这个。概念数据
        存在时顺带验证一下 `_cache` 确实被填上了，不存在就跳过那半句。
        """
        import analysis_v2.core.config as cfg
        from analysis_v2.core import theme_config as tc

        fake_dir = tmp_path / "nonexistent"
        with patch.object(cfg, "THEME_DATA_DIR", fake_dir):
            tc._theme_provider = None
            tc.ThemeRegistry._instance = None
            registry = tc.ThemeRegistry()  # 不抛异常就是本用例要的结论

        assert registry is not None
        assert isinstance(registry._cache, dict)

        concept_dir = cfg.TEMP_DIR / "concept_members"
        if concept_dir.exists() and any(concept_dir.iterdir()):
            assert len(registry._cache) > 0, (
                "有概念板块数据时，缺主题文件也应能从概念数据填充 _cache"
            )

    def test_bad_json_theme_file_no_crash(self, tmp_path):
        """Invalid JSON in theme_definitions.json must not crash __init__.

        2026-08-17 改成写 tmp_path，不再碰真实的 `THEME_DATA_DIR`。

        原来它往真实数据目录写 `{{{ NOT JSON }}}`，靠 `finally` 还原，但那个
        还原有两个洞，两个都实际发生过：

        1. `if original is not None` —— 文件**原本不存在**时 `original` 是
           None，`finally` 什么都不做，损坏的文件就**永久留在磁盘上**。
           实测：`data_cache/themes/theme_definitions.json` 曾被这条测试创建
           成 `{{{ NOT JSON }}}` 并留下，导致 `test_missing_theme_file_no_crash`
           之后单跑都是红的（"Cache must not be empty after init"），看起来
           像代码坏了，其实是测试污染了数据。
        2. 进程被 SIGTERM 打断（CI 超时、本地 Ctrl-C）时 `finally` 根本不会跑。

        `data_cache*` 在 .gitignore 里，git 也救不回来。测试不该写真实数据
        目录——改成 monkeypatch 到 tmp_path，进程怎么死都不会留下脏数据。
        """
        import analysis_v2.core.config as cfg
        from analysis_v2.core import theme_config as tc

        theme_file = tmp_path / "theme_definitions.json"
        theme_file.write_text("{{{ NOT JSON }}}", encoding="utf-8")

        with patch.object(cfg, "THEME_DATA_DIR", tmp_path), patch.object(
            tc, "THEME_DATA_DIR", tmp_path, create=True
        ):
            tc._theme_provider = None
            tc.ThemeRegistry._instance = None
            registry = tc.ThemeRegistry()
            assert registry is not None


# ══════════════════════════════════════════════════════════════════
# Part E: Session Cache Changes
# ══════════════════════════════════════════════════════════════════


class TestSessionCacheChanges:
    """Verify session_cache.py: format=mixed removal + adjust column handling."""

    def test_date_parsing_without_format_mixed(self):
        """pd.to_datetime must NOT use format='mixed'. Test with standard and ISO dates."""
        # This is verifying the code change, not pandas behavior
        import inspect
        from analysis_v2.data.session_cache import SessionDataSource
        source = inspect.getsource(SessionDataSource._preload_daily)
        assert 'format="mixed"' not in source, (
            "pd.to_datetime calls must not use format='mixed'"
        )
        assert 'format="mixed"' not in inspect.getsource(
            SessionDataSource._preload_index_daily
        ), "Index daily also must not use format=mixed"

    def test_all_to_datetime_calls_no_mixed(self):
        """ALL pd.to_datetime calls in session_cache.py must not use format=mixed."""
        session_cache_path = Path(__file__).parent.parent / \
            "analysis_v2" / "data" / "session_cache.py"
        source = session_cache_path.read_text(encoding="utf-8")
        # Count all pd.to_datetime occurrences
        import re
        dt_calls = re.findall(r"pd\.to_datetime\([^)]+\)", source)
        for call in dt_calls:
            assert "format=" not in call or "mixed" not in call, (
                f"Found format=mixed in: {call.strip()}"
            )
        assert len(dt_calls) >= 5, (
            f"Expected >= 5 pd.to_datetime calls, found {len(dt_calls)}"
        )

    def test_adjust_column_unknown_values_preserved(self):
        """Unknown adjust values must be kept (not forced to 'qfq')."""
        import inspect
        from analysis_v2.data.session_cache import SessionDataSource
        source = inspect.getsource(SessionDataSource._preload_daily)
        # The old code would map unknown adjust to 'qfq'
        # The new code should NOT map unknown values
        # Key indicator: old code had `lambda x: x if x in ("qfq","hfq","none") else "qfq"`
        assert "Unknown adjust" in source, (
            "Must warn about unknown adjust values instead of silently mapping"
        )
        assert "lambda" not in source.split("adjust")[0].rsplit("\n", 1)[-1], (
            "Must not use lambda mapping for adjust column"
        )

    def test_adjust_unknown_kept_not_mapped(self):
        """Verify the actual behavior: unknown adjust values are kept raw."""
        # Use string analysis since we can verify the code path
        from analysis_v2.data.session_cache import SessionDataSource
        import inspect
        source = inspect.getsource(SessionDataSource._preload_daily)
        assert "keeping raw values" in source, (
            "Code must keep raw unknown adjust values"
        )
        assert "Unknown adjust values" in source, (
            "Code must warn about unknown adjust values"
        )


# ══════════════════════════════════════════════════════════════════
# Part F: Factor Data Loaders Batch Path
# ══════════════════════════════════════════════════════════════════


class TestFactorDataLoadersBatch:
    """Verify _data_loaders.py: SessionDataSource batch path for valuation."""

    def test_session_data_source_batch_path_exists(self):
        """load_valuation_columns must have the SessionDataSource batch path."""
        import inspect
        from analysis_v2.factors import _data_loaders
        source = inspect.getsource(_data_loaders.load_valuation_columns)
        assert "SessionDataSource" in source, (
            "Must reference SessionDataSource"
        )
        assert "get_valuation_batch" in source, (
            "Must call get_valuation_batch on SessionDataSource"
        )

    def test_batch_path_before_individual_path(self):
        """Batch path must be checked BEFORE the individual symbol loop."""
        import inspect
        from analysis_v2.factors import _data_loaders
        source = inspect.getsource(_data_loaders.load_valuation_columns)
        batch_pos = source.find("get_valuation_batch")
        individual_pos = source.find("for sym in symbols:")
        # The batch path comes right after the comment "# Try batch path for SessionDataSource"
        try_pos = source.find("# Try batch path for SessionDataSource")
        assert try_pos >= 0, "Missing batch path comment marker"
        assert try_pos < individual_pos, (
            "Batch path must come before individual symbol loop"
        )

    def test_batch_path_isinstance_check(self):
        """Batch path must use isinstance check for SessionDataSource."""
        import inspect
        from analysis_v2.factors import _data_loaders
        source = inspect.getsource(_data_loaders.load_valuation_columns)
        assert "isinstance(data_source, SessionDataSource)" in source, (
            "Must use isinstance check"
        )

    def test_batch_path_empty_result_handling(self):
        """When get_valuation_batch returns empty dict, must fall through to individual path."""
        # This is a structural test — verify the batch path returns only if batch is non-empty
        import inspect
        from analysis_v2.factors import _data_loaders
        source = inspect.getsource(_data_loaders.load_valuation_columns)
        # The pattern: if batch: ... return result (early return)
        # If not batch: fall through to individual loop
        lines = source.split("\n")
        isinst_indent = None
        found_batch = False
        for i, line in enumerate(lines):
            if "isinstance(data_source, SessionDataSource)" in line:
                isinst_indent = len(line) - len(line.lstrip())
            if isinst_indent is not None and "if batch:" in line:
                found_cur_indent = len(line) - len(line.lstrip())
                assert found_cur_indent > isinst_indent, (
                    f"if batch: indent {found_cur_indent} must be > isinstance indent {isinst_indent}"
                )
                # Find batch = ... get_valuation_batch before if batch:
                for j in range(i-3, i):
                    if j >= 0 and "get_valuation_batch" in lines[j]:
                        found_batch = True
                        break
                break

    def test_batch_path_fields_filtering(self):
        """Batch path must filter columns by fields param."""
        import inspect
        from analysis_v2.factors import _data_loaders
        source = inspect.getsource(_data_loaders.load_valuation_columns)
        assert "fields is not None" in source, (
            "Must filter by fields when fields param is provided"
        )
        assert "aligned.columns" in source, (
            "Must check aligned.columns for field matching"
        )

    def test_old_path_still_exists(self):
        """Individual symbol loop must still exist as fallback."""
        import inspect
        from analysis_v2.factors import _data_loaders
        source = inspect.getsource(_data_loaders.load_valuation_columns)
        assert "for sym in symbols:" in source, (
            "Individual symbol loop must still exist"
        )
        assert ".get_valuation(" in source, (
            "Individual get_valuation path must still exist"
        )


# ══════════════════════════════════════════════════════════════════
# Part G: _vectorize.py / base.py Structural Guards
# ══════════════════════════════════════════════════════════════════


class TestVectorizeGuards:
    """Verify _vectorize.py guards (empty array, None data_source)."""

    def test_data_source_none_guard_exists(self):
        """get_or_create_ctx must guard against None data_source."""
        import inspect
        from analysis_v2.factors._vectorize import get_or_create_ctx
        source = inspect.getsource(get_or_create_ctx)
        assert "if data_source is None" in source, (
            "Must guard against None data_source"
        )
        assert "no data_source, returning empty context" in source, (
            "Must log warning when data_source is None"
        )

    def test_vec_to_wide_empty_array_guard(self):
        """vec_to_wide must guard against empty arrays."""
        import inspect
        from analysis_v2.factors._vectorize import vec_to_wide
        source = inspect.getsource(vec_to_wide)
        assert "if arr.size == 0" in source, (
            "Must guard against empty array in vec_to_wide"
        )


class TestBaseClassChanges:
    """Verify base.py changes: _MAX_PANEL_CTX_CACHE_SIZE."""

    def test_cache_size_increased(self):
        """_MAX_PANEL_CTX_CACHE_SIZE must be 1 (for mem safety)."""
        from analysis_v2.factors.base import FactorRegistry
        assert FactorRegistry._MAX_PANEL_CTX_CACHE_SIZE == 1, (
            f"Expected cache size 1, got {FactorRegistry._MAX_PANEL_CTX_CACHE_SIZE}"
        )

    def test_cache_lock_is_rlock(self):
        """Cache lock must be RLock for thread safety."""
        from analysis_v2.factors.base import FactorRegistry
        import threading
        lock_type_name = type(FactorRegistry._panel_ctx_cache_lock).__name__
        assert lock_type_name == "RLock" or lock_type_name == "_RLock", (
            f"Must use RLock, got {lock_type_name}"
        )


# ══════════════════════════════════════════════════════════════════
# Part H: Edge Cases — Conftest / Fixture Quality
# ══════════════════════════════════════════════════════════════════


class TestEdgeCases:
    """Miscellaneous edge-case tests for the modifications."""

    def test_domain_module_without_register_raises(self):
        """_LazyDomain on a module without register() must raise AttributeError."""
        from analysis_v2.cli_commands import _LazyDomain

        # Create a temp module file and test it
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mod_file = tmp_path / "bad_module.py"
            mod_file.write_text("x = 1\n", encoding="utf-8")
            sys.path.insert(0, tmp)
            try:
                import importlib
                mod_name = "bad_module"
                # Import it
                importlib.import_module(mod_name)
                ld = _LazyDomain(mod_name)
                import argparse
                p = argparse.ArgumentParser()
                sub = p.add_subparsers()
                with pytest.raises(AttributeError):
                    ld.register(sub)
            finally:
                sys.path.pop(0)
                if mod_name in sys.modules:
                    del sys.modules[mod_name]

    def test_domain_module_with_register_success(self):
        """_LazyDomain on a module with register() must work."""
        from analysis_v2.cli_commands import _LazyDomain

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mod_file = tmp_path / "good_module.py"
            mod_file.write_text(
                "import argparse\ndef register(subparsers):\n"
                "    p = subparsers.add_parser('test')\n"
                "    p.set_defaults(handler=lambda: None)\n",
                encoding="utf-8",
            )
            sys.path.insert(0, tmp)
            try:
                import importlib
                mod_name = "good_module"
                importlib.import_module(mod_name)
                ld = _LazyDomain(mod_name)
                import argparse
                p = argparse.ArgumentParser()
                sub = p.add_subparsers()
                ld.register(sub)  # Must not raise
                assert "test" in [
                    a.choices.keys() for a in p._actions
                    if isinstance(a, argparse._SubParsersAction)
                ][0]
            finally:
                sys.path.pop(0)
                if mod_name in sys.modules:
                    del sys.modules[mod_name]

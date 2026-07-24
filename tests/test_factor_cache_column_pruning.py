"""FactorCache 列剪枝回归测试.

回归 Bug: `_load_date_parquet` 在因子名"精确命中" parquet 列时, 旧代码
读全量列 (无 `columns=` 参数) + `_build_panels` 为所有读取到的列构建面板.
导致循环 `cache.get(name, ...)` 919 次时, 每次加载同一个 parquet 文件全部
128+ 列, 缓存键不同又无去重, 估算 ~311 GB 内存.

修复: 精确命中也做列剪枝, `_build_panels` 接受 `factors` 过滤, 只构建
请求的因子对应的面板.

测试用合成 parquet (单文件多因子列) 直接喂 FactorCache, 不依赖真实数据缓存:
  - 精确命中: get("alpha_a") 只加载 alpha_a 一列
  - 大小写 fallback: get("alpha_a") 命中 mixed-case 列 ALPHA_A 仍工作
  - 不污染缓存: get() 后 _panels_cache 中只含请求的因子, 不含同文件其他因子
  - get_many 复用: 两因子来自同文件, 一次加载拿全 + 第二次命中缓存
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def _make_factor_dir(
    cache_dir: Path,
    date_str: str,
    file_name: str,
    columns: dict[str, list[float]],
) -> Path:
    """在 cache_dir/factors/<YYYY>/<MM-DD>/ 下写一个含多因子列的 parquet.

    columns: {col_name: values} — 自动加 date / symbol 两列, 长表
    """
    n = len(next(iter(columns.values())))
    sym_n = max(1, n // 10) if n else 0
    sym_n = max(1, sym_n)
    date_dir = cache_dir / "factors" / date_str[:4] / date_str
    date_dir.mkdir(parents=True, exist_ok=True)
    fpath = date_dir / file_name
    if not fpath.name.startswith("factors_"):
        fpath = date_dir / f"factors_{file_name}"
    rows = []
    dt = pd.Timestamp(date_str)
    for i in range(n):
        s = f"s{i % sym_n:04d}"
        row = {"date": dt, "symbol": s}
        for col, vals in columns.items():
            row[col] = vals[i]
        rows.append(row)
    df = pd.DataFrame(rows)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), fpath)
    return fpath


@pytest.fixture
def cache_with_factors(tmp_path):
    """构造一个含 2 个 parquet, 共 4 个因子列 (含 1 个 mixed-case) 的缓存."""
    n = 30
    rng = np.random.default_rng(42)
    _make_factor_dir(
        tmp_path,
        "2026-06-23",
        "factors_alpha.parquet",
        {
            "alpha_a": rng.normal(0, 1, n),
            "alpha_b": rng.normal(0, 1, n),
            "TALIB_RSI_14": rng.normal(50, 10, n),  # mixed-case 列
        },
    )
    _make_factor_dir(
        tmp_path,
        "2026-06-23",
        "factors_beta.parquet",
        {
            "beta_c": rng.normal(0, 1, n),
            "beta_d": rng.normal(0, 1, n),
        },
    )
    _make_factor_dir(
        tmp_path,
        "2026-06-24",
        "factors_alpha.parquet",
        {
            "alpha_a": rng.normal(0, 1, n),
            "alpha_b": rng.normal(0, 1, n),
            "TALIB_RSI_14": rng.normal(50, 10, n),
        },
    )
    _make_factor_dir(
        tmp_path,
        "2026-06-24",
        "factors_beta.parquet",
        {
            "beta_c": rng.normal(0, 1, n),
            "beta_d": rng.normal(0, 1, n),
        },
    )
    from analysis_v2.core.factor_cache import FactorCache

    return FactorCache(cache_dir=str(tmp_path))


class TestColumnPruning:
    """B 修复: 精确命中只读请求的列, 不读全文件."""

    def test_get_returns_requested_panel(self, cache_with_factors):
        """get('alpha_a') 返回 alpha_a 面板, 形状正确."""
        panel = cache_with_factors.get("alpha_a", "2026-06-23", "2026-06-24")
        assert isinstance(panel, pd.DataFrame)
        assert panel.shape[0] >= 1
        assert panel.shape[1] >= 1
        assert panel.index.name in ("date", None)

    def test_get_does_not_pollute_cache_with_other_factors(self, cache_with_factors):
        """关键回归: get('alpha_a') 后, _panels_cache 中该缓存条目只含 alpha_a, 不含 alpha_b/TALIB_RSI_14.

        旧实现会构建同 parquet 全部列的面板 (4 个/128+ 个), 是内存爆掉的根因.
        """
        # 触发一次 get
        cache_with_factors.get("alpha_a", "2026-06-23", "2026-06-24")
        # 检查内部缓存: 每个 sub|... 缓存条目应该只含 alpha_a 一个 panel
        cache = cache_with_factors._panels_cache
        assert len(cache) == 1, f"expected 1 cache entry, got {len(cache)}"
        panels_dict = next(iter(cache.values()))
        assert "alpha_a" in panels_dict
        # 旧 bug: 这 3 个同 parquet 兄弟列也被建了面板
        assert "alpha_b" not in panels_dict, (
            "alpha_b 未被请求, 不应被构建为面板 (列剪枝失效)"
        )
        assert "TALIB_RSI_14" not in panels_dict, (
            "TALIB_RSI_14 未被请求, 不应被构建为面板 (列剪枝失效)"
        )
        assert "beta_c" not in panels_dict, (
            "beta_c 在另一个 parquet, 未被请求, 不应被构建为面板"
        )

    def test_get_only_loads_requested_column_from_parquet(
        self, cache_with_factors, tmp_path
    ):
        """读 parquet 时只加 alpha_a 一列, 不读 alpha_b / TALIB_RSI_14.

        用 spy 在 _load_date_parquet 上检查 read_parquet 调用的 columns 参数.
        """
        import analysis_v2.core.factor_cache as fc_mod

        captured: list[list[str] | None] = []
        original = fc_mod.pd.read_parquet

        def spy_read_parquet(fp, columns=None, **kwargs):
            captured.append(list(columns) if columns is not None else None)
            return original(fp, columns=columns, **kwargs)

        try:
            fc_mod.pd.read_parquet = spy_read_parquet  # type: ignore[attr-defined]
            cache_with_factors.get("alpha_a", "2026-06-23", "2026-06-24")
        finally:
            fc_mod.pd.read_parquet = original  # type: ignore[attr-defined]

        # 2 天 × 2 parquet 文件 (alpha.parquet 命中, beta.parquet 不命中跳过)
        # 每天命中 alpha_a, alpha.parquet 读 1 次; beta.parquet 不命中被跳过
        non_none = [c for c in captured if c is not None]
        assert len(non_none) >= 2, (
            f"应至少 2 次列剪枝读取 (2 天各 1 次), got {non_none}"
        )
        # 列剪枝调用里只该有 date/symbol/alpha_a (顺序无关)
        for cols in non_none:
            assert set(cols) <= {"date", "symbol", "alpha_a"}, (
                f"额外列被加载: {cols} (列剪枝失效, 旧 bug 会读 alpha_b/TALIB_RSI_14 等)"
            )
        # 不该出现 None (全读) 调用 — 因为我们请求了具体因子
        assert all(c is not None for c in captured), (
            "精确命中下应做列剪枝, 但有 read_parquet 调用未传 columns= (全量读)"
        )


class TestCaseInsensitiveFallback:
    """B 修复后: 大小写 fallback 仍工作, 且只加载命中列."""

    def test_get_lowercase_finds_mixedcase_column(self, cache_with_factors):
        """请求 talib_rsi_14 (小写), 命中 TALIB_RSI_14, 应 resolve 出面板."""
        panel = cache_with_factors.get("talib_rsi_14", "2026-06-23", "2026-06-24")
        assert isinstance(panel, pd.DataFrame)
        assert not panel.empty, "大小写 fallback 失败: TALIB_RSI_14 未命中"

    def test_mixedcase_fallback_only_loads_matched_column(self, cache_with_factors):
        """talib_rsi_14 fallback 命中后, 不该附带加载 alpha_a / alpha_b 面板."""
        cache_with_factors.get("talib_rsi_14", "2026-06-23", "2026-06-24")
        cache = cache_with_factors._panels_cache
        assert len(cache) == 1
        panels = next(iter(cache.values()))
        # 修复后只构建被请求的因子对应面板, 且 mixed-case 列被规范成小写
        assert "talib_rsi_14" in panels, "fallback 命中后应规范成小写面板"
        assert "alpha_a" not in panels, "alpha_a 未被请求, 不应被加载 (列剪枝失效)"
        assert "alpha_b" not in panels
        assert "beta_c" not in panels


class TestGetManyReusesSingleLoad:
    """get_many(['alpha_a','alpha_b']) 单次加载拿全, 不再重复读 parquet."""

    def test_get_many_returns_both_factors(self, cache_with_factors):
        panels = cache_with_factors.get_many(
            ["alpha_a", "alpha_b"],
            "2026-06-23",
            "2026-06-24",
        )
        assert "alpha_a" in panels
        assert "alpha_b" in panels
        assert not panels["alpha_a"].empty
        assert not panels["alpha_b"].empty

    def test_get_many_only_loads_requested_columns(self, cache_with_factors):
        """get_many({'alpha_a','alpha_b'}) 不该附带构建 TALIB_RSI_14 / beta_* 面板."""
        cache_with_factors.get_many(
            ["alpha_a", "alpha_b"],
            "2026-06-23",
            "2026-06-24",
        )
        cache = cache_with_factors._panels_cache
        assert len(cache) == 1
        panels = next(iter(cache.values()))
        # alpha_a / alpha_b 必须有 (奇数大写命中, 同 lower 都 set 为 expected)
        keys_lower = {k.lower() for k in panels}
        assert "alpha_a" in keys_lower
        assert "alpha_b" in keys_lower
        # 不该有 talib / beta
        assert "talib_rsi_14" not in keys_lower, "未被请求, 不应构建"
        assert "beta_c" not in keys_lower
        assert "beta_d" not in keys_lower

    def test_get_many_does_not_full_read_parquet(self, cache_with_factors):
        """get_many 多因子同文件, 仍走列剪枝, 不出现 columns=None 全读."""
        import analysis_v2.core.factor_cache as fc_mod

        captured: list[list[str] | None] = []
        original = fc_mod.pd.read_parquet

        def spy_read_parquet(fp, columns=None, **kwargs):
            captured.append(list(columns) if columns is not None else None)
            return original(fp, columns=columns, **kwargs)

        try:
            fc_mod.pd.read_parquet = spy_read_parquet  # type: ignore[attr-defined]
            cache_with_factors.get_many(
                ["alpha_a", "alpha_b"],
                "2026-06-23",
                "2026-06-24",
            )
        finally:
            fc_mod.pd.read_parquet = original  # type: ignore[attr-defined]

        assert all(c is not None for c in captured), (
            "get_many 也应走列剪枝, 不应出现 columns=None 全量读"
        )
        # alpha.parquet 2 天各 1 次读, 每次只读 date/symbol/alpha_a/alpha_b
        alpha_reads = [c for c in captured if c is not None and "alpha_a" in c]
        assert len(alpha_reads) == 2, (
            f"alpha.parquet 应被读 2 次 (2 天各 1 次), got {alpha_reads}"
        )
        for cols in alpha_reads:
            assert set(cols) <= {"date", "symbol", "alpha_a", "alpha_b"}


class TestCacheKeyReuse:
    """相同因子集合的二次调用应命中缓存, 不再读 parquet."""

    def test_second_call_hits_cache_no_parquet_read(self, cache_with_factors):
        """第一次 get → 加载. 第二次同样请求 → 命中 _panels_cache, 不读 parquet."""
        import analysis_v2.core.factor_cache as fc_mod

        cache_with_factors.get("alpha_a", "2026-06-23", "2026-06-24")

        captured: list[list[str] | None] = []
        original = fc_mod.pd.read_parquet

        def spy_read_parquet(fp, columns=None, **kwargs):
            captured.append(list(columns) if columns is not None else None)
            return original(fp, columns=columns, **kwargs)

        try:
            fc_mod.pd.read_parquet = spy_read_parquet  # type: ignore[attr-defined]
            cache_with_factors.get("alpha_a", "2026-06-23", "2026-06-24")
        finally:
            fc_mod.pd.read_parquet = original  # type: ignore[attr-defined]

        assert captured == [], (
            f"第二次相同请求应命中 _panels_cache, 0 次 parquet 读, got {captured}"
        )

    def test_two_distinct_factor_calls_do_not_dup_data(self, cache_with_factors):
        """get('alpha_a') 后 get('alpha_b') 应区分缓存键, 但合到同一缓存条目里也不该有重复加载冗余.

        本测试是 bug 的核心场景 (919 因子循环爆炸):
          - alpha_a 与 alpha_b 来自同一 parquet
          - 老逻辑: 第 2 次 get('alpha_b') 会再读全 parquet + 重建 128+ 面板
          - 新逻辑: 第 2 次 get('alpha_b') 仍只加 alpha_b, 不带 alpha_a, 不带 talib
        """
        cache_with_factors.get("alpha_a", "2026-06-23", "2026-06-24")
        cache_with_factors.get("alpha_b", "2026-06-23", "2026-06-24")

        cache = cache_with_factors._panels_cache
        # 两次独立 get 两个因子 → 因缓存键不同, 2 个独立条目
        assert len(cache) == 2, f"应有 2 个缓存条目, got {len(cache)}"
        # 但每个条目只含自己请求的那 1 个因子, 不串味
        for entry in cache.values():
            assert len(entry) == 1, (
                f"每个缓存条目应只含 1 个面板 (列剪枝后), 实际 {len(entry)}: {list(entry)}"
            )


class TestNoFactorsStillFullLoad:
    """factors=None (全量加载) 路径不变, 列剪枝只在 factors 不为 None 时生效."""

    def test_load_panels_no_factors_loads_all(self, cache_with_factors):
        """_load_panels(factors=None) 仍读全量, 构建所有列面板."""
        panels = cache_with_factors._load_panels(
            "2026-06-23", "2026-06-24", factors=None
        )
        # 5 个因子 (alpha_a, alpha_b, TALIB_RSI_14, beta_c, beta_d)
        keys_lower = {k.lower() for k in panels}
        assert "alpha_a" in keys_lower
        assert "alpha_b" in keys_lower
        assert "talib_rsi_14" in keys_lower
        assert "beta_c" in keys_lower
        assert "beta_d" in keys_lower

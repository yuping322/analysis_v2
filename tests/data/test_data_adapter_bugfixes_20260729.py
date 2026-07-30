"""tushare/akshare adapter 缺陷回归测试（2026-07-29 第二轮）

覆盖 analysis_v2/data/ 中 tushare_adapter.py / akshare_adapter.py /
concept_industry_mapping.py 的 7 个已修复缺陷：

1. tushare bulk get_valuation 的 fields= 里没有 ts_code，batch["ts_code"]
   必然 KeyError，"单次 API 返回全市场" 的优化从未真正生效过
2. tushare get_daily_basic 请求了不存在的字段 circulating_shares/pcf_ttm，
   真实字段名是 float_share；circulating_shares 恒为空
3. tushare 单股 get_stock_daily 的 pro_bar 失败回退路径里，qfq 复权锚点
   iloc[-1] 拿到的是请求窗口里最旧的一天（tushare daily() 倒序返回），
   不是最新一天，整段价格缩放系数用反
4. tushare pro_api 120+ 处直接调用完全没有限流重试保护，只有 4 处手动
   包了 _call_pro_with_retry
5. schema 声明的 pe_ttm 列，两个 provider 都不产出（tushare 的 pe_ttm 被
   重命名进了 pe_ratio，akshare 同理），实际永远是 NaN
6. concept_industry_mapping._load_industry_mapping 硬编码了具体某天的
   分区路径（fetch_date=2026-07-04），环境变了就读不到数据
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


# ── Bug 1+5: bulk get_valuation ts_code + pe_ttm ──────────────────────────


class TestBulkGetValuation:
    def _make_adapter(self):
        from analysis_v2.data.tushare_adapter import TushareDataSource

        adapter = TushareDataSource.__new__(TushareDataSource)
        adapter._pro = MagicMock()
        adapter._token = "fake"
        return adapter

    def test_bulk_fields_include_ts_code(self):
        """fields= 里必须有 ts_code，否则 batch["ts_code"] 直接 KeyError。

        batch 为空时代码会 fallback 到 per-symbol 路径（也会调
        _call_pro_with_retry，但走的是不需要 ts_code 的 per-symbol
        fields= 字符串）。这里只看第一次调用（bulk 路径本身）的 kwargs，
        不能让 fallback 调用覆盖掉它。
        """
        adapter = self._make_adapter()
        calls = []

        def fake_call(api_name, **kwargs):
            calls.append(kwargs)
            return pd.DataFrame()

        with patch.object(adapter, "_call_pro_with_retry", side_effect=fake_call):
            adapter.get_valuation(
                ["000001.SZ", "600519.SH"],
                start_date="2026-07-28",
                end_date="2026-07-28",
            )

        bulk_fields = calls[0]["fields"].split(",")
        assert "ts_code" in bulk_fields
        assert "pcf_ttm" not in bulk_fields

    def test_bulk_path_returns_per_symbol_frames_with_pe_ttm(self):
        """batch 路径吐出的每个 symbol 的 DataFrame 要有 pe_ratio 和 pe_ttm
        （相等，两者都是 TTM 口径），market_cap 要做万→元换算。"""
        adapter = self._make_adapter()
        synthetic = pd.DataFrame(
            {
                "ts_code": ["000001.SZ", "600519.SH"],
                "trade_date": ["20260728", "20260728"],
                "pe": [8.5, 25.0],
                "pe_ttm": [9.1, 26.3],
                "pb": [0.9, 8.2],
                "ps": [1.1, 9.9],
                "ps_ttm": [1.0, 9.5],
                "total_mv": [100.0, 20000.0],
                "circ_mv": [90.0, 19000.0],
                "turnover_rate": [0.5, 0.2],
                "dv_ratio": [3.0, 1.5],
                "dv_ttm": [3.0, 1.5],
            }
        )

        with patch.object(adapter, "_call_pro_with_retry", return_value=synthetic):
            result = adapter.get_valuation(
                ["000001.SZ", "600519.SH"],
                start_date="2026-07-28",
                end_date="2026-07-28",
            )

        assert isinstance(result, dict)
        assert set(result.keys()) == {"000001.SZ", "600519.SH"}
        row = result["000001.SZ"].iloc[0]
        assert row["pe_ratio"] == pytest.approx(9.1)
        assert row["pe_ttm"] == pytest.approx(9.1)
        assert row["market_cap"] == pytest.approx(100.0 * 10000)

    def test_single_symbol_get_valuation_has_pe_ttm(self):
        """per-symbol 路径同样要补 pe_ttm。"""
        adapter = self._make_adapter()
        synthetic = pd.DataFrame(
            {
                "trade_date": ["20260728"],
                "pe": [8.5],
                "pe_ttm": [9.1],
                "pb": [0.9],
                "ps": [1.1],
                "ps_ttm": [1.0],
                "total_mv": [100.0],
                "circ_mv": [90.0],
                "turnover_rate": [0.5],
                "dv_ratio": [3.0],
                "dv_ttm": [3.0],
            }
        )
        captured = {}

        def fake_call(api_name, **kwargs):
            captured.update(kwargs)
            return synthetic

        with patch.object(adapter, "_call_pro_with_retry", side_effect=fake_call):
            df = adapter.get_valuation(
                "000001.SZ", start_date="2026-07-28", end_date="2026-07-28"
            )

        assert "pcf_ttm" not in captured["fields"].split(",")
        assert df.iloc[0]["pe_ttm"] == pytest.approx(9.1)
        assert df.iloc[0]["pe_ratio"] == pytest.approx(9.1)


# ── Bug 2: get_daily_basic 字段名 ─────────────────────────────────────────


class TestGetDailyBasicFields:
    def _make_adapter(self):
        from analysis_v2.data.tushare_adapter import TushareDataSource

        adapter = TushareDataSource.__new__(TushareDataSource)
        adapter._pro = MagicMock()
        adapter._token = "fake"
        return adapter

    def test_requests_float_share_not_circulating_shares(self):
        """circulating_shares 不是 daily_basic 的合法字段名，真实字段是
        float_share；pcf_ttm 在 daily_basic 上根本不存在。"""
        adapter = self._make_adapter()
        captured = {}

        def fake_call(api_name, **kwargs):
            captured.update(kwargs)
            return pd.DataFrame()

        with patch.object(adapter, "_call_pro_with_retry", side_effect=fake_call):
            adapter.get_daily_basic(
                "000001.SZ", start_date="2026-07-01", end_date="2026-07-28"
            )

        fields = captured["fields"].split(",")
        assert "float_share" in fields
        assert "free_share" in fields
        assert "circulating_shares" not in fields
        assert "pcf_ttm" not in fields

    def test_float_share_renamed_to_circulating_shares(self):
        """拿到 tushare 真实返回的 float_share 列后，要 rename 成 schema
        用的 circulating_shares，否则这一列永远是 NaN（Bug 2 的症状）。"""
        adapter = self._make_adapter()
        synthetic = pd.DataFrame(
            {
                "trade_date": ["20260728"],
                "pe_ttm": [9.1],
                "pb": [0.9],
                "ps_ttm": [1.0],
                "total_mv": [100.0],
                "circ_mv": [90.0],
                "turnover_rate": [0.5],
                "turnover_rate_f": [0.6],
                "volume_ratio": [1.2],
                "total_share": [50.0],
                "float_share": [45.0],
                "free_share": [40.0],
                "dv_ratio": [3.0],
                "dv_ttm": [3.0],
            }
        )

        with patch.object(adapter, "_call_pro_with_retry", return_value=synthetic):
            df = adapter.get_daily_basic(
                "000001.SZ", start_date="2026-07-28", end_date="2026-07-28"
            )

        assert "circulating_shares" in df.columns
        assert df.iloc[0]["circulating_shares"] == pytest.approx(45.0)
        assert "float_share" not in df.columns


# ── Bug 3: qfq 复权锚点方向 ────────────────────────────────────────────────


class TestQfqAnchorDirection:
    def _make_adapter(self):
        from analysis_v2.data.tushare_adapter import TushareDataSource

        adapter = TushareDataSource.__new__(TushareDataSource)
        adapter._pro = MagicMock()
        adapter._ts = MagicMock()
        adapter._token = "fake"
        return adapter

    def test_qfq_anchors_to_latest_trade_date_not_oldest(self):
        """daily() 按 tushare 惯例倒序返回（最新在前）。窗口内最新一天
        factor=1.0（无未来复权事件），最旧一天 factor=0.5（历史发生过除权，
        早期 factor 更小）。qfq 收盘价在最新一天应该约等于原始收盘价
        （anchor=latest/latest=1），不应该被旧 anchor 放大。"""
        adapter = self._make_adapter()

        # pro_bar 直接失败，强制走 daily()+adj_factor() 回退分支
        adapter._ts.pro_bar.side_effect = RuntimeError("pro_bar unavailable")

        daily_df = pd.DataFrame(
            {
                "trade_date": ["20260728", "20260727", "20260726"],  # 倒序：最新在前
                "open": [10.0, 9.9, 9.8],
                "high": [10.2, 10.0, 9.9],
                "low": [9.8, 9.7, 9.6],
                "close": [10.1, 9.95, 9.85],
            }
        )
        adj_df = pd.DataFrame(
            {
                "trade_date": ["20260728", "20260727", "20260726"],
                "adj_factor": [1.0, 1.0, 0.5],  # 最旧一天的 factor 明显更小
            }
        )

        def fake_pro_call(name):
            if name == "daily":
                return daily_df
            if name == "adj_factor":
                return adj_df
            raise AssertionError(f"unexpected call: {name}")

        adapter._pro.daily = MagicMock(return_value=daily_df)
        adapter._pro.adj_factor = MagicMock(return_value=adj_df)

        df = adapter.get_stock_daily(
            "000001.SZ", start_date="2026-07-26", end_date="2026-07-28", adjust="qfq"
        )

        assert not df.empty
        latest_row = df.loc[df.index.max()]
        # 正确锚点（最新一天 factor=1.0）：qfq close ≈ raw close = 10.1
        # 错误锚点（旧实现拿最旧一天 factor=0.5）：会变成 10.1*1.0/0.5=20.2
        assert latest_row["close"] == pytest.approx(10.1, abs=0.01)


# ── Bug 4: 限流重试代理覆盖率 ──────────────────────────────────────────────


class TestRetryingProApi:
    def test_transparent_retry_on_rate_limit(self):
        """代理包裹后，任意 self._pro.<method>() 调用都要自动重试，
        不需要显式调 _call_pro_with_retry。"""
        from analysis_v2.data.tushare_adapter import _RetryingProApi

        raw = MagicMock()
        call_count = {"n": 0}

        def flaky(**kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("抱歉，您访问接口频率超限(500次/分钟)")
            return "ok"

        raw.some_endpoint = MagicMock(side_effect=flaky)

        proxy = _RetryingProApi(
            raw, patterns=("频率超限",), sleep_sec=0.0, max_retries=1
        )

        result = proxy.some_endpoint(ts_code="000001.SZ")

        assert result == "ok"
        assert call_count["n"] == 2

    def test_non_rate_limit_error_propagates_immediately(self):
        from analysis_v2.data.tushare_adapter import _RetryingProApi

        raw = MagicMock()
        raw.some_endpoint = MagicMock(side_effect=RuntimeError("network timeout"))
        proxy = _RetryingProApi(
            raw, patterns=("频率超限",), sleep_sec=0.0, max_retries=1
        )

        with pytest.raises(RuntimeError, match="network timeout"):
            proxy.some_endpoint()
        assert raw.some_endpoint.call_count == 1

    def test_non_callable_attribute_passes_through(self):
        from analysis_v2.data.tushare_adapter import _RetryingProApi

        raw = MagicMock()
        raw.some_flag = 42
        proxy = _RetryingProApi(raw, patterns=(), sleep_sec=0.0, max_retries=0)

        assert proxy.some_flag == 42

    def test_ensure_pro_wraps_pro_in_retrying_proxy(self, monkeypatch):
        """_ensure_pro() 之后 self._pro 必须是 _RetryingProApi，而不是裸
        pro_api 对象——否则 120+ 处调用点仍然没有重试保护。"""
        from analysis_v2.data.tushare_adapter import (
            TushareDataSource,
            _RetryingProApi,
        )

        adapter = TushareDataSource.__new__(TushareDataSource)
        adapter._token = "fake"
        adapter._pro = None
        adapter._ts = None

        fake_ts_module = MagicMock()
        fake_raw_pro = MagicMock()
        fake_ts_module.pro_api.return_value = fake_raw_pro

        with patch.dict("sys.modules", {"tushare": fake_ts_module}):
            adapter._ensure_pro()

        assert isinstance(adapter._pro, _RetryingProApi)
        assert adapter._pro._pro is fake_raw_pro

    def test_call_pro_with_retry_unwraps_proxy_to_avoid_double_retry(self):
        """_call_pro_with_retry 在生产环境下 self._pro 已经是代理；它必须
        拿代理内部包的原始 pro 对象调用，否则会和代理自己的重试嵌套。"""
        from analysis_v2.data.tushare_adapter import (
            TushareDataSource,
            _RetryingProApi,
        )

        adapter = TushareDataSource.__new__(TushareDataSource)
        adapter._token = "fake"
        raw = MagicMock()
        raw.daily_basic = MagicMock(return_value="raw-result")
        adapter._pro = _RetryingProApi(
            raw, patterns=("频率超限",), sleep_sec=0.0, max_retries=1
        )

        result = adapter._call_pro_with_retry("daily_basic", ts_code="000001.SZ")

        assert result == "raw-result"
        # 只应该调一次底层 raw.daily_basic，不应该经过代理再套一层
        assert raw.daily_basic.call_count == 1


# ── Bug 5 (akshare 侧): pe_ttm ─────────────────────────────────────────────


class TestAkshareGetValuationPeTtm:
    def test_pe_ttm_populated_from_pe_ratio(self, monkeypatch):
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        adapter = AKShareDataSource.__new__(AKShareDataSource)
        monkeypatch.setattr(adapter, "_require_available", lambda: None)
        monkeypatch.setattr(adapter, "_normalize_symbol", lambda s: s)

        synthetic = pd.DataFrame(
            {
                "数据日期": pd.to_datetime(["2026-07-28"]),
                "当日收盘价": [10.5],
                "总市值": [1e10],
                "流通市值": [9e9],
                "总股本": [1e9],
                "流通股本": [9e8],
                "PE(TTM)": [12.3],
                "PE(静)": [12.0],
                "市净率": [1.5],
                "市销率": [2.1],
            }
        )

        with patch(
            "analysis_v2.data.akshare_adapter.ak.stock_value_em", return_value=synthetic
        ):
            df = adapter.get_valuation("000001.SZ")

        assert not df.empty
        assert df.iloc[0]["pe_ttm"] == pytest.approx(12.3)
        assert df.iloc[0]["pe_ratio"] == pytest.approx(12.3)


# ── Bug 6: concept_industry_mapping 硬编码路径 ─────────────────────────────


class TestIndustryMappingLatestPartition:
    def test_reads_latest_partition_not_hardcoded_date(self, tmp_path, monkeypatch):
        import analysis_v2.data.concept_industry_mapping as cim
        from analysis_v2.core.schemas import TABLES
        from analysis_v2.core.store.manager import StoreManager

        manager = StoreManager(tmp_path / "market_data", table_registry=TABLES)
        monkeypatch.setattr(cim, "_manager", None)
        monkeypatch.setattr(cim, "_get_manager", lambda: manager)

        schema_def = TABLES.get("industry")
        part_root = manager._partition.raw_partition_path(
            "industry", schema_def.storage_layer, schema_def.partition_by
        )
        # 写两个分区：旧的（模拟历史硬编码日期）+ 新的（模拟增量同步后的最新数据，
        # 同一分区两行必须合并进同一次 write_table，否则第二次写会覆盖第一次）
        partitions = {
            "2026-07-04": [("000001.SZ", "银行")],
            "2026-07-20": [("000001.SZ", "银行"), ("600519.SH", "食品饮料")],
        }
        for fetch_date, rows in partitions.items():
            part_dir = part_root / f"fetch_date={fetch_date}"
            part_dir.mkdir(parents=True, exist_ok=True)
            symbols, industries = zip(*rows, strict=True)
            tbl = pa.table(
                {
                    "symbol": pa.array(symbols, pa.string()),
                    "industry_l1": pa.array(industries, pa.string()),
                    "fetch_date": pa.array(
                        [pd.Timestamp(fetch_date).date()] * len(rows), pa.date32()
                    ),
                }
            )
            pq.write_table(tbl, part_dir / "data.parquet")

        result = cim._load_industry_mapping()

        # 只有最新分区（07-20）里的两只股票，07-04 的旧数据不应该混进来
        assert result == {"000001.SZ": "银行", "600519.SH": "食品饮料"}

    def test_returns_empty_when_no_data(self, tmp_path, monkeypatch):
        import analysis_v2.data.concept_industry_mapping as cim
        from analysis_v2.core.schemas import TABLES
        from analysis_v2.core.store.manager import StoreManager

        manager = StoreManager(tmp_path / "market_data", table_registry=TABLES)
        monkeypatch.setattr(cim, "_manager", None)
        monkeypatch.setattr(cim, "_get_manager", lambda: manager)

        assert cim._load_industry_mapping() == {}

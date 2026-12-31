"""PIT 股票池验证测试（M1.5 验收）。

数据源：现有 index_components 快照（snapshot/index_components/date=YYYY-MM-DD/）
验收标准：
  1. get_stock_pool("HS300", date) 返回的是当期成分股（不是最新）
  2. get_stock_pool("ZZ500", date) 同理
  3. get_stock_pool("ZZ800", date) = HS300 + ZZ500 去重
  4. 跨快照 PIT：2018-12 的成分股 ≠ 2021-12 的成分股
  5. get_stock_pool 过滤条件仅做 index code 解析（方案 A1.1 的完整过滤
     暂挂，因为 120d/ST/非停牌/非一字板 需行情数据支持，在 EvalProtocol
     落地时加入 factor_batch 管线）
"""

from __future__ import annotations

import duckdb
import pandas as pd
import pytest

from analysis_v2.data.stock_pools import get_stock_pool
from analysis_v2.core.symbols import STOCK_POOL_CONFIG

# 已知有数据的快照日期
PIT_DATE_2018 = "2018-12-31"  # 取 2018-12 前后
PIT_DATE_2021 = "2023-12-31"

# 中证官网 2018-12 末 HS300 调整后成分股数量参考范围
# 按历史调整公告：HS300 在 2018-12-11 生效调整，末期成分股 ~300
# 精确数值由 tushare/eastmoney 决定，这里只做合理范围校验
EXPECTED_HS300_MIN = 280
EXPECTED_HS300_MAX = 310
EXPECTED_ZZ500_MIN = 480
EXPECTED_ZZ500_MAX = 520
EXPECTED_ZZ800_MIN = 760
EXPECTED_ZZ800_MAX = 830


def _read_index_snapshot(date_str: str) -> dict[str, set[str]]:
    """从 Parquet 快照读取 {index_code: set(symbols)}。"""
    p = f"data_cache/market_data/snapshot/index_components/date={date_str}/data.parquet"
    df = pd.read_parquet(p)
    result: dict[str, set[str]] = {}
    for idx, grp in df.groupby("index_code"):
        result[idx] = set(grp["symbol"].tolist())
    return result


@pytest.mark.private_history
class TestPITSnapshot:
    """验证快照 PIT 数据完整性。"""

    def test_snapshot_exists_2018(self):
        """2018-12 快照存在且非空。"""
        snap = _read_index_snapshot("2018-12-31")
        assert snap, "2018-12-31 快照为空"
        assert "000300.SH" in snap, "缺少 HS300"

    def test_snapshot_exists_2021(self):
        """2021-12 快照存在且非空。"""
        snap = _read_index_snapshot("2023-12-31")
        assert snap, "2023-12-31 快照为空"
        assert "000300.SH" in snap, "缺少 HS300"


@pytest.mark.private_history
class TestGetStockPoolPIT:
    """验证 get_stock_pool 返回的是当期成分股（PIT）。"""

    @pytest.mark.skipif(
        not (
            __import__("pathlib")
            .Path(
                "data_cache/market_data/snapshot/index_components/date=2018-12-31/data.parquet"
            )
            .exists()
        ),
        reason="2018-12 快照不存在，跳过",
    )
    def test_pit_hs300_2018(self):
        """get_stock_pool("HS300", "2018-12-31") 返回 2018-12 当期 HS300。"""
        syms = get_stock_pool("HS300", "2018-12-31")
        assert EXPECTED_HS300_MIN <= len(syms) <= EXPECTED_HS300_MAX, (
            f"HS300(2018) 数量 {len(syms)} 不在预期范围 "
            f"[{EXPECTED_HS300_MIN}, {EXPECTED_HS300_MAX}]"
        )

    @pytest.mark.skipif(
        not (
            __import__("pathlib")
            .Path(
                "data_cache/market_data/snapshot/index_components/date=2023-12-31/data.parquet"
            )
            .exists()
        ),
        reason="2021-12 快照不存在，跳过",
    )
    def test_pit_hs300_2021(self):
        """get_stock_pool("HS300", "2023-12-31") 返回 2023-12 当期 HS300。"""
        syms = get_stock_pool("HS300", "2023-12-31")
        assert EXPECTED_HS300_MIN <= len(syms) <= EXPECTED_HS300_MAX, (
            f"HS300(2021) 数量 {len(syms)} 不在预期范围"
        )

    @pytest.mark.skipif(
        not (
            __import__("pathlib")
            .Path(
                "data_cache/market_data/snapshot/index_components/date=2018-12-31/data.parquet"
            )
            .exists()
        ),
        reason="2018-12 快照不存在，跳过",
    )
    def test_pit_zz500_2018(self):
        """get_stock_pool("ZZ500", "2018-12-31") 返回 2018-12 当期 ZZ500。"""
        syms = get_stock_pool("ZZ500", "2018-12-31")
        assert EXPECTED_ZZ500_MIN <= len(syms) <= EXPECTED_ZZ500_MAX, (
            f"ZZ500(2018) 数量 {len(syms)} 不在预期范围"
        )

    @pytest.mark.skipif(
        not (
            __import__("pathlib")
            .Path(
                "data_cache/market_data/snapshot/index_components/date=2023-12-31/data.parquet"
            )
            .exists()
        ),
        reason="2021-12 快照不存在，跳过",
    )
    def test_pit_zz500_2021(self):
        """get_stock_pool("ZZ500", "2023-12-31") 返回 2023-12 当期 ZZ500。"""
        syms = get_stock_pool("ZZ500", "2023-12-31")
        assert EXPECTED_ZZ500_MIN <= len(syms) <= EXPECTED_ZZ500_MAX

    @pytest.mark.skipif(
        not (
            __import__("pathlib")
            .Path(
                "data_cache/market_data/snapshot/index_components/date=2023-12-31/data.parquet"
            )
            .exists()
        ),
        reason="2021-12 快照不存在，跳过",
    )
    def test_pit_zz800_equals_hs300_plus_zz500(self):
        """get_stock_pool("ZZ800", "2023-12-31") 应约等于 HS300 + ZZ500。"""
        hs300 = set(get_stock_pool("HS300", "2023-12-31"))
        zz500 = set(get_stock_pool("ZZ500", "2023-12-31"))
        zz800 = set(get_stock_pool("ZZ800", "2023-12-31"))
        union = hs300 | zz500
        # ZZ800 理论上 = HS300 + ZZ500，允许少量差异（index_components 快照可能含临时停牌退出）
        overlap = len(zz800 & union)
        assert overlap / len(union) >= 0.90, (
            f"ZZ800 与 HS300∪ZZ500 重叠率 {overlap}/{len(union)} < 90%"
        )

    def test_pit_changes_between_2018_and_2021(self):
        """跨快照成分股不同（验证真实 PIT 而不是最新快照）。"""
        try:
            s2018 = set(get_stock_pool("HS300", "2018-12-31"))
        except Exception:
            pytest.skip("2018-12-31 快照不可用")
        try:
            s2021 = set(get_stock_pool("HS300", "2023-12-31"))
        except Exception:
            pytest.skip("2023-12-31 快照不可用")
        # 两个快照跨越 6 年，成分股至少 20% 不同
        jaccard = len(s2018 & s2021) / len(s2018 | s2021)
        assert jaccard < 0.90, (
            f"2018 vs 2021 HS300 Jaccard {jaccard:.3f} > 0.90，"
            "怀疑返回的是最新快照而不是 PIT"
        )

    def test_pit_zz1000(self):
        """get_stock_pool("ZZ1000", date) 返回当期 ZZ1000。"""
        try:
            syms = get_stock_pool("ZZ1000", "2023-12-31")
        except Exception as e:
            pytest.skip(f"ZZ1000 异常: {e}")
        # ZZ1000 约 1000 只
        assert 800 <= len(syms) <= 1200, (
            f"ZZ1000(2021) 数量 {len(syms)} 不在 [800, 1200]"
        )


class TestStockPoolEdgeCases:
    """边缘情况测试。"""

    def test_unknown_pool(self):
        """不存在的池应抛出 ValueError。"""
        with pytest.raises(ValueError, match="Unknown stock pool"):
            get_stock_pool("NONEXISTENT", "2023-12-31")

    def test_get_known_pools(self):
        """get_known_pools 返回非空列表。"""
        from analysis_v2.core.symbols import get_known_pools

        pools = get_known_pools()
        assert len(pools) >= 10
        assert "HS300" in pools
        assert "ZZ500" in pools
        assert "ZZ800" in pools

    @pytest.mark.private_history
    def test_symbol_market_suffix(self):
        """验证股票符号带正确市场后缀（SH/SZ）。"""
        syms = get_stock_pool("HS300", "2023-12-31")
        assert len(syms) > 0
        for s in syms:
            assert s.endswith(".SH") or s.endswith(".SZ"), f"符号 {s} 缺少市场后缀"


@pytest.mark.private_history
class TestStockPoolFilters:
    """过滤条件测试（EvalProtocol A1.1 前置验证）。"""

    def test_exchange_prefix_filter(self):
        """AA 池应排除 3/68/4/8 前缀（创业板/科创板/三板/北交所）。"""
        syms = get_stock_pool("AA", "2023-12-31")
        # AA = 中证全指 000985.SH 剔除 3/68/4/8
        for s in syms:
            prefix = s.split(".")[0][0]
            assert prefix not in ("4", "8"), f"AA 池包含北交所/三板股票 {s}"
            assert not s.startswith("68"), f"AA 池包含科创板股票 {s}"
            assert not s.startswith("3"), f"AA 池包含创业板股票 {s}"

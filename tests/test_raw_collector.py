"""Tests for analysis_v2.data.news.raw_collector — 全 mock，不打网络。"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.data.news.raw_collector import (
    RawNewsCollector,
    _md5,
    _norm_title,
)


class TestNormTitle:
    def test_strips_whitespace_and_punct(self):
        assert _norm_title("公司 发布：重大 利好！") == _norm_title("公司发布重大利好")

    def test_lowercases(self):
        assert _norm_title("ABC 利好") == _norm_title("abc利好")

    def test_fullwidth_and_halfwidth_punct(self):
        a = _norm_title("重组，获批。")
        b = _norm_title("重组,获批.")
        assert a == b


class TestClusterAndHashDistinctness:
    def test_same_title_diff_source_diff_content_hash_same_cluster(self):
        title = "某公司发布重大合同公告"
        norm = _norm_title(title)
        h1 = _md5(f"cls|{norm}")
        h2 = _md5(f"em|{norm}")
        cluster1 = _md5(norm)
        cluster2 = _md5(norm)
        assert h1 != h2
        assert cluster1 == cluster2

    def test_different_titles_different_cluster(self):
        c1 = _md5(_norm_title("公司A发布公告"))
        c2 = _md5(_norm_title("公司B发布公告"))
        assert c1 != c2


@pytest.fixture
def collector():
    return RawNewsCollector(ak_sources=["cls"], use_tushare=False)


def _fake_ak_flash_df() -> pd.DataFrame:
    """Mimic RawNewsCollector._fetch_ak_flash()'s own output contract (post pub_ts
    normalization) — this is what a mocked _fetch_ak_flash must return, not the
    raw akshare/adapter shape (which uses pub_time/pub_date before normalization)."""
    return pd.DataFrame(
        {
            "source_id": ["cls", "cls"],
            "source": ["财联社", "财联社"],
            "title": ["某公司发布重大合同公告", "某公司发布业绩预增公告"],
            "content": ["合同金额约1亿元", "预计净利润增长50%"],
            "url": ["", ""],
            "pub_ts": pd.to_datetime(["2024-01-15 19:30:00", "2024-01-15 19:31:00"]),
        }
    )


class TestPollOnceIdempotent:
    def test_poll_once_writes_new_and_second_poll_returns_zero(
        self, monkeypatch, tmp_path, collector
    ):
        # RawNewsCollector.__init__ binds its own StoreManager to a fixed base_dir;
        # override it directly so the write side targets tmp_path.
        from analysis_v2.schemas import TABLES
        from analysis_v2.core.store import StoreManager

        collector._manager = StoreManager(
            str(tmp_path / "market_data"), table_registry=TABLES
        )

        monkeypatch.setattr(
            "analysis_v2.data.news.raw_collector.RawNewsCollector._fetch_ak_flash",
            lambda _self: _fake_ak_flash_df(),
        )

        # _load_recent_hashes() 现在直接用 self._manager.read(...)（P6-B1，
        # 2026-08-07，见 raw_collector.py 同名方法 docstring），跟上面覆盖的
        # collector._manager 指向同一个 tmp base_dir，不需要再额外 patch
        # StorageDataSource（该类已随 storage.py 物理删除）。

        n1 = collector.poll_once()
        assert n1 == 2

        n2 = collector.poll_once()
        assert n2 == 0

    def test_empty_source_returns_zero(self, monkeypatch, collector):
        monkeypatch.setattr(
            "analysis_v2.data.news.raw_collector.RawNewsCollector._fetch_ak_flash",
            lambda _self: pd.DataFrame(),
        )
        assert collector.poll_once() == 0

    def test_short_titles_filtered(self, monkeypatch, collector):
        df = pd.DataFrame(
            {
                "source_id": ["cls"],
                "source": ["财联社"],
                "title": ["短"],
                "content": [""],
                "url": [""],
                "pub_time": pd.to_datetime(["2024-01-15 19:30:00"]),
            }
        )
        monkeypatch.setattr(
            "analysis_v2.data.news.raw_collector.RawNewsCollector._fetch_ak_flash",
            lambda _self: df,
        )
        assert collector.poll_once() == 0


# 2026-08-10：TestFetchAkFlashPubTsFallback（靠 monkeypatch
# AKShareDataSource.get_news_flash 注入假数据来测 _fetch_ak_flash 的
# pub_ts 兜底逻辑）随 akshare_adapter.py 按用户指示直接删除，不迁移——
# akshare_adapter.py 已不存在，_fetch_ak_flash 里的 import 现在总是
# ModuleNotFoundError（被 raw_collector.py 自己的 except 吞掉），这个
# monkeypatch 技巧再也无法注入数据，测的代码路径本身在生产里也已失效
# （见 raw_collector.py 模块 docstring）。

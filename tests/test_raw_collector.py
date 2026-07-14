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
        from analysis_v2.core.schemas import TABLES
        from analysis_v2.core.store import StoreManager

        collector._manager = StoreManager(
            str(tmp_path / "market_data"), table_registry=TABLES
        )

        monkeypatch.setattr(
            "analysis_v2.data.news.raw_collector.RawNewsCollector._fetch_ak_flash",
            lambda _self: _fake_ak_flash_df(),
        )

        # _load_recent_hashes() does `from analysis_v2.data.storage import
        # StorageDataSource` as a *local* import, so patch it at the source
        # module — the local import re-resolves the name at call time and
        # picks up this patched subclass pointed at the same tmp base_dir.
        import analysis_v2.data.storage as storage_mod

        class _PatchedStorageDataSource(storage_mod.StorageDataSource):
            def __init__(self):
                super().__init__(base_dir=str(tmp_path / "market_data"))

        monkeypatch.setattr(storage_mod, "StorageDataSource", _PatchedStorageDataSource)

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


class TestFetchAkFlashPubTsFallback:
    def test_sina_like_shape_no_pub_date_column(self, monkeypatch):
        """sina 形态: title==content, 只有 pub_time 无 pub_date, 不应报错。"""
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        df = pd.DataFrame(
            {
                "source_id": ["sina"],
                "source": ["新浪财经"],
                "title": ["市场传闻某公司获得重大订单"],
                "content": ["市场传闻某公司获得重大订单"],
                "pub_time": pd.to_datetime(["2024-01-15 20:00:00"]),
            }
        )

        def _fake_get_news_flash(self, sources=None, start_date=None, end_date=None):
            return df

        monkeypatch.setattr(AKShareDataSource, "get_news_flash", _fake_get_news_flash)

        c = RawNewsCollector(ak_sources=["sina"], use_tushare=False)
        out = c._fetch_ak_flash()
        assert not out.empty
        assert "pub_ts" in out.columns
        assert out["pub_ts"].notna().all()

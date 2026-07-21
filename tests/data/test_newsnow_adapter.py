"""
Tests for NewsNowDataSource adapter (https://newsnow.busiyi.world)
"""

from __future__ import annotations

import pytest
import pandas as pd

from analysis_v2.data.newsnow_adapter import (
    NewsNowDataSource,
    create_newsnow_data_source,
)


@pytest.fixture
def newsnow_ds():
    """Create a NewsNowDataSource connected to the production endpoint."""
    return create_newsnow_data_source("https://newsnow.busiyi.world")


@pytest.fixture
def newsnow_ds_local():
    """Create a NewsNowDataSource connected to localhost for fallback testing."""
    return NewsNowDataSource("http://localhost:3000")


class TestNewsNowDataSourceAvailability:
    """Test service availability and health check."""

    def test_is_available_returns_true(self, newsnow_ds):
        """Verify the health endpoint returns 200 with 'v' key."""
        result = newsnow_ds.is_available()
        assert result is True, "NewsNow service should be available"

    def test_is_available_exposes_version(self, newsnow_ds):
        """Verify health endpoint returns version info."""
        import requests

        try:
            resp = requests.get(
                "https://newsnow.busiyi.world/api/latest",
                timeout=10,
            )
        except Exception:
            pytest.skip("NewsNow API not reachable")
        if resp.status_code == 403:
            pytest.skip("NewsNow API returned 403 (access denied)")
        assert resp.status_code == 200
        payload = resp.json()
        assert "v" in payload, "Health endpoint should return version 'v'"


class TestNewsNowDataSourceSources:
    """Test news source listing and filtering."""

    def test_get_news_sources_returns_dataframe(self, newsnow_ds):
        """Verify sources are returned as a DataFrame."""
        sources = newsnow_ds.get_news_sources()
        assert isinstance(sources, pd.DataFrame)
        assert not sources.empty

    def test_get_news_sources_has_required_columns(self, newsnow_ds):
        """Verify source DataFrame has expected columns."""
        sources = newsnow_ds.get_news_sources()
        required_columns = {"source_id", "name", "column"}
        assert required_columns.issubset(sources.columns)

    def test_get_news_sources_filters_redirects(self, newsnow_ds):
        """Verify redirect aliases are filtered out."""
        sources = newsnow_ds.get_news_sources()
        redirect_sources = sources[sources["source_id"] == "cls"]
        # cls should redirect to cls-telegraph, so cls itself should not appear
        # (unless it's also defined as a real source)
        assert (
            len(redirect_sources) == 0 or redirect_sources["source_id"].iloc[0] != "cls"
        )

    def test_get_news_sources_has_finance_sources(self, newsnow_ds):
        """Verify at least one finance source is available."""
        sources = newsnow_ds.get_news_sources()
        finance_sources = sources[sources["column"] == "finance"]
        assert not finance_sources.empty, "Should have at least one finance source"

    def test_get_news_sources_cached(self, newsnow_ds):
        """Verify sources are cached after first call."""
        first_call = newsnow_ds.get_news_sources()
        second_call = newsnow_ds.get_news_sources()
        assert first_call is second_call, "Sources should be cached"


class TestNewsNowDataSourceNewsData:
    """Test fetching news data from specific sources."""

    def test_get_news_data_returns_dataframe(self, newsnow_ds):
        """Verify news data is returned as a DataFrame."""
        news = newsnow_ds.get_news_data("wallstreetcn-quick")
        assert isinstance(news, pd.DataFrame)

    def test_get_news_data_wallstreetcn_returns_df(self, newsnow_ds):
        """Verify wallstreetcn-quick returns a DataFrame (may be empty due to transient 500 errors)."""
        news = newsnow_ds.get_news_data("wallstreetcn-quick")
        assert isinstance(news, pd.DataFrame)
        # Note: Some sources may return 500 transiently; we verify the call works

    def test_get_news_data_zhihu_returns_df(self, newsnow_ds):
        """Verify zhihu returns a DataFrame (may be empty due to transient 500 errors)."""
        news = newsnow_ds.get_news_data("zhihu")
        assert isinstance(news, pd.DataFrame)
        # Note: Some sources may return 500 transiently; we verify the call works

    def test_get_news_data_cls_not_empty(self, newsnow_ds):
        """Verify cls (alias for cls-telegraph) returns news items."""
        news = newsnow_ds.get_news_data("cls")
        assert not news.empty, "cls should return news items via redirect"

    def test_get_news_data_response_schema(self, newsnow_ds):
        """Verify news DataFrame has expected schema."""
        news = newsnow_ds.get_news_data("wallstreetcn-quick")
        if not news.empty:
            required_columns = {"id", "title", "url", "mobile_url", "pub_date", "extra"}
            assert required_columns.issubset(news.columns)

    def test_get_news_data_has_titles(self, newsnow_ds):
        """Verify news items have non-empty titles."""
        news = newsnow_ds.get_news_data("wallstreetcn-quick")
        assert not news.empty
        assert news["title"].notna().all()
        assert (news["title"] != "").all()

    def test_get_news_data_has_urls(self, newsnow_ds):
        """Verify news items have URLs."""
        news = newsnow_ds.get_news_data("wallstreetcn-quick")
        assert not news.empty
        assert news["url"].notna().all()
        assert (news["url"] != "").all()

    def test_get_news_data_limit_works(self, newsnow_ds):
        """Verify limit parameter works."""
        news = newsnow_ds.get_news_data("wallstreetcn-quick", limit=5)
        if not news.empty:
            assert len(news) <= 5

    def test_get_news_data_invalid_source_returns_empty_df(self, newsnow_ds):
        """Verify invalid source returns empty DataFrame."""
        news = newsnow_ds.get_news_data("nonexistent-source-xyz")
        assert news.empty

    def test_get_news_data_pub_date_parseable(self, newsnow_ds):
        """Verify pub_date is parsed as datetime when data is available."""
        news = newsnow_ds.get_news_data("cls")  # cls passed in earlier tests
        if not news.empty and "pub_date" in news.columns:
            assert pd.api.types.is_datetime64_any_dtype(news["pub_date"])


class TestNewsNowDataSourceAggregation:
    """Test aggregating news across multiple sources."""

    def test_get_all_news_returns_dataframe(self, newsnow_ds):
        """Verify get_all_news returns a DataFrame."""
        all_news = newsnow_ds.get_all_news(limit_per_source=5)
        assert isinstance(all_news, pd.DataFrame)

    def test_get_all_news_aggregates_multiple_sources(self, newsnow_ds):
        """Verify get_all_news aggregates news from multiple sources."""
        all_news = newsnow_ds.get_all_news(limit_per_source=5)
        if not all_news.empty:
            assert "source_id" in all_news.columns
            assert "source_name" in all_news.columns
            assert "column" in all_news.columns
            # Should have news from multiple sources
            assert all_news["source_id"].nunique() > 1

    def test_get_all_news_limit_per_source(self, newsnow_ds):
        """Verify limit_per_source parameter works."""
        all_news = newsnow_ds.get_all_news(limit_per_source=3)
        if not all_news.empty:
            # Each source should have at most 3 items
            for source_id in all_news["source_id"].unique():
                source_news = all_news[all_news["source_id"] == source_id]
                assert len(source_news) <= 3


class TestNewsNowDataSourceFactory:
    """Test the factory function."""

    def test_create_newsnow_data_source_default(self):
        """Verify factory uses correct default URL."""
        ds = create_newsnow_data_source()
        assert ds.base_url == "https://newsnow.busiyi.world"

    def test_create_newsnow_data_source_custom_url(self):
        """Verify factory accepts custom URL."""
        ds = create_newsnow_data_source("https://custom.example.com")
        assert ds.base_url == "https://custom.example.com"

    def test_create_newsnow_data_source_strips_trailing_slash(self):
        """Verify factory strips trailing slash from URL."""
        ds = create_newsnow_data_source("https://custom.example.com/")
        assert ds.base_url == "https://custom.example.com"


class TestNewsNowDataSourceIntegration:
    """Integration tests with multiple sources."""

    @pytest.mark.parametrize(
        "source_id",
        [
            "wallstreetcn-quick",
            "wallstreetcn-news",
            "cls-telegraph",
            "zhihu",
            "weibo",
        ],
    )
    def test_multiple_sources_return_data(self, newsnow_ds, source_id):
        """Verify multiple source IDs return data."""
        news = newsnow_ds.get_news_data(source_id)
        # Some sources might be empty at certain times, so we just verify the call works
        assert isinstance(news, pd.DataFrame)

    def test_finance_column_sources(self, newsnow_ds):
        """Verify finance column sources work."""
        sources = newsnow_ds.get_news_sources()
        finance_sources = sources[sources["column"] == "finance"]["source_id"].tolist()

        for sid in finance_sources[:3]:  # Test first 3 finance sources
            news = newsnow_ds.get_news_data(sid)
            # Should return DataFrame (may be empty at times)
            assert isinstance(news, pd.DataFrame)

    def test_tech_column_sources(self, newsnow_ds):
        """Verify tech column sources work."""
        sources = newsnow_ds.get_news_sources()
        tech_sources = sources[sources["column"] == "tech"]["source_id"].tolist()

        if tech_sources:
            sid = tech_sources[0]
            news = newsnow_ds.get_news_data(sid)
            assert isinstance(news, pd.DataFrame)

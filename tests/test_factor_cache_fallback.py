"""A cache miss must follow the current data context, even for an existing cache."""

from types import SimpleNamespace

import pandas as pd

from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.data.context import DataSourceContext


def test_panel_fallback_follows_temporary_source(tmp_path):
    cache = FactorCache(str(tmp_path))
    for price in (10, 20):
        expected = pd.DataFrame({"close": [price]})
        source = SimpleNamespace(
            get_market_panels=lambda frame=expected, **_kw: {"close": frame},
            get_meta_panel=lambda _table, frame=expected, **_kw: frame,
        )
        with DataSourceContext.temporary_data_source(source):
            panels = cache.load_market_panel("2024-01-01", "2024-01-02")
            pd.testing.assert_frame_equal(panels["close"], expected)
            pd.testing.assert_frame_equal(cache.load_meta_panel("stock_valuation"), expected)

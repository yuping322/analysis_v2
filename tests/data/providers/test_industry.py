"""MultiIndustry — as-of 行业分类测试（合成数据）。"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.core.exceptions import ProviderDataMissing
from analysis_v2.data.providers.industry import MultiIndustry


@pytest.fixture(autouse=True)
def _seed(manager, write_snapshots):
    before = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000002.SZ"],
            "industry_l1": ["银行", "房地产"],
            "industry_l2": ["国有银行", "住宅开发"],
            "industry_l3": ["", ""],
            "fetch_date": ["2024-01-01", "2024-01-01"],
        }
    )
    after = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000002.SZ"],
            "industry_l1": ["银行", "多元金融"],  # 000002.SZ 重新分类
            "industry_l2": ["国有银行", "信托"],
            "industry_l3": ["", ""],
            "fetch_date": ["2024-06-01", "2024-06-01"],
        }
    )
    write_snapshots(manager, "industry", before, "fetch_date")
    write_snapshots(manager, "industry", after, "fetch_date")


def test_classification_changes_across_reclassification_snapshot(manager):
    industry = MultiIndustry(scheme="sw", store=manager)

    before = industry.at(pd.Timestamp("2024-01-01"), 1)
    after = industry.at(pd.Timestamp("2024-06-01"), 1)

    assert before["000002.SZ"] == "房地产"
    assert after["000002.SZ"] == "多元金融"
    assert before["000001.SZ"] == after["000001.SZ"] == "银行"


def test_date_without_snapshot_raises(manager):
    industry = MultiIndustry(scheme="sw", store=manager)
    with pytest.raises(ProviderDataMissing):
        industry.at(pd.Timestamp("2024-03-15"), 1)


def test_level_selects_correct_column(manager):
    industry = MultiIndustry(scheme="sw", store=manager)
    l2 = industry.at(pd.Timestamp("2024-01-01"), 2)
    assert l2["000001.SZ"] == "国有银行"


def test_invalid_level_raises_value_error(manager):
    industry = MultiIndustry(scheme="sw", store=manager)
    with pytest.raises(ValueError, match="level"):
        industry.at(pd.Timestamp("2024-01-01"), 4)


def test_citic_scheme_has_no_data_source(manager):
    industry = MultiIndustry(scheme="citic", store=manager)
    with pytest.raises(ProviderDataMissing):
        industry.at(pd.Timestamp("2024-01-01"), 1)

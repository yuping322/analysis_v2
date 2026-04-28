#!/usr/bin/env python3
"""Test macro and financial deep interfaces across all available sources."""

import time
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource
from analysis_v2.data.lixinger_adapter import LixingerDataSource


@dataclass
class TestResult:
    interface_name: str
    source: str
    status: str
    latency_ms: float
    has_data: bool
    error_msg: Optional[str] = None


def test_interface(name: str, source: str, fn, **kwargs):
    """Test a single interface and return TestResult."""
    start = time.time()
    try:
        result = fn(**kwargs)
        latency = (time.time() - start) * 1000
        has_data = isinstance(result, pd.DataFrame) and not result.empty
        return TestResult(
            interface_name=name,
            source=source,
            status="OK",
            latency_ms=round(latency, 2),
            has_data=has_data,
        )
    except Exception as e:
        latency = (time.time() - start) * 1000
        return TestResult(
            interface_name=name,
            source=source,
            status="Failed",
            latency_ms=round(latency, 2),
            has_data=False,
            error_msg=str(e)[:120],
        )


def run_tests():
    results = []

    akshare = AKShareDataSource()
    eastmoney = EastMoneyDataSource()
    lixinger = LixingerDataSource()

    print("Testing Macro interfaces...")

    results.append(test_interface("get_cpi_data", "AKShare", akshare.get_cpi_data))
    results.append(test_interface("get_ppi_data", "AKShare", akshare.get_ppi_data))
    results.append(test_interface("get_m2_supply", "AKShare", akshare.get_m2_supply))
    results.append(test_interface("get_shibor_rate", "AKShare", akshare.get_shibor_rate))
    results.append(test_interface("get_gdp", "Lixinger", lixinger.get_gdp))
    results.append(test_interface("get_social_financing", "Lixinger", lixinger.get_social_financing))

    print("Testing Financial deep interfaces...")

    results.append(test_interface("get_finance_indicators", "AKShare", akshare.get_finance_indicators, symbol="000001.SZ"))
    results.append(test_interface("get_dividend", "AKShare", akshare.get_dividend, symbol="000001.SZ"))
    results.append(test_interface("get_top_shareholders", "EastMoney", eastmoney.get_top_shareholders, symbol="000001.SZ"))
    results.append(test_interface("get_institution_holdings", "EastMoney", eastmoney.get_institution_holdings, symbol="000001.SZ"))
    results.append(test_interface("get_shareholder_changes", "EastMoney", eastmoney.get_shareholder_changes, symbol="000001.SZ"))

    print("Testing Index interfaces...")

    results.append(test_interface("get_index_daily", "AKShare", akshare.get_index_daily, symbol="000300.XSHG", count=1))
    results.append(test_interface("get_index_valuation", "AKShare", akshare.get_index_valuation, index_symbol="000300.XSHG"))
    results.append(test_interface("get_index_components", "AKShare", akshare.get_index_components, index_symbol="000300.XSHG", date="2024-01-02"))

    print("Testing Concept/Industry interfaces...")

    results.append(test_interface("get_industry_daily", "AKShare", akshare.get_industry_daily, industry_name="银行"))
    results.append(test_interface("get_industry_classification", "AKShare", akshare.get_industry_classification, symbols=["000001.SZ"], level="sw_l1"))

    results.append(test_interface("get_concept_constituents", "EastMoney", eastmoney.get_concept_constituents, concept_code="BK0840"))

    return results


def print_results(results):
    print("\n" + "=" * 100)
    print(f"{'Interface':<30} {'Source':<12} {'Status':<8} {'Latency(ms)':<12} {'HasData':<10} {'Error'}")
    print("-" * 100)
    for r in results:
        error = r.error_msg or ""
        print(f"{r.interface_name:<30} {r.source:<12} {r.status:<8} {r.latency_ms:<12.2f} {str(r.has_data):<10} {error[:50]}")
    print("=" * 100)

    passed = sum(1 for r in results if r.status == "OK" and r.has_data)
    failed = sum(1 for r in results if r.status == "Failed" or not r.has_data)
    print(f"\nSummary: {passed} OK, {failed} Failed out of {len(results)} tests")


if __name__ == "__main__":
    results = run_tests()
    print_results(results)
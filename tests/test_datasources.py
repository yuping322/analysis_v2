#!/usr/bin/env python3
"""Test script for AKShare and EastMoney data sources"""

import sys
import time
import json

# 将项目根目录加入 sys.path，使用完整包路径导入
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource


def check_interface(source_name, adapter, method_name, has_data_check, **kwargs):
    """Test a single interface and return result dict"""
    method = getattr(adapter, method_name, None)
    if method is None:
        return {
            "interface_name": method_name,
            "source": source_name,
            "status": "Failed",
            "latency_ms": 0,
            "has_data": "no",
            "error_msg": f"Method {method_name} not found"
        }
    
    start_time = time.time()
    try:
        result = method(**kwargs)
        latency_ms = round((time.time() - start_time) * 1000, 2)
        
        # Check if has data
        has_data = "no"
        if has_data_check == "dict":
            has_data = "yes" if isinstance(result, dict) and len(result) > 0 else "no"
        elif has_data_check == "list":
            has_data = "yes" if isinstance(result, list) and len(result) > 0 else "no"
        elif has_data_check == "df":
            has_data = "yes" if hasattr(result, 'empty') and not result.empty else "no"
        
        return {
            "interface_name": method_name,
            "source": source_name,
            "status": "OK",
            "latency_ms": latency_ms,
            "has_data": has_data,
            "error_msg": ""
        }
    except Exception as e:
        latency_ms = round((time.time() - start_time) * 1000, 2)
        return {
            "interface_name": method_name,
            "source": source_name,
            "status": "Failed",
            "latency_ms": latency_ms,
            "has_data": "no",
            "error_msg": f"{type(e).__name__}: {str(e)[:100]}"
        }


def main():
    results = []
    
    # ====== AKShare Tests ======
    print("Testing AKShare...", flush=True)
    akshare = AKShareDataSource()
    
    # 1. get_stock_daily
    results.append(check_interface("AKShare", akshare, "get_stock_daily", "df", symbol="000001.SZ", count=1))
    
    # 2. get_stock_minute
    results.append(check_interface("AKShare", akshare, "get_stock_minute", "df", symbol="000001.SZ", date="2024-01-02", freq="5min"))
    
    # 3. get_valuation
    results.append(check_interface("AKShare", akshare, "get_valuation", "df", symbol="000001.SZ"))
    
    # 4. get_financial
    results.append(check_interface("AKShare", akshare, "get_financial", "df", symbol="000001.SZ", table="income", period="quarterly"))
    
    # 5. get_money_flow
    results.append(check_interface("AKShare", akshare, "get_money_flow", "df", symbol="000001.SZ"))
    
    # 6. get_north_money
    results.append(check_interface("AKShare", akshare, "get_north_money", "df"))
    
    # 7. get_dragon_tiger_list
    results.append(check_interface("AKShare", akshare, "get_dragon_tiger_list", "df", date="2024-01-02"))
    
    # 8. get_limit_up_pool
    results.append(check_interface("AKShare", akshare, "get_limit_up_pool", "df", date="2024-01-02"))
    
    # 9. get_trading_calendar
    cal_result = check_interface("AKShare", akshare, "get_trading_calendar", "index", end_date="2024-01-10")
    # calendar returns DatetimeIndex, has_data_check doesn't apply well
    cal_result["has_data"] = "yes" if hasattr(cal_result, '__len__') else "no"
    results.append(cal_result)
    
    # 10. get_stock_info
    results.append(check_interface("AKShare", akshare, "get_stock_info", "dict", symbol="000001.SZ"))
    
    # 11. get_industry_list
    results.append(check_interface("AKShare", akshare, "get_industry_list", "list", level="sw_l1"))
    
    # 12. get_macro_indicator
    results.append(check_interface("AKShare", akshare, "get_macro_indicator", "df", indicator_type="shibor"))
    
    # 13. get_bond_yield
    results.append(check_interface("AKShare", akshare, "get_bond_yield", "df"))
    
    # ====== EastMoney Tests ======
    print("Testing EastMoney...", flush=True)
    eastmoney = EastMoneyDataSource()
    
    # 1. get_stock_daily
    results.append(check_interface("EastMoney", eastmoney, "get_stock_daily", "df", symbol="000001.SZ", count=1))
    
    # 2. get_valuation
    results.append(check_interface("EastMoney", eastmoney, "get_valuation", "df", symbol="000001.SZ"))
    
    # 3. get_money_flow
    results.append(check_interface("EastMoney", eastmoney, "get_money_flow", "df", symbol="000001.SZ"))
    
    # 4. get_north_money
    results.append(check_interface("EastMoney", eastmoney, "get_north_money", "df"))
    
    # 5. get_dragon_tiger_list
    results.append(check_interface("EastMoney", eastmoney, "get_dragon_tiger_list", "df", date="2024-01-02"))
    
    # 6. get_limit_up_pool
    results.append(check_interface("EastMoney", eastmoney, "get_limit_up_pool", "df", date="2024-01-02"))
    
    # 7. get_etf_list
    results.append(check_interface("EastMoney", eastmoney, "get_etf_list", "df"))
    
    # 8. get_concept_list
    results.append(check_interface("EastMoney", eastmoney, "get_concept_list", "df"))
    
    # 9. get_margin_trading
    results.append(check_interface("EastMoney", eastmoney, "get_margin_trading", "df", symbol="000001.SZ"))
    
    # 10. get_equity_pledge
    results.append(check_interface("EastMoney", eastmoney, "get_equity_pledge", "df", symbol="000001.SZ"))
    
    # 11. get_repurchase_data
    results.append(check_interface("EastMoney", eastmoney, "get_repurchase_data", "df", symbol="000001.SZ"))
    
    # 12. get_institutional_research
    results.append(check_interface("EastMoney", eastmoney, "get_institutional_research", "df", symbol="000001.SZ"))
    
    # Print results as JSON table
    print("\n" + "="*120)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    
    # Print summary table
    print("\n" + "="*120)
    print(f"{'Interface':<30} {'Source':<10} {'Status':<8} {'Latency':<12} {'HasData':<10} {'Error'}")
    print("-"*120)
    for r in results:
        error_msg = r['error_msg'][:50] if r['error_msg'] else ""
        print(f"{r['interface_name']:<30} {r['source']:<10} {r['status']:<8} {r['latency_ms']:<12} {r['has_data']:<10} {error_msg}")


if __name__ == "__main__":
    main()
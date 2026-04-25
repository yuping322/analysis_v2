import sys
import os
import pandas as pd
from datetime import datetime

# 添加项目路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from analysis_v2.core.interface import DataSourceContext
from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.factors.base import FactorRegistry

def test_new_factors():
    # 1. 初始化数据源
    ds = AKShareDataSource()
    DataSourceContext.set_data_source(ds)
    
    symbol = "600519.XSHG" # 贵州茅台
    target_date = "2024-06-20"
    
    print(f"--- Testing factors for {symbol} on {target_date} ---")
    
    factors_to_test = [
        "analyst_eps_growth",
        "analyst_consensus_strength",
        "shareholder_count_change",
        "dividend_yield_trailing",
        "shibor_beta",
        # "neutralized_factor", # 这个比较重，涉及全市场，先跳过或单独测
        "realized_volatility"
    ]
    
    for f_name in factors_to_test:
        print(f"\nComputing {f_name}...")
        try:
            factor_obj = FactorRegistry.get(f_name)
            if factor_obj:
                # 给 realized_vol 传具体的 end_date
                result = factor_obj.compute(symbol, end_date=target_date)
                print(f"Result:\n{result}")
            else:
                print(f"Factor {f_name} not found in registry!")
        except Exception as e:
            print(f"Error computing {f_name}: {e}")

if __name__ == "__main__":
    test_new_factors()

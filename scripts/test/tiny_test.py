
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys, os
WORKSPACE = "/sessions/amazing-affectionate-bell/mnt/analysis_v2"
sys.path.insert(0, WORKSPACE)

# Set up mock data source
import pandas as pd, numpy as np
from datetime import datetime

class MockDataSource:
    @staticmethod
    def get_stock_daily(*args, **kwargs):
        dates = pd.date_range(end=datetime.now(), periods=250, freq='B')
        np.random.seed(42)
        close = 10*(1+np.random.normal(0,0.02,250)).cumprod()
        return pd.DataFrame({
            'open':close*0.99, 'high':close*1.01,
            'low':close*0.99, 'close':close, 'volume':1000000
        }, index=dates)

# Import abstract data source directly
from importlib.machinery import SourceFileLoader
data_dir = os.path.join(WORKSPACE, "analysis_v2", "data")
abstract_module = SourceFileLoader("abstract_data_source", os.path.join(data_dir, "abstract_data_source.py")).load_module()
DataSourceContext = abstract_module.DataSourceContext
DataSourceContext._data_source = MockDataSource()

# Now import base.py
base_module = SourceFileLoader("base", os.path.join(WORKSPACE, "analysis_v2/factors/base.py")).load_module()
FactorRegistry = base_module.FactorRegistry

print("Before importing technical: FactorRegistry has", len(FactorRegistry.list_factors()), "factors")

# Import technical.py
technical_module = SourceFileLoader("technical", os.path.join(WORKSPACE, "analysis_v2/factors/technical.py")).load_module()

print("After importing technical: FactorRegistry has", len(FactorRegistry.list_factors()), "factors!")
print("Factors:", FactorRegistry.list_factors())

if len(FactorRegistry.list_factors())>0:
    f = FactorRegistry.get(FactorRegistry.list_factors()[0])
    print(f"Testing {f.name}...")
    result = f.compute("000001.XSHE")
    print("Compute success! len(result)", len(result), "result sample:", result.head())

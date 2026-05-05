
#!/usr/bin/env python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys
import os
from unittest.mock import MagicMock

# ── Mock missing modules BEFORE any project imports ──────────────
_missing = ['akshare', 'duckdb', 'talib', 'jk2bt', 'ta', 'openpyxl',
            'sklearn', 'joblib', 'psutil', 'requests',
            'redis', 'pymongo', 'sqlalchemy', 'clickhouse_driver',
            'loguru', 'tqdm']
for m in _missing:
    if m not in sys.modules:
        sys.modules[m] = MagicMock()

# numba
class _NumbaMock:
    @staticmethod
    def njit(*a, **kw):
        def deco(f):
            return f
        return deco
sys.modules['numba'] = _NumbaMock()

# scipy
scipy_mock = MagicMock()
scipy_mock.stats = MagicMock()
scipy_mock.optimize = MagicMock()
scipy_mock.ndimage = MagicMock()
sys.modules['scipy'] = scipy_mock
sys.modules['scipy.stats'] = scipy_mock.stats
sys.modules['scipy.optimize'] = scipy_mock.optimize
sys.modules['scipy.ndimage'] = scipy_mock.ndimage

# Now import and run the validation
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_v2.factors.run_validation import run_validation

if __name__ == "__main__":
    report_path, results = run_validation()

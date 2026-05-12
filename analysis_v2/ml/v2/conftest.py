"""conftest: fix v2 import path for test suite."""
import sys as _sys

# Make "from v2.X import Y" resolve to analysis_v2.ml.v2.X
_v2_root = __file__.rsplit("/ml/v2", 1)[0] + "/analysis_v2"
if _v2_root not in _sys.path:
    _sys.path.insert(0, _v2_root)

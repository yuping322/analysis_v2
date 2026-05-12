"""Pytest configuration for ml/v2 tests."""

import sys
from pathlib import Path

import types

# Fix v2 path alias for tests in analysis_v2/ml/v2/ that use "from v2.xxx import ..."
# Create a proxy module that redirects v2 imports to analysis_v2.ml.v2
_v2_proxy = types.ModuleType("v2")
_v2_proxy.__name__ = "v2"
_v2_proxy.__file__ = __file__
_v2_proxy.__path__ = [str(Path(__file__).parent)]  # 关键：支持子模块导入

# Import the actual module and copy its contents
import analysis_v2.ml.v2 as _v2_real

# Copy all attributes from the real module
for _name in dir(_v2_real):
    if not _name.startswith("_"):
        setattr(_v2_proxy, _name, getattr(_v2_real, _name))

# Add sub-packages
for _sub in ["data", "data_download", "portfolio", "research"]:
    try:
        _submod = getattr(_v2_real, _sub)
        setattr(_v2_proxy, _sub, _submod)
        sys.modules[f"v2.{_sub}"] = _submod
    except AttributeError:
        pass

sys.modules["v2"] = _v2_proxy

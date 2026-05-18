"""evaluation.data — temporal alignment, PIT handling, and neutralization utilities.

NOTE: data/__init__.py re-exports from the original data.py module
to resolve the module/package shadow conflict.
"""
import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "analysis_v2.evaluation._data_functions",
    Path(__file__).resolve().parent.parent / "data.py",
)
_mod = importlib.util.module_from_spec(_spec)
sys.modules["analysis_v2.evaluation._data_functions"] = _mod
_spec.loader.exec_module(_mod)

build_factor_panel = _mod.build_factor_panel
build_returns_panel = _mod.build_returns_panel
align_panels = _mod.align_panels
panel_to_multiindex = _mod.panel_to_multiindex
multiindex_to_panel = _mod.multiindex_to_panel

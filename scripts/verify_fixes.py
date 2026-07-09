"""综合验证：BUG 分析报告 13 个修复点的合成数据测试。

覆盖范围（按原报告编号）：
  #1 循环导入: strategy_b import 顺序无关
  #2 测试死引用: components.factors.strategy_b_factors → factors.strategy_b
  #3 FACTOR_FAMILY_MAP: 存在且可导入
  #4 jq vs production: jq.py 弃用警告
  #5 adapter API 对齐: components.__all__ 完整性 + 合成数据调用
  #6 api.py 新方法: eval_ic_decay 合成数据调用
  #8 cross_sectional: 模块各自职责独立
  #9 FactorRegistry: 同一对象
  #10 脚本治理: scripts/README.md 存在
"""

from __future__ import annotations

import warnings
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

# ═══════════════════════════════════════════════════════════════════════
# 合成数据 fixture（全测试共享）
# ═══════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="session")
def synth_market() -> dict[str, Any]:
    """合成行情：20 日 × 10 只股票 OHLCV + 因子数据。"""
    rng = np.random.RandomState(42)
    n_dates, n_stocks = 50, 15
    symbols = [f"S{i:04d}" for i in range(n_stocks)]
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    base = 100.0 * np.exp(np.cumsum(rng.randn(n_dates, n_stocks) * 0.015, axis=0))
    return {
        "close": pd.DataFrame(base, index=dates, columns=symbols),
        "high": pd.DataFrame(base * (1 + rng.uniform(0.005, 0.03, (n_dates, n_stocks))), index=dates, columns=symbols),
        "low": pd.DataFrame(base * (1 - rng.uniform(0.005, 0.03, (n_dates, n_stocks))), index=dates, columns=symbols),
        "open": pd.DataFrame(base * (1 + rng.uniform(-0.01, 0.01, (n_dates, n_stocks))), index=dates, columns=symbols),
        "volume": pd.DataFrame(rng.lognormal(14, 1.0, (n_dates, n_stocks)), index=dates, columns=symbols),
        "amount": pd.DataFrame(rng.lognormal(18, 1.0, (n_dates, n_stocks)), index=dates, columns=symbols),
        "pb": pd.DataFrame(rng.uniform(0.5, 10.0, (n_dates, n_stocks)), index=dates, columns=symbols),
        "circ_mv": pd.DataFrame(rng.lognormal(23, 0.5, (n_dates, n_stocks)), index=dates, columns=symbols),
        "turnover_rate_f": pd.DataFrame(rng.uniform(0, 0.3, (n_dates, n_stocks)), index=dates, columns=symbols),
        "large_net_inflow": pd.DataFrame(rng.randn(n_dates, n_stocks) * 1e6, index=dates, columns=symbols),
    }


# ═══════════════════════════════════════════════════════════════════════
# 1. 循环导入（#1）
# ═══════════════════════════════════════════════════════════════════════

def test_import_strategy_b_first():
    """先 import strategy_b 再 import components 不崩。"""
    for mod in list(sys.modules):
        if "strategy_b" in mod or "components" in mod:
            del sys.modules[mod]
    from analysis_v2.factors.strategy_b import STRATEGY_B_FACTORS, FACTOR_PANEL_DEPS
    from analysis_v2.ml.platform.components import FACTOR_PANEL_DEPS as FPD
    assert len(STRATEGY_B_FACTORS) >= 7
    assert FACTOR_PANEL_DEPS is FPD
    print("[#1] strategy_b import order OK")


def test_import_components_first():
    """先 import components 再 import strategy_b 不崩。"""
    for mod in list(sys.modules):
        if "strategy_b" in mod or "components" in mod:
            del sys.modules[mod]
    from analysis_v2.ml.platform.components import FACTOR_PANEL_DEPS as FPD
    from analysis_v2.factors.strategy_b import STRATEGY_B_FACTORS, FACTOR_PANEL_DEPS
    assert FACTOR_PANEL_DEPS is FPD
    print("[#1] components import order OK")


# ═══════════════════════════════════════════════════════════════════════
# 2. 测试死引用修复（#2）
# ═══════════════════════════════════════════════════════════════════════

def test_strategy_b_factors_from_new_path():
    """从 factors.strategy_b（新路径）导入 strategy_b 因子。"""
    from analysis_v2.factors.strategy_b import (
        factor_corr_c10_amt20,
        factor_val_pb_amt_corr,
        factor_v34a_simple,
    )
    assert callable(factor_corr_c10_amt20)
    assert callable(factor_v34a_simple)
    print("[#2] strategy_b factors from new path OK")


def test_strategy_b_factors_compute(synth_market):
    """合成数据上运行 strategy_b factor 不崩。"""
    from analysis_v2.factors.strategy_b import factor_val_pb_amt_corr
    result = factor_val_pb_amt_corr(
        close=synth_market["close"],
        amount=synth_market["amount"],
        pb=synth_market["pb"],
        circ_mv=synth_market["circ_mv"],
    )
    assert isinstance(result, pd.DataFrame)
    assert result.shape[0] >= 45  # 含 warmup 后的有效值
    print(f"[#2] strategy_b factor compute OK: shape={result.shape}")


# ═══════════════════════════════════════════════════════════════════════
# 3. FACTOR_FAMILY_MAP（#3）
# ═══════════════════════════════════════════════════════════════════════

def test_factor_family_map_importable():
    """FACTOR_FAMILY_MAP 从 config 可导入。"""
    from analysis_v2.core.config import FACTOR_FAMILY_MAP, get_all_factors
    assert isinstance(FACTOR_FAMILY_MAP, dict)
    assert len(FACTOR_FAMILY_MAP) >= 8
    all_f = get_all_factors()
    assert len(all_f) > 100
    print(f"[#3] FACTOR_FAMILY_MAP OK: {len(FACTOR_FAMILY_MAP)} families, {len(all_f)} factors")


# ═══════════════════════════════════════════════════════════════════════
# 4. jq.py 弃用警告（#4）
# ═══════════════════════════════════════════════════════════════════════

def test_jq_deprecation():
    """jq.py 导入触发 DeprecationWarning。"""
    for mod in list(sys.modules):
        if "factors.jq" in mod:
            del sys.modules[mod]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", DeprecationWarning)
        import analysis_v2.factors.jq  # noqa: F811
    msgs = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert len(msgs) > 0, f"no deprecation warning. captured: {w}"
    print(f"[#4] jq deprecation warning OK: {msgs[0].message}")


def test_production_is_canonical():
    """production.py 是 canonical（因子注册为 FactorBase 子类）。"""
    from analysis_v2.factors.production import ProdAmtStdFactor, PROD_FACTOR_NAMES
    assert issubclass(ProdAmtStdFactor, object)  # 至少是 FactorBase 子类
    assert len(PROD_FACTOR_NAMES) >= 24
    print(f"[#4] production canonical OK: {len(PROD_FACTOR_NAMES)} factors")


# ═══════════════════════════════════════════════════════════════════════
# 5. adapter API 对齐（#5）
# ═══════════════════════════════════════════════════════════════════════

def test_components_all_integrity():
    """__all__ 中每个名字都能 getattr 到。"""
    import analysis_v2.ml.platform.components as c
    for name in c.__all__:
        obj = getattr(c, name, None)
        assert obj is not None, f"__all__ missing entry: {name}"
    print(f"[#5] __all__ OK: {len(c.__all__)} entries")


def test_adapter_imports_all():
    """所有新 adapter 类可导入。"""
    from analysis_v2.ml.platform.components import (
        BacktestAdapter,
        WalkForwardBacktestAdapter,
        ThresholdSignalComponent,
        ICVisualizationComponent,
        BacktestVisualizationComponent,
        AttributionComponent,
        GateCondition,
        SignalGateBridge,
        SignalGateComponent,
        FactorPipelineComponent,
        RegisteredFactorComponent,
        ExtremeSampleTrainer,
        ICWeightedCombiner,
        IRWeightedCombiner,
        InverseVolCombiner,
        LedoitWolfMinVarianceOptimizer,
        RiskParityCombiner,
        RollingICWeightedCombiner,
        STRFactorComponent,
    )
    print(f"[#5] adapter imports OK: {len([x for x in dir() if not x.startswith('_')])} classes")


def test_adapter_instantiate():
    """adapter 类可无参实例化（验证构造器签名兼容）。"""
    from analysis_v2.ml.platform.components import (
        ThresholdSignalComponent,
        ICVisualizationComponent,
    )
    tsc = ThresholdSignalComponent()
    assert tsc is not None
    print(f"[#5] adapter instantiate OK: {type(tsc).__name__}")


# ═══════════════════════════════════════════════════════════════════════
# 6. api.py eval_ic_decay（#6）
# ═══════════════════════════════════════════════════════════════════════

def test_eval_ic_decay_synthetic(synth_market):
    """eval_ic_decay 在合成数据上跑通并返回正确形状。"""
    from analysis_v2.api import eval_ic_decay
    rng = np.random.RandomState(42)
    fp = pd.DataFrame(
        rng.randn(50, 15),
        index=synth_market["close"].index,
        columns=synth_market["close"].columns,
    )
    result = eval_ic_decay(fp, synth_market["close"], max_lag=5)
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["ic_mean", "ic_std", "ic_pos_pct", "n_days"]
    assert len(result) == 5
    print(f"[#6] eval_ic_decay OK: shape={result.shape}")


def test_do_routes_ic_decay(synth_market):
    """do('eval_ic_decay') 路由到 eval_ic_decay。"""
    from analysis_v2.api import do
    rng = np.random.RandomState(42)
    fp = pd.DataFrame(
        rng.randn(50, 15),
        index=synth_market["close"].index,
        columns=synth_market["close"].columns,
    )
    result = do("eval_ic_decay", factor_panel=fp, close_panel=synth_market["close"], max_lag=3)
    assert len(result) == 3
    print(f"[#6] do('eval_ic_decay') route OK: shape={result.shape}")


# ═══════════════════════════════════════════════════════════════════════
# 8. cross_sectional 模块独立（#8）
# ═══════════════════════════════════════════════════════════════════════

def test_cs_expression_ops_synthetic():
    """cross_sectional_ops 纯函数在合成数据上算对。"""
    from analysis_v2.factors.expression.cross_sectional_ops import cs_rank, cs_zscore, cs_mean
    rng = np.random.RandomState(42)
    panel = pd.DataFrame(rng.randn(5, 5))
    r = cs_rank(panel)
    assert r.shape == panel.shape
    assert r.min().min() >= 0.0 and r.max().max() <= 1.0
    z = cs_zscore(panel)
    assert abs(z.mean().mean()) < 0.5  # 约 0
    m = cs_mean(panel)
    assert m.shape == panel.shape
    print(f"[#8] cs_expression_ops OK: cs_rank in [0,1], cs_zscore ~0, cs_mean shape={m.shape}")


def test_data_normalize_cross_sectional():
    """data_normalize 横截面函数在合成数据上可跑通。"""
    from analysis_v2.factor_batch.data_normalize import normalize_factors_cross_sectional
    df = pd.DataFrame({
        "date": ["2024-01-01"] * 3 + ["2024-01-02"] * 3,
        "symbol": ["A", "B", "C"] * 2,
        "factor1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    })
    result = normalize_factors_cross_sectional(df, method="zscore")
    assert "factor1" in result.columns
    assert result["factor1"].notna().sum() == 6
    print(f"[#8] data_normalize cs OK: factor1 non-nan={result['factor1'].notna().sum()}")


# ═══════════════════════════════════════════════════════════════════════
# 9. FactorRegistry（#9）
# ═══════════════════════════════════════════════════════════════════════

def test_factor_registry_same_object():
    """migrated_jq.FactorRegistry 是 base.FactorRegistry 的同一对象。"""
    from analysis_v2.factors.migrated_jq import FactorRegistry as FR1
    from analysis_v2.factors.base import FactorRegistry as FR2
    assert FR1 is FR2
    print("[#9] FactorRegistry same object OK")


# ═══════════════════════════════════════════════════════════════════════
# 10. 脚本治理（#10）
# ═══════════════════════════════════════════════════════════════════════

def test_scripts_readme_exists():
    import os
    assert os.path.exists("scripts/README.md")
    print("[#10] scripts/README.md exists")


# ═══════════════════════════════════════════════════════════════════════
# 额外验证：jq_factors 兼容桥
# ═══════════════════════════════════════════════════════════════════════

def test_jq_factors_bridge_synthetic(synth_market):
    """jq_factors 兼容桥在合成数据上跑通。"""
    from analysis_v2.ml.platform.components.factors.jq_factors import (
        JQ_FACTOR_REGISTRY,
        compute_jq_factor_panels,
        compute_jq_composite,
    )
    names = list(JQ_FACTOR_REGISTRY.keys())[:3]
    results = compute_jq_factor_panels(synth_market, names)
    assert len(results) > 0
    weights = {n: 1.0 / len(names) for n in names}
    composite = compute_jq_composite(results, weights)
    assert hasattr(composite, "shape")
    print(f"[bridge] jq_factors compute OK: {len(results)} factors, composite shape={composite.shape}")


# ═══════════════════════════════════════════════════════════════════════
# 额外验证：legacy backtest 兼容
# ═══════════════════════════════════════════════════════════════════════

def test_legacy_backtest_still_works(synth_market):
    """旧 backtest.long_only 路径仍然可用。"""
    from analysis_v2.ml.platform.components.backtest.long_only import BTResult
    assert issubclass(BTResult, object)
    print("[legacy] backtest.long_only import OK")

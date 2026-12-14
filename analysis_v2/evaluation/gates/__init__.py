"""
可插拔 Gate 集合。

每个 Gate 继承自 Gate ABC, 在模块加载时自动注册。

内置 Gate:
  - quality_gate    ← 已有 QualityGate 封装（scope=factor, blocking）
  - oos             ← 已有 OOS certificate 封装（scope=factor, blocking）
  - dsr             ← Deflated Sharpe Ratio 过拟合检验（scope=factor, blocking）
  - pbo             ← Probability of Backtest Overfitting（scope=factor, blocking）
  - neutralized_ic  ← 市值/行业中性化 IC 门控（scope=factor, blocking）
  - fdr             ← FDR 多重比较校正（scope=batch —— 不在单因子管道里运行，
                       由 UnifiedEvaluator.evaluate_batch() 调用其 evaluate_batch()）
  - regime          ← 市场体制分段评估（scope=factor, advisory）
  - calendar        ← 日历效应评估（scope=factor, advisory）
  - cross_pool      ← 跨股票池验证（scope=factor, advisory）
  - cross_asset     ← 跨资产验证（scope=factor, advisory）
  - wq              ← WQ Brain 桥接（scope=factor, advisory）
  - calibration     ← Local→Cloud 校准（scope=factor, advisory）
  - cost            ← 费后信号存活检验（scope=factor, advisory）
  - adversarial     ← 对抗验证（scope=factor, advisory）
  - anti_overfit    ← 多维度过拟合统计电池（scope=factor, advisory）
"""

from __future__ import annotations

from .adversarial_gate import AdversarialGate as _ADV
from .anti_overfit_gate import AntiOverfitGate as _ANTIOF
from .base import Gate, GateRegistry, register_gate
from .calendar_gate import CalendarGate as _CAL
from .calibration_gate import CalibrationGate as _CALIB
from .cost_gate import CostGate as _COST
from .cross_asset_gate import CrossAssetGate as _CASSET
from .cross_pool_gate import CrossPoolGate as _CPOOL
from .dsr_gate import DSRGate as _DSR
from .fdr_gate import FDRGate as _FDR
from .neutralized_ic_gate import NeutralizedICGate as _NEUTIC
from .oos_gate import OOSGateWrapper as _OOSW
from .execution_lag_gate import ExecutionLagGate as _EXECLAG
from .pbo_gate import PBOGate as _PBO
from .pit_truncation_gate import PITTruncationGate as _PIT
from .redundancy_gate import RedundancyGate as _REDUND

# ── 内置 wrapper ──
from .quality_gate import QualityGateWrapper as _QGW
from .regime_gate import RegimeGate as _REGIME
from .wq_gate import WQGate as _WQ

# 全部注册
register_gate(_QGW)
register_gate(_OOSW)
register_gate(_FDR)
register_gate(_ADV)
register_gate(_ANTIOF)
register_gate(_REGIME)
register_gate(_CAL)
register_gate(_CPOOL)
register_gate(_CASSET)
register_gate(_WQ)
register_gate(_CALIB)
register_gate(_DSR)
register_gate(_PBO)
register_gate(_NEUTIC)
register_gate(_COST)
register_gate(_PIT)
register_gate(_EXECLAG)
register_gate(_REDUND)

__all__ = [
    "AdversarialGate",
    "AntiOverfitGate",
    "CalendarGate",
    "CalibrationGate",
    "CostGate",
    "ExecutionLagGate",
    "PITTruncationGate",
    "RedundancyGate",
    "CrossAssetGate",
    "CrossPoolGate",
    "DSRGate",
    "FDRGate",
    "Gate",
    "GateRegistry",
    "NeutralizedICGate",
    "OOSGateWrapper",
    "PBOGate",
    "QualityGateWrapper",
    "RegimeGate",
    "WQGate",
    "register_gate",
]

# ── 公开别名（可通过 gates 子包直接导入） ──
OOSGateWrapper = _OOSW
QualityGateWrapper = _QGW
FDRGate = _FDR
AdversarialGate = _ADV
AntiOverfitGate = _ANTIOF
RegimeGate = _REGIME
CalendarGate = _CAL
CrossPoolGate = _CPOOL
CrossAssetGate = _CASSET
WQGate = _WQ
CalibrationGate = _CALIB
DSRGate = _DSR
PBOGate = _PBO
NeutralizedICGate = _NEUTIC
CostGate = _COST
PITTruncationGate = _PIT
ExecutionLagGate = _EXECLAG
RedundancyGate = _REDUND

"""
_presets.py — 预设维度集定义

定义从 4D 到 18D 的多级预设，满足不同粒度的市场分析需求。

层级关系：
  4D  ── 顶层分类（四大板块）
  8D  ── 中粒度（扩展财务面）
  15D ── 细粒度（因子可用的完整维度）
  18D ── 全量（含空因子维度/预留维度 + 25-champions 新增 3 维度 MacroLink/ReversalShort/BetaRisk）

25-champions 增强 (2026-07-22):
  - 4D/8D/15D 维度集合保持不变 (业务语义稳定)
  - 18D/all/active 新增 3 维度 (决策 I: 直接扩 18D):
      MacroLink      ← gold_ts_momentum + shibor_ts_momentum  (利率/避险传导)
      ReversalShort  ← reverse_1m + return_max_1m + clo_5d_60d + distance_to_low_20  (短期反转)
      BetaRisk       ← beta_raw_extra  (BAB 低 beta 异常)
  - 三新维度所有因子统一进 invert (高值→跑输, 让"高值=好"语义在所有 dim 上一致)
  - 现有维度就地补强 (Defense +atr_6, Theme +corr_close_turnover,
                       VolatilityRisk +atr_6/vol_10/gs_average_drawdown,
                       Trend +talib_adx_14/talib_dx_21, Flow +6 个成交量族代表)

根据 DIMENSION_FACTOR_MAP 自动构建 PRESET_18D / PRESET_ACTIVE。
"""

from __future__ import annotations

from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
    DIMENSION_FACTOR_MAP,
)

# ── 基础预设 ──
# 4D：顶层四大板块
PRESET_4D: list[str] = ["Defense", "Alpha", "SMB", "Theme"]

# 8D：中粒度精简
PRESET_8D: list[str] = [
    "Defense",
    "Alpha",
    "SMB",
    "Theme",
    "VolumePrice",
    "VolatilityRisk",
    "Pattern",
    "Flow",
]

# 15D：细粒度（目前14个，保留拓展空间到15）
PRESET_15D: list[str] = [
    "Defense",
    "Alpha",
    "SMB",
    "Theme",
    "VolumePrice",
    "VolatilityRisk",
    "Pattern",
    "Flow",
    "Dividend",
    "Sector",
    "CashFlow",
    "Leverage",
    "Efficiency",
    "Trend",
    "Growth",
]

# 18D：全量注册维度 (17 原 dim + Analyst + 25-champions 新增 3 dim = 21)
# 25-champions 后, "18d" preset 实际含 21 维度, 旧名保留以保持命令行兼容
_PRESET_18D_BASE: list[str] = list(DIMENSION_FACTOR_MAP.keys())
if "Analyst" not in _PRESET_18D_BASE:
    _PRESET_18D_BASE = [*_PRESET_18D_BASE, "Analyst"]
PRESET_18D: list[str] = list(_PRESET_18D_BASE)

# ALL = 同 18D
PRESET_ALL: list[str] = list(PRESET_18D)


def build_active_preset() -> list[str]:
    """返回当前数据中有实际可用因子的维度列表。

    扫描 DIMENSION_FACTOR_MAP，仅保留 factor 列表非空的维度。
    """
    active = []
    for dim, cfg in DIMENSION_FACTOR_MAP.items():
        if len(cfg.get("factors", [])) > 0:
            active.append(dim)
    return active


# ── 合并映射 ──
PRESETS: dict[str, list[str]] = {
    "4d": PRESET_4D,
    "8d": PRESET_8D,
    "15d": PRESET_15D,
    "18d": PRESET_18D,
    "all": PRESET_ALL,
    "active": build_active_preset(),
}

# ── 预设说明 ──
PRESET_DESCRIPTIONS: dict[str, str] = {
    "4d": "四维度核心（Defense/Alpha/SMB/Theme）",
    "8d": "八维度精简（4D + 量价/风险/形态/资金流）",
    "15d": "十五维度全量（含财务面占位维度，部分因子数据为空）",
    "18d": "全量维度（18 原维度 + 25-champions 新增 MacroLink/ReversalShort/BetaRisk，共 21 维度）",
    "all": "同 18d（全量 21 维度）",
    "active": f"自动检测（{len(PRESETS['active'])}个维度有因子）",
}

# 导出预设名列表
PRESET_NAMES: list[str] = list(PRESETS.keys())


def get_preset(name: str) -> list[str]:
    """按名称获取预设维度列表。"""
    name = name.lower().strip()
    if name in PRESETS:
        return list(PRESETS[name])
    raise ValueError(f"Unknown preset '{name}'. Available: {', '.join(PRESETS.keys())}")


def get_active_dims() -> list[str]:
    """动态重新检测当前可用维度。"""
    return build_active_preset()


__all__ = [
    "PRESETS",
    "PRESET_4D",
    "PRESET_8D",
    "PRESET_15D",
    "PRESET_18D",
    "PRESET_ALL",
    "PRESET_DESCRIPTIONS",
    "PRESET_NAMES",
    "get_active_dims",
    "get_preset",
]

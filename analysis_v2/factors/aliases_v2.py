"""常用因子名别名字典 — 仅文档/参考用途，不再注册到 FactorRegistry

这些别名由 FactorCache._FACTOR_ALIASES 处理（在 factor_cache.py 中），
不污染 FactorRegistry 的因子注册表。FactorRegistry 级别的别名会遮蔽
同名已注册因子（如 boll_width → boll_boll_width 覆盖原始 boll_width）。
"""

# 别名映射：{用户常用名: 规范因子名}
# 这些别名由 FactorCache._FACTOR_ALIASES 接管，此处仅作记录参考
ALIASES: dict[str, str] = {
    # ── 波动率别名 ──
    "vol_60d": "volatility_60",
    "vol_20d": "volatility_20",
    # ── 换手率别名 ──
    "turn_30d": "turnover_20",
    # ── GS 风险指标别名 ──
    "gs_sterling_ratio": "gs_calmar_ratio",
    # ── 价格带切片别名（不注册到 FactorRegistry，仅 FactorCache 加载用）
    "boll_upper": "boll_boll_upper",
    "boll_width": "boll_boll_width",
}

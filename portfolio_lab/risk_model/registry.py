"""RiskModelRegistry —— 多风险模型注册（T6 §3.6）。

仿照 `core/registry.py::Registry` 的元类注册模式（`FactorRegistry` /
`SignalDetectorRegistry` 同款先例）：存的是配置规格（``RiskModelSpec``），
不是估计好的 `RiskModel` 实例——同一规格在不同日期反复用来估计新的
`RiskModel`。

口径折算（衍复做法：自研模型控制，Barra 口径对外报告）不是新机制：对同一
组合用两个 spec 各跑一遍 `pipeline.run_risk_model_pipeline`，输出两张
`RiskModel` 做对照即可，不需要额外代码路径。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from analysis_v2.core.registry import Registry

# Barra 十风格因子（factors/barra.py 已注册的十个 FactorRegistry 名字，
# T6 §3.2 / design doc §3.2 明确列出）。
BARRA_TEN_STYLE_FACTORS: tuple[str, ...] = (
    "beta",
    "momentum",
    "size",
    "non_linear_size",
    "book_to_price",
    "earnings_yield",
    "growth",
    "profitability",
    "residual_volatility",
    "liquidity_barra",
)


@dataclass(frozen=True)
class RiskModelSpec:
    """一个风险模型的完整超参数规格。"""

    name: str
    style_factor_names: tuple[str, ...]
    industry_scheme: str = "sw"
    industry_level: int = 1
    winsor_k: float = 3.0
    min_obs: int = 30
    halflife_vol: float = 42.0
    halflife_corr: float = 200.0
    newey_west_lags: int = 5
    apply_eigenfactor_adjustment: bool = True
    eigenfactor_simulations: int = 1000
    eigenfactor_scale: float = 1.4
    specific_risk_halflife: float = 90.0
    specific_risk_min_obs: int = 10
    shrinkage_n0: float = 60.0
    description: str = ""
    meta: dict = field(default_factory=dict)


class RiskModelRegistry(Registry):
    """风险模型规格注册表：名字 → RiskModelSpec。"""

    _items: dict[str, RiskModelSpec] = {}  # noqa: RUF012 — 见 Registry 基类说明


RiskModelRegistry.register(
    "barra_cn",
    RiskModelSpec(
        name="barra_cn",
        style_factor_names=BARRA_TEN_STYLE_FACTORS,
        # 设计文档 §3.2 原定"中信一级"，但仓库目前只有申万(sw)行业分类数据源
        # （见 data/providers/industry.py 顶部说明），"citic" scheme 调用会
        # 直接抛 ProviderDataMissing，不伪造数据；等中信分类接入后把这里的
        # industry_scheme 切到 "citic" 即可，不需要改估计逻辑。
        industry_scheme="sw",
        industry_level=1,
        description="标准 Barra 风格因子（十因子）+ 申万一级行业哑变量 + 国家因子",
    ),
)

RiskModelRegistry.register(
    "inhouse_v1",
    RiskModelSpec(
        name="inhouse_v1",
        style_factor_names=BARRA_TEN_STYLE_FACTORS,
        industry_scheme="sw",
        industry_level=1,
        halflife_vol=63.0,
        halflife_corr=252.0,
        description=(
            "自研模型占位规格：结构与 barra_cn 相同，仅半衰期更长（更平滑，"
            "适合自研信号跟踪误差控制）。真正的自研风险因子集由后续研究任务"
            "接入，走同一个 FactorRegistry（打 risk_factor 标签），不新起体系。"
        ),
    ),
)


__all__ = ["BARRA_TEN_STYLE_FACTORS", "RiskModelRegistry", "RiskModelSpec"]

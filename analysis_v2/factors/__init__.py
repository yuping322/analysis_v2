"""
Factors 模块 - 因子计算

因子是选股用的连续值指标，如 PE、PB、动量、波动率等。

统一对外 API:
    from analysis_v2.factors import FactorAPI, FactorResult

    api = FactorAPI()

    # 链式查询
    result = (
        api.query()
        .securities("000001.XSHE", "000002.XSHE")
        .factors("pe_ratio", "rsi_14")
        .date_range("2024-01-01", "2024-02-28")
        .winsorize()
        .standardize()
        .run()
    )

    # 多种输出格式
    df_wide = result.to_wide()
    df_long = result.to_long()
    df_panel = result.to_panel()

    # 直接查询
    result = api.get_factors(
        securities=["000001.XSHE"],
        factors=["pe_ratio", "rsi_14"],
        start_date="2024-01-01",
        end_date="2024-02-28",
        winsorize=True,
        standardize=True,
    )
"""

from __future__ import annotations

import importlib
import logging
import os

# ── 日内因子跳过 ────────────────────────────────────────────────
# 环境变量 ANALYSIS_SKIP_INTRADAY=0 可恢复日内因子加载
SKIP_INTRADAY_FACTORS = os.environ.get("ANALYSIS_SKIP_INTRADAY", "1") != "0"

_INTRADAY_MODULE_NAMES = frozenset(
    {
        "intraday",
        "intraday_autocorr",
        "intraday_distribution",
        "intraday_pattern",
        "intraday_price_volume",
        "intraday_volatility",
    }
)

# ── 惰性因子模块加载 ─────────────────────────────────────────────
# 因子子模块（import 时触发 @FactorRegistry.register 装饰器）
# 不在 import 时加载，而是在首次 FactorRegistry.get() 查找因子时按需导入

_LAZY_FACTOR_MODULES: dict[str, str] = {
    # Block 1 - 基础因子
    "barra": ".barra",
    "candlestick": ".candlestick",
    "custom": ".custom",
    "financials": ".financials",
    "momentum": ".momentum",
    "money_flow": ".money_flow",
    # 市场广度因子（涨停计数 / ADR / TRIN / McClellan，此前未挂载到 Registry）
    "market_breadth": ".market_breadth",
    "northbound": ".northbound",
    "price_position": ".price_position",
    "qlib_alpha": ".qlib_alpha",
    "risk": ".risk",
    "sentiment": ".sentiment",
    "style_growth": ".style_growth",
    "style_quality": ".style_quality",
    "style_value": ".style_value",
    "technical": ".technical",
    "technical_talib": ".technical_talib",
    "volatility_extended": ".volatility_extended",
    "consolidation": ".consolidation",
    "volume": ".volume",
    "volume_extended": ".volume_extended",
    # Block 2 - 扩展因子
    "ai_gen_factors": ".ai_gen_factors",
    "analyst": ".analyst",
    "consensus_revision": ".consensus_revision",
    "synergy_factor": ".synergy_factor",

    "champion_factors": ".champion_factors",
    "commercial": ".commercial",
    "commercial_bridge": ".commercial_bridge",
    # Convertible Bond factors (8 alpha factors)
    "cb_factors": ".cb_factors",
    # CTA futures factors (roll proxy, OI signal, basis z-score)
    "cta_factors": ".cta_factors",
    "compound": ".compound",
    "events": ".events",
    "gs_quant_factors": ".gs_quant_factors",
    "industry": ".industry",
    "intraday": ".intraday",
    "intraday_autocorr": ".intraday_autocorr",
    "intraday_distribution": ".intraday_distribution",
    "intraday_pattern": ".intraday_pattern",
    "intraday_price_volume": ".intraday_price_volume",
    "intraday_volatility": ".intraday_volatility",
    "macro": ".macro",
    "macro_beta": ".macro_beta",
    "news_factors": ".news_factors",
    "news_sentiment_factor": ".news_sentiment_factor",
    "news_alpha_factors": ".news_alpha_factors",
    "news_event_factors": ".news_event_factors",
    "news_structure_factors": ".news_structure_factors",
    "sector_news_factors": ".sector_news_factors",
    "qlib_factors": ".qlib_factors",
    "return_derived": ".return_derived",
    "signal_factors": ".signal_factors",  # 向后兼容存根，实际实现在 signals/signal_factors.py
    # Block 3 - 有顺序依赖的因子（guosheng 必须在 commercial.register_all() 之后）
    "guosheng": ".guosheng",
    "size_derived": ".size_derived",
    "cross_sectional": ".cross_sectional",
    "pca_factors": ".pca_factors",
    # Block 4 - 外部因子导入（三种类型：expression/panel/stored）
    "external": ".external",
    # Block 5 - 组合因子（防御底仓/进攻alpha/短线题材）
    "portfolio_dividend": ".portfolio_dividend",
    "portfolio_industry_momentum": ".portfolio_industry_momentum",
    "portfolio_info_asymmetry": ".portfolio_info_asymmetry",
    "portfolio_theme": ".portfolio_theme",
    # Block 6 - 复合因子
    "portfolio_composite": ".portfolio_composite",
    # Block 7 - 独立 alpha 因子（跨资产动量/波动率/统计套利）
    "cross_asset_momentum": ".cross_asset_momentum",
    "cross_asset_volatility": ".cross_asset_volatility",
    "statistical_arbitrage": ".statistical_arbitrage",
    "independent_alpha_eval": ".independent_alpha_eval",
    # Block 8b - New defense factors (from evaluate_defense_alpha_theme.py)
    # value factors — 估值因子 (EP, BP, SP, CFP 等)
    "defense_value": ".defense_value",
    # dividend factors — 分红因子 (股息率、稳定性、增长)
    "defense_dividend": ".defense_dividend",
    # sentiment extension — sent_* 前缀桥接
    "defense_sentiment_ext": ".defense_sentiment_ext",
    # composite scores — defense/growth/macro 复合
    "defense_composite": ".defense_composite",
    # liquidity extension — 流动性扩展因子
    "defense_liquidity_ext": ".defense_liquidity_ext",
    # event factors — 大宗交易/龙虎榜/涨跌停
    "defense_event": ".defense_event",
    # macro factors — 利率敏感 β / Shibor 敏感 β / 利差敏感 β
    "defense_macro": ".defense_macro",
    # sector rotation + industry factors
    "defense_sector": ".defense_sector",
   # strategy_a — 防御底仓因子（含 defense_profitability, dim_quality, 等）
    "strategy_a": ".strategy_a",
    # strategy_a_novel — 新型因子（corr, val, v34a 等）
    "strategy_a_novel": ".strategy_a_novel",
    # VPIN 因子（按日频面板计算）
   "defense_vpin": ".defense_vpin",
    # Sentiment 因子（量价情绪、连板、Amihud 等）
   "defense_sentiment": ".defense_sentiment",
    # Fund Flow 因子（资金流净流入/大小单动量）
    "defense_fund_flow": ".defense_fund_flow",
     # Capital Gain Overhang（处置效应 / 行为金融学）
     "capital_gain_overhang": ".capital_gain_overhang",
     # CGO 批量面板版（含 cgo_capital_gain_overhang 注册）
     "cgo_capital_gain_overhang": ".capital_gain_overhang",
    # Buy/Sell Pressure（量价买卖压力因子）
    "buy_pressure": ".buy_sell_pressure",
    # Momentum Decomposition（动量分解 / 球队硬币）
    "momentum_decomposition": ".momentum_decomposition",
    # CPV 高频价量相关性因子（华泰证券复现）
    "cpv": ".cpv",
    # Industry Reversal 行业反转效应
    "industry_reversal": ".industry_reversal",
    "top5_composite": ".top5_composite",
    # jk2bt — JK2BT 研报复现因子集（Tier S 微观结构价量）
    "jk2bt": ".jk2bt",
    # Block 9 - 筹码分布因子 (ASR / CYQK_C / CKDW / PRP)
    "chip": ".chip_distribution",
    # Smart Money 聪明钱因子 (机构订单流识别)
    "smart_money": ".smart_money_20",
    # Salience Theory STR 因子 (凸显理论, cross-sectional)
    "salience": ".salience_str",
    # RFScore7 — 7信号基本面质量评分 (Piotroski改编A股版)
    "defense_rfscore7": ".defense_rfscore7",
    # Migrated JQ 因子集合（computed_rev5, computed_davol 等）
    "migrated_jq": ".migrated_jq",
    # Block 10 - 网络中心度因子（SCC / TCC / CC）
    # Dragon Tiger (龙虎榜席位截面因子)
    "dragon_tiger": ".dragon_tiger",
    "candlestick_shadow": ".candlestick_shadow",
    "network": ".stock_network_centrality",
    # Block 12 - ETF 轮动因子（VPT + Beta Score）
    "vpt_windowed": ".vpt_windowed",
    "etf_beta_score": ".etf_beta_score",
    # ETF+Alpha 两层策略因子
    "etf_alpha_layer": ".etf_alpha_layer",
    # ETF 择时因子 (23 个维度 D1-D10, scripts/wip_etf_timing → analysis_v2/factors/etf_timing)
    "etf_timing": ".etf_timing",
    # Block 11 - 原始估值因子（PB/PE/市值/股息率，从 stock_valuation 面板读取）
    "valuation": ".valuation",
    # Block 13 - 学术困境/估值长尾因子（托宾Q/O-Score/Campbell/KZ/CAPE/EVA/WACC）
    "distress_valuation": ".distress_valuation",
    # Block 14 - ESG 因子（综合/E/S/G分项/多源分歧度）
    "esg": ".esg",
    # Block 15 - 股权发行代理因子（补齐 MGMT 六异象的净股票发行/复合股权发行等）
    "equity_issuance": ".equity_issuance",
    # Block 16 - 经济学完备性补齐（无需新数据）：高阶矩/流动性价差/季节性
    "higher_moment_risk": ".higher_moment_risk",
    "liquidity_spread": ".liquidity_spread",
    "seasonality": ".seasonality",
    # Block 17 - 动量精细化 + 企业价值倍数补齐
    "momentum_extended": ".momentum_extended",
    "value_extended": ".value_extended",
    # Block 18 - 分析师预期扩展 + 股东结构（akshare 数据已在 adapter 落地，此前无因子消费）
    "analyst_forecast_extended": ".analyst_forecast_extended",
    "shareholder_structure": ".shareholder_structure",
    # Block 19 - 质量/派息复合因子（可持续增长率/净股东收益率/QMJ）
    "quality_composite": ".quality_composite",
    # Block 20 - 行业相对估值（复用 pe_ratio + 行业分类，不新增数据源）
    "industry_relative_valuation": ".industry_relative_valuation",
    # Block 21 - 投资者关注/情绪明细（千股千评 machine 参与度/关注指数，修复
    # get_stock_comment 的 symbol 参数 TypeError bug 后可用；快照广播，非真实历史序列）
    "investor_attention": ".investor_attention",
    # Block 22 - production 策略派生因子（28 个，prod_* 前缀，原先漏挂载到 lazy 列表）
    "production": ".production",
    # Block 23 - 评估表外置元数据因子（raw_* 由 schemas 派生 + talib_* + 零散）
    # 这些因子的计算代码在 factor_batch/（不走 compute(symbol) 范式），本模块只挂元数据
    "external_meta": ".external_meta",
    # Block 24 - 已存在但漏挂载补齐（2026-07-30 审计）
    "llm_factors": ".llm_factors",
    "smallcap_value": ".smallcap_value",
    "news_v2_factors": ".news_v2_factors",
    # 注: defense_p10p11.py 5 个 @register 全部被其他文件覆盖
    #   (f_score/tata ← style_quality.py；cfp/gs_ret_std_20 ← guosheng.py；
    #    fifty_two_week_close_rank ← momentum.py)
    # 挂载它只会引入重复注册,故不挂载。文件保留作为实现参考。
    }

_loaded_modules: set[str] = set()
_pending_loads: list[str] = list(_LAZY_FACTOR_MODULES)
_commercial_registered = False


def _import_factor_module(name: str) -> None:
    """导入单个因子子模块，处理顺序依赖和 commercial.register_all()。"""
    global _commercial_registered

    path = _LAZY_FACTOR_MODULES[name]

    # 顺序依赖：guosheng 必须在 commercial.register_all() 之后
    if name == "guosheng" and not _commercial_registered:
        _import_factor_module("commercial")

    try:
        importlib.import_module(path, __package__)
    except ModuleNotFoundError:
        if name != "trend_efficiency":
            raise
        logging.getLogger(__name__).debug(
            "numba not installed, trend_efficiency factors disabled"
        )

    _loaded_modules.add(name)

    if name == "commercial":
        globals()["commercial"].register_all()
        _commercial_registered = True


def _lazy_load_factor(_name: str) -> bool:
    """FactorRegistry.get() 的 miss 回调。

    首次调用时批量导入所有尚未加载的因子模块。
    返回 True 表示有新的模块被加载（FactorRegistry 应重试查找）。
    """
    any_loaded = False
    while _pending_loads:
        mod_name = _pending_loads.pop(0)
        if mod_name not in _loaded_modules:
            if SKIP_INTRADAY_FACTORS and mod_name in _INTRADAY_MODULE_NAMES:
                _loaded_modules.add(mod_name)
                continue
            try:
                _import_factor_module(mod_name)
            except Exception:
                # 导入失败时放回队首再抛出。否则该模块既已离队、又未记入
                # _loaded_modules，等于被永久丢弃：它定义的所有因子在本
                # 进程余生里都只会报 "Unknown factor"，即使失败原因（磁盘/
                # 内存抖动等）早已消失也不会重试。放回队首可让下次 get()
                # 重新尝试，同时保持"出队即拥有"的语义以兼容重入
                # （因子模块导入过程中可能嵌套触发 FactorRegistry.get()）。
                _pending_loads.insert(0, mod_name)
                raise
            any_loaded = True
    # trend_efficiency 不在 _LAZY_FACTOR_MODULES 中，单独处理
    if "trend_efficiency" not in _loaded_modules:
        _loaded_modules.add("trend_efficiency")
        try:
            importlib.import_module(".trend_efficiency", __package__)
            any_loaded = True
        except ModuleNotFoundError:
            logging.getLogger(__name__).debug(
                "numba not installed, trend_efficiency factors disabled"
            )
    return any_loaded


def __getattr__(name: str):
    """惰性导入因子子模块（PEP 562）。"""
    if name in _LAZY_FACTOR_MODULES:
        if name not in _loaded_modules:
            _import_factor_module(name)
        return globals().get(name)
    if name == "trend_efficiency":
        if "trend_efficiency" not in _loaded_modules:
            _loaded_modules.add("trend_efficiency")
            try:
                mod = importlib.import_module(".trend_efficiency", __package__)
                globals()["trend_efficiency"] = mod
            except ModuleNotFoundError:
                logging.getLogger(__name__).debug(
                    "numba not installed, trend_efficiency factors disabled"
                )
                globals()["trend_efficiency"] = None
        return globals().get("trend_efficiency")
    # transforms.py 中的函数（rank, zscore, zscore_cross_section, rank_pct 等）
    _TRANSFORM_FUNCS = frozenset({
        "rank", "zscore", "winsorize", "neutralize",
        "rank_pct", "rank_standardize_with_fill", "zscore_cross_section",
    })
    if name in _TRANSFORM_FUNCS:
        mod = importlib.import_module(".transforms", __package__)
        fn = getattr(mod, name, None)
        if fn is not None:
            globals()[name] = fn
            return fn
    # 冠军因子回流子包符号（惰性导入：champions 依赖 evaluation，为保持 factors
    # 主层不静态依赖 evaluation，此处走函数内导入而非模块级 import）。
    if name in ("DEFAULT_CHAMPIONS_DIR", "ChampionFactor", "ChampionRegistry"):
        mod = importlib.import_module(".champions.champion_registry", __package__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name in ("IngestResult", "enrich_champion_certificate"):
        mod = importlib.import_module(".champions.ingest", __package__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(name)


# ── 急加载（无因子注册副作用）──────────────────────────────────

# 统一对外 API
from .api import CachedFactorAPI, CachedQueryBuilder, FactorAPI, FactorResult

# 基类与注册表
from .base import FactorBase, FactorRegistry, get_dynamic_factors

# 注册惰性加载回调（必须在模块导入完成前设置）
FactorRegistry.set_lazy_loader(_lazy_load_factor)

# 冠军因子桥接（GA 挖掘 → FactorRegistry）
from .champion_factors import sync_champions_to_factors

# 冠军因子登记表/证书/回流管线（DEFAULT_CHAMPIONS_DIR / ChampionFactor /
# ChampionRegistry / IngestResult / enrich_champion_certificate）通过上方
# __getattr__ 惰性导出 —— 见该函数中的说明。
# 复合表达式因子（依赖解析）
from .compound import resolve_dependencies

# 工厂模块
from .factory import IndicatorFactor, create_factor, register_all_talib

# 基类
from .macro_base import MacroFactorBase

# 管道
from .pipeline import FactorPipeline, PostProcessStep

# 预处理
from .preprocess import Preprocessor

__all__ = [
    "DEFAULT_CHAMPIONS_DIR",
    "CachedFactorAPI",
    "CachedQueryBuilder",
    "ChampionFactor",
    "ChampionRegistry",
    "FactorAPI",
    "FactorBase",
    "FactorPipeline",
    "FactorRegistry",
    "FactorResult",
    "IndicatorFactor",
    "IngestResult",
    "PostProcessStep",
    "Preprocessor",
    "create_factor",
    "enrich_champion_certificate",
    "get_dynamic_factors",
    "rank_pct",
    "rank_standardize_with_fill",
    "register_all_talib",
    "resolve_dependencies",
    "sync_champions_to_factors",
    "zscore_cross_section",
]

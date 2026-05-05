"""Provider 能力注册与自动发现

用于声明数据源提供商的能力（实现了哪些 Mixin／方法），
替代 router.py 中手写的 _METHOD_PRIORITY 映射。
"""

from __future__ import annotations

import logging
from typing import Any

from .abstract_data_source import AbstractDataSource

logger = logging.getLogger(__name__)

_PROVIDER_METHODS: dict[str, set[str]] = {}
_PROVIDER_CATEGORIES: dict[str, set[str]] = {}


def discover_methods(provider: Any) -> set[str]:
    """自动发现 provider 实现了哪些 get_* 方法。"""
    methods = set()
    for attr_name in dir(provider):
        if attr_name.startswith("get_") and callable(getattr(provider, attr_name, None)):
            methods.add(attr_name)
    return methods


def discover_categories(provider: Any) -> set[str]:
    """自动发现 provider 实现了哪些 Mixin 类别。

    通过检查 provider 的 MRO 中是否包含对应的 Mixin 基类来判断。
    """
    categories = set()
    mro = {c.__name__ for c in type(provider).__mro__}
    known = {
        "MarketDataMixin": "market_data",
        "ValuationMixin": "valuation",
        "FinancialMixin": "financials",
        "IndexIndustryMixin": "index_industry",
        "MacroMixin": "macro",
        "MoneyFlowMixin": "money_flow",
        "TradingEventMixin": "trading_events",
        "CorporateEventMixin": "corporate_events",
        "ConceptMixin": "concept",
        "FundMixin": "fund",
        "ShareholderMixin": "shareholder",
        "AuxiliaryMixin": "auxiliary",
        "NewsMixin": "news",
    }
    for cls_name, cat_name in known.items():
        if cls_name in mro:
            categories.add(cat_name)
    return categories


def register_provider(name: str, provider_cls: type) -> None:
    """注册一个 provider 及其能力。

    Args:
        name: provider 名称（如 "akshare", "eastmoney"）
        provider_cls: provider 类（实现 AbstractDataSource 或部分 Mixin）
    """
    try:
        instance = provider_cls()
        _PROVIDER_METHODS[name] = discover_methods(instance)
        _PROVIDER_CATEGORIES[name] = discover_categories(instance)
        logger.info(
            "Registered provider '%s' with %d methods, categories=%s",
            name,
            len(_PROVIDER_METHODS[name]),
            sorted(_PROVIDER_CATEGORIES[name]),
        )
    except Exception as e:
        logger.warning("Failed to register provider '%s': %s", name, e)


def get_provider_methods(name: str) -> set[str]:
    """获取 provider 实现的方法集合。"""
    return _PROVIDER_METHODS.get(name, set())


def get_provider_categories(name: str) -> set[str]:
    """获取 provider 支持的类别集合。"""
    return _PROVIDER_CATEGORIES.get(name, set())


def get_method_providers(method_name: str) -> list[str]:
    """获取实现了某个方法的所有 provider 名称。"""
    result = []
    for pname, methods in _PROVIDER_METHODS.items():
        if method_name in methods:
            result.append(pname)
    return result


def list_providers() -> list[str]:
    return sorted(_PROVIDER_METHODS.keys())


def auto_build_priority() -> dict[str, list[str]]:
    """基于已注册 provider 的能力自动构建 _METHOD_PRIORITY 风格的映射。

    Returns:
        {method_name: [provider_names_by_priority]}
    """
    all_methods: set[str] = set()
    for methods in _PROVIDER_METHODS.values():
        all_methods.update(methods)

    priority: dict[str, list[str]] = {}
    for method in sorted(all_methods):
        providers = get_method_providers(method)
        if providers:
            priority[method] = providers
    return priority

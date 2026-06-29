"""jk2bt 桥接 — 让 jk2bt 策略调用 analysis_v2 的 plugin 因子。

设计目标：
  1. jk2bt 策略可以用 `from analysis_v2.integrations.jk2bt_bridge import plugin_factor` 直接用
  2. 不强制 jk2bt 依赖（懒加载 + ImportError 兜底）
  3. 复用 analysis_v2 的 PanelContext / Plugin / ChampionRegistry

核心 API：
  - list_plugin_factors()             : 列出所有可用 plugin 因子
  - compute_plugin_factor(name, ...)  : 计算单个 plugin 因子
  - PluginFactorAdapter               : 高级适配器（缓存 / 增量更新 / 持久化）
  - plugin_factor(name, ...)          : 顶层快捷函数（jk2bt 策略里直接用）

jk2bt 侧使用示例：
    from analysis_v2.integrations.jk2bt_bridge import plugin_factor

    # 在 jk2bt 策略里：
    mom = plugin_factor("ex_momentum_reversal_20d", securities, end_date, count=120)
    # mom 是 wide DataFrame (date × symbol)，可直接喂给 jk2bt 的选股逻辑
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

logger = logging.getLogger("analysis_v2.jk2bt_bridge")


# ════════════════════════════════════════════════════════════════════════════
# 工具：从 jk2bt 数据格式构造 PanelContext
# ════════════════════════════════════════════════════════════════════════════


def _df_to_daily(price_df: pd.DataFrame) -> pd.DataFrame:
    """把 jk2bt 风格的 price DataFrame 转成 long 表 daily。

    jk2bt price DataFrame: index=date, columns=symbol, values=price
    long 表: columns=[date, symbol, close, ...]
    """
    if price_df is None or price_df.empty:
        return pd.DataFrame(columns=["date", "symbol", "close"])
    wide = price_df.copy()
    if not isinstance(wide.index, pd.DatetimeIndex):
        wide.index = pd.to_datetime(wide.index)
    long = wide.stack(future_stack=True).reset_index()
    long.columns = ["date", "symbol", "close"]
    return long


def _build_panel_from_jq(
    securities: list[str] | str | None = None,
    end_date: str | None = None,
    count: int = 252,
    panel_factory: Callable | None = None,
):
    """从 jk2bt 风格参数构造 PanelContextView。

    优先用 panel_factory（用户自定义），否则尝试从 jk2bt 的 attribute_history
    拉取 close 数据来构造最小可用 panel。
    """
    from analysis_v2.mining.controllib import panel, get_batch_ctx, PanelContextView

    if panel_factory is not None:
        return panel_factory(securities, end_date, count)

    cached = get_batch_ctx()
    if cached is not None:
        return PanelContextView(cached)

    # 尝试从 jk2bt 拉数据
    try:
        from jk2bt.api.market import attribute_history  # type: ignore
        if securities is None:
            securities = []
        if isinstance(securities, str):
            securities = [securities]
        price_df = attribute_history(
            securities, ["close"], count=count, end_date=end_date, adjust="hfq"
        )
        daily = _df_to_daily(price_df)
        if not daily.empty:
            return panel(daily=daily, count=count)
    except ImportError:
        logger.debug("jk2bt not installed, cannot auto-load price data")
    except Exception as exc:
        logger.warning("Failed to load jk2bt data: %s", exc)

    # 兜底：返回空 panel（plugin 可选返回 None）
    return panel(daily=pd.DataFrame(columns=["date", "symbol", "close"]), count=count)


# ════════════════════════════════════════════════════════════════════════════
# 公共 API
# ════════════════════════════════════════════════════════════════════════════


def list_plugin_factors(direction: str | None = None) -> list[str]:
    """列出所有已注册的 plugin 因子名。"""
    from analysis_v2.mining.plugin import list_plugins
    return list_plugins(direction=direction)


def list_plugin_directions() -> list[str]:
    """列出所有 plugin 方向（16 大方向标签）。"""
    from analysis_v2.mining.plugin import list_plugin_directions
    return list_plugin_directions()


def auto_load_plugins(directory: str | None = None) -> int:
    """加载 plugin（默认从 analysis_v2.plugins 目录）。

    Returns:
        加载的 plugin 数量
    """
    from analysis_v2.mining.plugin import auto_discover
    if directory is None:
        here = Path(__file__).resolve().parent.parent / "plugins"
        directory = str(here)
    return auto_discover(directory)


def compute_plugin_factor(
    name: str,
    securities: list[str] | str | None = None,
    end_date: str | None = None,
    count: int = 252,
    panel_factory: Callable | None = None,
    **plugin_kwargs,
) -> pd.DataFrame | None:
    """计算一个 plugin 因子。

    Args:
        name: plugin 名字（如 "ex_momentum_reversal_20d"）
        securities: 股票列表（jk2bt 风格）
        end_date: 截止日期
        count: 历史数据条数
        panel_factory: 自定义 panel 构造函数
        **plugin_kwargs: 传给 plugin 的参数

    Returns:
        宽表因子 DataFrame (date × symbol)，None 表示 plugin 未产出
    """
    from analysis_v2.mining.plugin import run_plugin
    panel_view = _build_panel_from_jq(
        securities=securities, end_date=end_date, count=count,
        panel_factory=panel_factory,
    )
    return run_plugin(name, panel_view, **plugin_kwargs)


# ════════════════════════════════════════════════════════════════════════════
# jk2bt 适配层
# ════════════════════════════════════════════════════════════════════════════


class PluginFactorAdapter:
    """高级 plugin 因子适配器。

    用法：
        adapter = PluginFactorAdapter()
        adapter.load()  # 从 analysis_v2.plugins 自动加载
        mom = adapter.factor("ex_momentum_reversal_20d", securities, end_date)
    """

    def __init__(self, plugins_dir: str | None = None):
        self.plugins_dir = plugins_dir
        self._loaded = False

    def load(self) -> int:
        if not self._loaded:
            auto_load_plugins(self.plugins_dir)
            self._loaded = True
        # 返回当前可用 plugin 总数（而非 delta），便于上层判断
        n = len(list_plugin_factors())
        logger.info("PluginFactorAdapter: %d plugins available", n)
        return n

    def factor(
        self,
        name: str,
        securities: list[str] | str | None = None,
        end_date: str | None = None,
        count: int = 252,
        **kwargs,
    ) -> pd.DataFrame | None:
        if not self._loaded:
            self.load()
        return compute_plugin_factor(
            name, securities=securities, end_date=end_date, count=count,
            **kwargs,
        )

    def __call__(self, *args, **kwargs) -> pd.DataFrame | None:
        return self.factor(*args, **kwargs)


# ════════════════════════════════════════════════════════════════════════════
# 顶层快捷函数
# ════════════════════════════════════════════════════════════════════════════

_default_adapter: PluginFactorAdapter | None = None


def plugin_factor(
    name: str,
    securities: list[str] | str | None = None,
    end_date: str | None = None,
    count: int = 252,
    **kwargs,
) -> pd.DataFrame | None:
    """jk2bt 策略里直接用的 plugin 因子计算（懒加载）。

    第一次调用时自动加载所有 plugin。
    """
    global _default_adapter
    if _default_adapter is None:
        _default_adapter = PluginFactorAdapter()
    return _default_adapter.factor(
        name, securities=securities, end_date=end_date, count=count, **kwargs,
    )


def run_plugin_pipeline(
    plugin_names: list[str],
    panel_factory: Callable | None = None,
    storage_path: str | None = None,
    return_horizon: int = 5,
    min_abs_ic: float = 0.02,
    min_ic_ir: float = 0.3,
    **kwargs,
) -> dict[str, Any]:
    """跑 plugin pipeline（orchestrator._run_plugin_pipeline 的便利包装）。

    Returns:
        orchestrator run_mining_pipeline 的返回 dict
    """
    from analysis_v2.mining.orchestrator import run_mining_pipeline
    cfg = {
        "pipeline_type": "plugin",
        "plugin_names": plugin_names,
        "panel_factory": panel_factory,
        "plugin_storage_path": storage_path,
        "return_horizon": return_horizon,
        "min_abs_ic": min_abs_ic,
        "min_ic_ir": min_ic_ir,
        "min_n_periods": 60,
    }
    return run_mining_pipeline(cfg)


__all__ = [
    "list_plugin_factors",
    "list_plugin_directions",
    "auto_load_plugins",
    "compute_plugin_factor",
    "PluginFactorAdapter",
    "plugin_factor",
    "run_plugin_pipeline",
]

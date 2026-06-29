"""PanelFactorBase — 全截面 (cross_sectional) 计算因子基类。

用途：适配原有 plugin 系统中 `produce(panel)` 的范式。
- FactorBase.compute(symbol, end_date)       → 单只时序
- PanelFactorBase.produce(panel)              → 全截面同步计算

子类只需覆写 produce()，自动继承 compute() / compute_batch()。

迁移目标：原 `@register_plugin` 装饰的函数，可以不改逻辑直接改成
继承 PanelFactorBase 的子类（class.produce），通过 FactorRegistry 统一调度。
"""
from __future__ import annotations

import inspect
import logging
from typing import Any

import pandas as pd

from ..core.config import DEFAULT_COUNT
from .base import FactorBase

logger = logging.getLogger(__name__)


class PanelFactorBase(FactorBase):
    """全截面因子基类 — 输入是整张 panel（包含所有股票），输出仍是宽表。

    与 FactorBase 的关键差异：
    - compute_batch 默认实现改为：构造 PanelContextView → 调 produce(p, **kw)
    - 标记 cross_sectional=True, phase=1
    - group 字段保留旧 direction 用于迁移期回查（之后会废弃）
    """

    cross_sectional: bool = True   # 标记为截面因子
    phase: int = 1                # 默认是截面衍生 (非 0=基础)
    group: str = ""               # 旧 direction 别名 (迁移期保留)

    # ── produce：子类必须覆写 ───────────────────────────────

    def produce(self, panel, **kwargs) -> pd.DataFrame | None:
        """子类实现：全截面计算。

        Args:
            panel: PanelContextView（controllib.panel(...) 构造）
            **kwargs: 由类属性 params / 调用方 overrides 合并得到

        Returns:
            pd.DataFrame: 宽表 (date × symbol)
            None: 无法计算（数据不足 / 数据要求不满足）
        """
        raise NotImplementedError(
            f"{type(self).__name__}.produce() 必须由子类实现"
        )

    # ── 单只: 走批量 — 满足 FactorRegistry 接口 ──────────────

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        """单只接口：底层走 compute_batch 取整截面，再抽取 symbol 列。"""
        df = self.compute_batch([symbol], end_date=end_date, **kwargs)
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        s = df[symbol]
        # 若因 cross-section 处理后 Series 是 datetime index, 直接返回
        return s

    # ── 批量: 构造 panel → 委托 produce ────────────────────

    def compute_batch(
        self,
        symbols: list[str] | None = None,
        end_date: str | None = None,
        start_date: str | None = None,
        panel_view=None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """批量接口。

        优先级:
          1) 若 caller 传了 panel_view（外部已经构建好的 panel）→ 直接调 produce
          2) 否则用 symbols/end_date 构造 PanelContextView → 调 produce

        这样既兼容 '外部构造 + 调一次 produce' 的旧 plugin 调用范式，
        也兼容 FactorRegistry 标准 compute_batch 范式。
        """
        # 路径 1：调用方已构造 panel（绝大多数 plugin 场景）
        if panel_view is not None:
            out = self.produce(panel_view, **kwargs)
            return out if out is not None else pd.DataFrame()

        # 路径 2：从 symbols 构造 panel（CLI / pipeline 用）
        from ..mining.controllib import panel as make_panel

        kwargs_panel: dict[str, Any] = {}
        if end_date is not None:
            kwargs_panel["end_date"] = end_date
        if start_date is not None:
            kwargs_panel["start_date"] = start_date
        kwargs_panel["count"] = DEFAULT_COUNT

        try:
            p = make_panel(
                symbols=list(symbols) if symbols else [],
                **kwargs_panel,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "PanelFactorBase %s: 构造 panel 失败 (%s) - 返回空 DataFrame",
                type(self).__name__, exc,
            )
            return pd.DataFrame()

        out = self.produce(p, **kwargs)
        return out if out is not None else pd.DataFrame()

    # ── 元数据：可调参数从 produce 签名推断 ──────────────────

    @property
    def params(self) -> dict[str, Any]:
        """从 produce() 签名的 default 值推断可调参数。

        不需要把 default_params 显式写到类属性 — 装饰器用 inspect 提取即可。
        """
        try:
            sig = inspect.signature(self.produce)
        except (TypeError, ValueError):
            return {}
        return {
            k: v.default
            for k, v in sig.parameters.items()
            if v.default is not inspect.Parameter.empty
            and k not in ("self", "panel")
        }


__all__ = ["PanelFactorBase"]

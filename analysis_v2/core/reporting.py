"""报告与图表统一接口 — 消除 evaluation/backtesting → visualization 反向依赖

可视化实现（analysis_v2.visualization 模块）应实现本模块定义的接口。
下层模块（evaluation, backtesting）只依赖本模块的抽象定义。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import pandas as pd


class ChartRenderer(Protocol):
    """图表渲染器协议 — 生成图表数据/HTML/图片"""

    def render(self, data: Any, **kwargs: Any) -> str:
        """渲染图表，返回 HTML/Base64 字符串"""
        ...


class PlottingContext(Protocol):
    """绘图上下文协议 — 提供全局绘图设置"""

    def figure(self, **kwargs: Any) -> object: ...

    def savefig(self, path: str, **kwargs: Any) -> None: ...

    def close(self) -> None: ...


# ── 绘图函数协议 ──────────────────────────────────────────
# 下层模块（evaluation/backtesting）应接受这些协议类型的参数，
# 由上层（CLI 入口/visualization 模块）实例化后传入。


class ICChartRenderer(Protocol):
    """IC 时序图渲染器"""

    def plot_ic_timeseries(self, ic_data: pd.DataFrame, **kwargs: Any) -> str: ...


class ReportGenerator(ABC):
    """报告生成器基类"""

    @abstractmethod
    def generate(self, result: Any, path: str | None = None) -> str:
        """生成报告并写入文件（若 path 不为 None），返回报告文本"""

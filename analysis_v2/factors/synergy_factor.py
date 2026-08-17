"""主题共振因子 — 跨股票协同检测

共 4 个因子，均继承 FactorBase，category="synergy"：

    theme_resonance_5d      近5天主题篮子内触发突破信号的比例
    theme_resonance_20d     近20天主题篮子内触发突破信号的比例
    theme_coherence         主题篮子内日收益横截面相关系数均值
    theme_leader_score       个股在主题中的领头羊分数（-1~1）

依赖:
    - ThemeRegistry (core/theme_config.py)
    - 突破检测器：经 `core/detectors.py::SignalDetectorRegistry` 注入，
      实现由 `signals/breakthrough.py::BreakoutSignal` 在 import 时注册
      （factors 在 L1、signals 在 L2，不能直接 import）
"""

from __future__ import annotations

import logging
from typing import ClassVar

import numpy as np
import pandas as pd

from ..core.config import DEFAULT_COUNT
from ..core.detectors import BREAKOUT, SignalDetectorRegistry
from ..core.theme_config import ThemeRegistry
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)


def _get_basket(symbol: str) -> list[str] | None:
    """获取 symbol 所属主题篮子"""
    registry = ThemeRegistry()
    # 先检查反向索引，避免触发规则引擎的数据源初始化
    if not registry.has_symbol(symbol):
        return None
    themes = registry.resolve_theme(symbol)
    if not themes:
        return None
    return registry.get_basket(themes[0])


def _count_breakouts_in_basket(
    basket: list[str],
    end_date: str | None,
    lookback_days: int,
) -> int:
    """检测主题篮子中触发突破信号的股票数量"""
    if len(basket) < 3:
        return 0
    factory = SignalDetectorRegistry.get(BREAKOUT)
    if factory is None:
        # 没有人 import analysis_v2.signals，注册表为空 → 因子恒为 0。
        #
        # 2026-08-17 从 debug 提到 warning。这两个因子（theme_resonance_5d/20d）
        # 刚刚才因为"构造探测器时传错参数 → TypeError 被 except 吞掉 → 长期恒为
        # 0"被修过一次（7f00297）。改成注册表注入后，"注册表为空"会让它们**回到
        # 完全一样的症状**，而 debug 级别在默认日志配置下不可见——等于把刚修好的
        # 静默失败换了个方式又装回去。这里返回的 0 会直接进因子面板、进 IC、进
        # 回测，是一个看起来合法的值，必须让它在日志里留下痕迹。
        logger.warning(
            "主题共振因子拿不到突破探测器（SignalDetectorRegistry 里没有 %r），"
            "本次计数按 0 处理——这会让 theme_resonance_* 恒为 0。"
            "探测器由 analysis_v2.signals 在被 import 时注册，"
            "请确认调用链里 import 过它（analysis_v2.api 已代为装配）。",
            BREAKOUT,
        )
        return 0
    try:
        signal = factory(window=lookback_days)
        count = 0
        for sym in basket:
            try:
                result = signal.detect(sym, end_date)
                if not result.empty and result["direction"].iloc[-1] == "buy":
                    count += 1
            except Exception:
                continue
        return count
    except Exception:
        logger.exception(
            "主题共振因子构造/调用突破探测器失败，本次计数按 0 处理"
        )
        return 0


def _compute_coherence(
    basket: list[str],
    end_date: str | None,
    window: int = 20,
) -> float:
    """计算主题篮子内日收益的横截面相关系数均值"""
    if len(basket) < 3:
        return np.nan
    try:
        from ..data.context import DataSourceContext

        ds = DataSourceContext.get_data_source()
        # 获取所有篮子股票的行情数据
        returns_list = []
        for sym in basket:
            try:
                df = ds.get_stock_daily(sym, end_date=end_date, count=window + 10)
                if df is not None and not df.empty:
                    ret = df["close"].pct_change().tail(window)
                    returns_list.append(ret.rename(sym))
            except Exception:
                continue
        if len(returns_list) < 3:
            return np.nan
        panel = pd.concat(returns_list, axis=1)
        corr = panel.corr()
        # 取上三角均值（不含对角线）
        triu = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        return float(triu.stack().mean())
    except Exception:
        return np.nan


class ThemeResonanceFactor(FactorBase):
    """主题共振因子基类 — 跨股票协同检测"""

    name: str = ""
    category: str = "synergy"
    error_policy: ClassVar[str] = "tolerant"
    cross_sectional: bool = True

    def __init__(
        self,
        name: str,
        window: int = 5,
        metric: str = "resonance",
    ):
        super().__init__()
        self.name = name
        self._window = window
        self._metric = metric

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        basket = _get_basket(symbol)
        if basket is None or len(basket) < 3:
            return pd.Series([np.nan], index=[pd.Timestamp(end_date or pd.Timestamp.today())])

        if self._metric == "resonance":
            total = len(basket)
            triggered = _count_breakouts_in_basket(basket, end_date, self._window)
            value = triggered / total

        elif self._metric == "coherence":
            value = _compute_coherence(basket, end_date, self._window)

        elif self._metric == "leader":
            value = self._compute_leader_score(symbol, basket, end_date)

        else:
            value = np.nan

        date = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        return pd.Series([value], index=[pd.Timestamp(date)])

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """批量计算 — 每个 symbol 的所属主题可能不同，逐个计算"""
        results = {}
        for sym in symbols:
            try:
                series = self.compute(sym, end_date=end_date)
                if not series.empty:
                    results[sym] = series.iloc[0]
            except Exception:
                results[sym] = np.nan
        date = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        return pd.DataFrame([results], index=[pd.Timestamp(date)])

    def _compute_leader_score(
        self,
        symbol: str,
        basket: list[str],
        end_date: str | None,
    ) -> float:
        """领头羊分数：衡量该股票在主题中的引领地位

        计算方法：
        1. 获取篮子内各股票在窗口内的累计涨幅排名
        2. 结合首次出现突破信号的时序（先突破 = 更高分）
        3. 返回 -1~1 的分数
        """
        try:
            from ..data.context import DataSourceContext

            ds = DataSourceContext.get_data_source()
            returns_list = []
            for sym in basket:
                try:
                    df = ds.get_stock_daily(sym, end_date=end_date, count=self._window + 5)
                    if df is not None and not df.empty:
                        ret = df["close"].pct_change().sum()
                        returns_list.append((sym, ret))
                except Exception:
                    continue
            if len(returns_list) < 3:
                return np.nan
            # 按累计涨幅排序
            returns_list.sort(key=lambda x: x[1], reverse=True)
            rank_map = {sym: i for i, (sym, _) in enumerate(returns_list)}
            n = len(returns_list)
            rank_score = 1 - (2 * rank_map.get(symbol, n - 1) / (n - 1))
            return float(np.clip(rank_score, -1.0, 1.0))
        except Exception:
            return np.nan

    def __repr__(self) -> str:
        return (
            f"ThemeResonanceFactor(name={self.name}, "
            f"window={self._window}, metric={self._metric})"
        )


# ── 注册 4 个因子 ───────────────────────────────────────────────────

@FactorRegistry.register("theme_resonance_5d")
class ThemeResonance5d(ThemeResonanceFactor):
    name = "theme_resonance_5d"
    category = "synergy"
    description = "近5天主题篮子内触发突破信号的股票比例"
    detail = (
        "数据来源：主题定义 (ThemeRegistry) + 突破信号 (BreakoutSignal)\n"
        "构造方法：主题篮子内触发突破信号的股票数 / 篮子总股票数\n"
        "含义：0~1，越高表示主题共振越强\n"
        "使用场景：确认主题进入共识阶段"
    )

    def __init__(self):
        super().__init__(name="theme_resonance_5d", window=5, metric="resonance")


@FactorRegistry.register("theme_resonance_20d")
class ThemeResonance20d(ThemeResonanceFactor):
    name = "theme_resonance_20d"
    category = "synergy"
    description = "近20天主题篮子内触发突破信号的股票比例"

    def __init__(self):
        super().__init__(name="theme_resonance_20d", window=20, metric="resonance")


@FactorRegistry.register("theme_coherence")
class ThemeCoherence(ThemeResonanceFactor):
    name = "theme_coherence"
    category = "synergy"
    description = "主题篮子内日收益横截面相关系数均值"
    detail = (
        "数据来源：主题定义 (ThemeRegistry) + 日行情\n"
        "构造方法：篮子内所有股票日收益两两相关系数的均值\n"
        "含义：0~1，越高表示篮子内股票同步运动\n"
        "说明：高 coherence 是主题确认的补充证据"
    )

    def __init__(self):
        super().__init__(name="theme_coherence", window=20, metric="coherence")


@FactorRegistry.register("theme_leader_score")
class ThemeLeaderScore(ThemeResonanceFactor):
    name = "theme_leader_score"
    category = "synergy"
    description = "个股在主题中的领头羊分数"
    detail = (
        "数据来源：主题定义 (ThemeRegistry) + 日行情\n"
        "构造方法：按累计涨幅在篮子内排名，归一化为 -1~1\n"
        "含义：1=最强领头羊，-1=最弱跟随者，NaN=不属于该主题\n"
        "使用场景：在主题共振时选择领头羊而非跟风股"
    )

    def __init__(self):
        super().__init__(name="theme_leader_score", window=20, metric="leader")

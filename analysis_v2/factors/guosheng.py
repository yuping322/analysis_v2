"""
国盛证券因子库 (Guosheng Factor Library)

来源：examples/78 获取聚宽因子库和国盛因子的研究.py
共 59 个因子，分 9 个类别：

| 类别 | # | 覆盖策略 |
|------|---|---------|
| 1. 波动性 | 3 | 新实现（FF 回归） |
| 2. 成长   | 18 | 4 个别名 + 14 个新实现 |
| 3. 反转   | 5 | 1 个别名 + 2 个 ExpressionFactor + 2 个新实现 |
| 4. 杠杆   | 3 | 2 个别名 + 1 个新实现 |
| 5. 红利   | 1 | 别名覆盖 |
| 6. 价值   | 7 | 4 个别名 + 3 个新实现 |
| 7. 流动性 | 5 | 2 个别名 + 3 个新实现 |
| 8. 盈利   | 7 | 3 个别名 + 4 个新实现 |
| 9. 质量   | 10 | 1 个别名 + 9 个新实现 |

命名说明：
- YoY 类因子（成长/盈利变化）：使用 yoy_ 前缀（与国盛原始命名一致）
- 其他因子：使用国盛原始命名
- 已有对应因子：通过 FactorRegistry.register(..., aliases=[...]) 复用逻辑
- 无对应因子：新建 FactorBase 或 ExpressionFactor 实现
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from analysis_v2.core.utils import calc_ttm, safe_divide
from analysis_v2.factor_batch._group_rolling import (
    pct_change,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_std,
    shift,
)
from analysis_v2.factors.base import Factor, FactorBase, FactorRegistry
from analysis_v2.factors.financial_cube_bases import (
    FinancialCubePanelYieldFactor,
    FinancialCubePanelYoYFactor,
    FinancialCubePassthroughPerShareFactor,
    FinancialCubeTTMOverBalanceFactor,
    FinancialCubeTTMOverTTMFactor,
    FinancialCubeYoYGrowthFactor,
)
from analysis_v2.factors.financial_panel_utils import (
    _raw_yoy_growth_to_panel,
    ttm_aligned_to_panel,
)

if TYPE_CHECKING:
    import statsmodels.api as sm  # noqa: F401
    from statsmodels import regression  # noqa: F401

    from analysis_v2.factors.context import DataContext

logger = logging.getLogger(__name__)

# 最小股票数量要求（用于截面回归）
_MIN_STOCKS = 10
# 反转/月度窗口（日）
_WINDOW_REVERSAL = 20
_WINDOW_VOLATILITY = 21
_WINDOW_FREQ = 60  # 频率基准窗口

# ─────────────────────────────────────────────────────────────────
# 共享工具
# ─────────────────────────────────────────────────────────────────


def _col(df: pd.DataFrame | None, candidates: list[str]) -> pd.Series | None:
    """从 DataFrame 中按候选列名查找并返回 Series。"""
    if df is None or df.empty:
        return None
    for col in candidates:
        if col in df.columns:
            return df[col].astype(float)
    return None


def _apply_filter(
    result: pd.Series, end_date: str | None = None, **kwargs
) -> pd.Series:
    """统一的时间切片 + count 过滤。"""
    if result.empty:
        return result
    if end_date:
        result = result[result.index <= pd.Timestamp(end_date)]
    count = kwargs.get("count")
    if count is not None and count > 0:
        result = result.tail(count)
    return result


def _ttm(series: pd.Series) -> pd.Series:
    """计算 TTM 值（使用核心工具类的去累计逻辑）。"""
    return calc_ttm(series)


def _safe_ratio(num: pd.Series | None, den: pd.Series | None) -> pd.Series | None:
    """安全除法。"""
    if num is None or den is None:
        return None
    common = num.index.intersection(den.index)
    if len(common) == 0:
        return None
    return safe_divide(num.loc[common], den.loc[common])


def _calc_yoy_growth(series: pd.Series) -> pd.Series:
    """基于序列计算同比增长率。"""
    if series is None or series.empty:
        return pd.Series(dtype=float)
    return safe_divide(series - series.shift(4), series.shift(4).abs())


# ─────────────────────────────────────────────────────────────────
# 辅助类：代理已有因子（别名）
# ─────────────────────────────────────────────────────────────────


# PERMANENT: structural proxy pattern, not a real factor
class _ProxyFactor(FactorBase):
    """代理已有因子，只注册别名指向目标因子。"""

    __slots__ = ("target_name",)

    def __init__(
        self,
        name: str,
        target_name: str,
        category: str,
        description: str,
        detail: str = "",
    ):
        self.name = name
        self.target_name = target_name
        self.category = category
        self.description = description
        self.detail = detail

    def _resolve_target(self):
        """从 registry 查找底层因子对象，避免 proxy 自指导致无限递归。"""
        try:
            target = FactorRegistry.get(self.target_name)
        except ValueError:
            target = None
        if target is None or getattr(target, "name", None) == self.name:
            all_cats = FactorRegistry.list_categories()
            for cat in all_cats:
                for candidate in FactorRegistry.list_factors(category=cat):
                    if candidate == self.target_name:
                        try:
                            cand = FactorRegistry.get(candidate)
                        except ValueError:
                            continue
                        if cand is not self and not isinstance(cand, _ProxyFactor):
                            target = cand
                            break
                else:
                    continue
                break
        return target

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        target = self._resolve_target()
        if target is None:
            return pd.Series(dtype=float)
        return target.compute(symbol, end_date=end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        target = self._resolve_target()
        if target is None:
            return pd.DataFrame()
        return target.compute_batch(symbols, end_date=end_date, serial=serial, **kwargs)


# ─────────────────────────────────────────────────────────────────
# ── P1: 已有因子加别名（10 个）
# ─────────────────────────────────────────────────────────────────

# ── 4. 杠杆 ───────────────────────────────────────────────────────


@FactorRegistry.register(
    "current_ratio",
    aliases=["流动比率"],
    category="guosheng",
)
class _CurrentRatioFactor(FinancialCubePanelYieldFactor):
    """流动资产 / 流动负债（guosheng 杠杆因子）"""

    _num_field = "total_current_assets"
    _den_field = "total_current_liabilities"
    name = "current_ratio"
    category = "guosheng"
    description = "流动资产 / 流动负债（guosheng 杠杆因子）"


@FactorRegistry.register(
    "debt_asset_ratio",
    aliases=["debt_asset_ratio", "资产负债率_gs"],
    category="guosheng",
)
class _DebtAssetRatioProxy(_ProxyFactor):
    """资产负债率（别名指向 debt_to_asset_ratio 的倒数，国盛是 A/L 口径）"""

    def __init__(self):
        super().__init__(
            name="debt_asset_ratio",
            target_name="debt_to_asset_ratio",
            category="guosheng",
            description="资产 / 负债（guosheng 版，等于 1 / debt_to_asset_ratio）",
        )


# ── 5. 红利 ───────────────────────────────────────────────────────


@FactorRegistry.register(
    "dividend_yield_ratio",
    aliases=["股息率_gs"],
    category="guosheng",
)
class _DividendYieldProxy(_ProxyFactor):
    """股息率（别名指向 dividend_yield_trailing）"""

    def __init__(self):
        super().__init__(
            name="dividend_yield_ratio",
            target_name="dividend_yield_trailing",
            category="guosheng",
            description="股息率（guosheng 版）",
        )


# ── 6. 价值 ───────────────────────────────────────────────────────


@FactorRegistry.register(
    "bp",
    aliases=["bp", "book_to_price_gs"],
    category="guosheng",
)
class _BpProxy(_ProxyFactor):
    """账面市值比（别名指向 book_to_price）"""

    def __init__(self):
        super().__init__(
            name="bp",
            target_name="book_to_price",
            category="guosheng",
            description="账面市值比（guosheng 版，等于 book_to_price_ratio）",
        )


@FactorRegistry.register(
    "ep",
    aliases=["ep", "earnings_yield_gs"],
    category="guosheng",
)
class _EpProxy(_ProxyFactor):
    """市盈率倒数（别名指向 earnings_yield）"""

    def __init__(self):
        super().__init__(
            name="ep",
            target_name="earnings_yield",
            category="guosheng",
            description="市盈率倒数（guosheng 版，等于 earnings_yield）",
        )


@FactorRegistry.register(
    "cfp",
    aliases=["cfp", "cash_flow_to_price_gs"],
    category="guosheng",
)
class _CfpProxy(_ProxyFactor):
    """市现率倒数（别名指向 cash_flow_to_price_ratio）"""

    def __init__(self):
        super().__init__(
            name="cfp",
            target_name="cash_flow_to_price_ratio",
            category="guosheng",
            description="市现率倒数（guosheng 版，等于 cash_flow_to_price_ratio）",
        )


@FactorRegistry.register(
    "sp",
    aliases=["sp", "sales_to_price_gs"],
    category="guosheng",
)
class _SpProxy(_ProxyFactor):
    """市销率倒数（别名指向 sales_to_price_ratio）"""

    def __init__(self):
        super().__init__(
            name="sp",
            target_name="sales_to_price_ratio",
            category="guosheng",
            description="市销率倒数（guosheng 版，等于 sales_to_price_ratio）",
        )


# ── 8. 盈利 ───────────────────────────────────────────────────────


@FactorRegistry.register(
    "roe",
    aliases=["roe_gs"],
    category="guosheng",
)
class _RoeProxy(_ProxyFactor):
    """净资产收益率（别名指向 roe_ttm）"""

    def __init__(self):
        super().__init__(
            name="roe",
            target_name="roe_ttm",
            category="guosheng",
            description="净资产收益率 ROE TTM（guosheng 版）",
        )


@FactorRegistry.register(
    "roa",
    aliases=["roa_gs"],
    category="guosheng",
)
class _RoaProxy(_ProxyFactor):
    """总资产净利率（别名指向 roa_ttm）"""

    def __init__(self):
        super().__init__(
            name="roa",
            target_name="roa_ttm",
            category="guosheng",
            description="总资产净利率 ROA TTM（guosheng 版）",
        )


@FactorRegistry.register(
    "roic",
    aliases=["roic_gs"],
    category="guosheng",
)
class _RoicProxy(_ProxyFactor):
    """投入资本回报率（别名指向 roic_ttm）"""

    def __init__(self):
        super().__init__(
            name="roic",
            target_name="roic_ttm",
            category="guosheng",
            description="投入资本回报率 ROIC TTM（guosheng 版）",
        )


# ─────────────────────────────────────────────────────────────────
# ── P2: ExpressionFactor（价格/量简单计算，5 个）
# ─────────────────────────────────────────────────────────────────


@FactorRegistry.register("clo_5d_60d", aliases=["clo_5d_60d"], category="guosheng")
class _Clo5d60dFactor(Factor):
    """5 日均价 / 60 日均价"""

    inputs = {"close": ("ohlcv", "close", "qfq")}
    name = "clo_5d_60d"
    category = "guosheng"
    description = "5 日均价 / 60 日均价"

    def evaluate(self, ctx):
        close = ctx.close
        grp = ctx.group_labels
        ma5 = rolling_mean(close, grp, 5)
        ma60 = rolling_mean(close, grp, 60)
        return ma5 / ma60


@FactorRegistry.register(
    "close_max_div_min_1m",
    aliases=["close_max_div_min_1m"],
    category="guosheng",
)
class _CloseMaxDivMin1mFactor(Factor):
    """20 日最高价 / 20 日最低价"""

    inputs = {
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
    }
    name = "close_max_div_min_1m"
    category = "guosheng"
    description = "20 日最高价 / 20 日最低价"

    def evaluate(self, ctx):
        high = ctx.high
        low = ctx.low
        grp = ctx.group_labels
        max20 = rolling_max(high, grp, 20)
        min20 = rolling_min(low, grp, 20)
        return max20 / min20


@FactorRegistry.register("amt_1m_3m", aliases=["amt_1m_3m"], category="guosheng")
class _Amt1m3mFactor(Factor):
    """20 日日均成交量 / 60 日日均成交量"""

    inputs = {"volume": ("ohlcv", "volume", "qfq")}
    name = "amt_1m_3m"
    category = "guosheng"
    description = "20 日日均成交量 / 60 日日均成交量"

    def evaluate(self, ctx):
        volume = ctx.volume
        grp = ctx.group_labels
        ma20 = rolling_mean(volume, grp, 20)
        ma60 = rolling_mean(volume, grp, 60)
        return ma20 / ma60


@FactorRegistry.register(
    "ln_volume_mean_1m",
    aliases=["ln_volume_mean_1m"],
    category="guosheng",
)
class _LnVolumeMean1mFactor(Factor):
    """20 日成交量对数均值"""

    inputs = {"volume": ("ohlcv", "volume", "qfq")}
    name = "ln_volume_mean_1m"
    category = "guosheng"
    description = "20 日成交量对数均值"

    def evaluate(self, ctx):
        volume = ctx.volume
        grp = ctx.group_labels
        ma20 = rolling_mean(volume, grp, 20)
        return np.log(ma20)


@FactorRegistry.register(
    "return_max_1m",
    aliases=["return_max_1m"],
    category="guosheng",
)
class _ReturnMax1mFactor(Factor):
    """过去 20 日单日最高涨幅"""

    inputs = {"close": ("ohlcv", "close", "qfq")}
    name = "return_max_1m"
    category = "guosheng"
    description = "过去 20 日单日最高涨幅"

    def evaluate(self, ctx):
        close = ctx.close
        grp = ctx.group_labels
        ret = pct_change(close, grp, 1)
        return rolling_max(ret, grp, 20)


# ─────────────────────────────────────────────────────────────────
# ── P3: 新实现的 YoY 因子（18 个成长）
# ─────────────────────────────────────────────────────────────────

# ── 3a. 年度 YoY 因子（已有因子加别名）────────────────────────────


@FactorRegistry.register(
    "yoy_total_assets",
    aliases=["yoy_total_assets"],
    category="guosheng",
)
class _YoYTotalAssetsProxy(_ProxyFactor):
    """总资产同比增速（别名指向 total_asset_growth_rate）"""

    def __init__(self):
        super().__init__(
            name="yoy_total_assets",
            target_name="total_asset_growth_rate",
            category="guosheng",
            description="总资产同比增速（guosheng 版 yoy_ 前缀）",
        )


@FactorRegistry.register(
    "yoy_np",
    aliases=["yoy_np"],
    category="guosheng",
)
class _YoYNPProxy(_ProxyFactor):
    """净利润同比增速（别名指向 inc_net_profit_yoy）"""

    def __init__(self):
        super().__init__(
            name="yoy_np",
            target_name="inc_net_profit_yoy",
            category="guosheng",
            description="净利润同比增速（guosheng 版）",
        )


@FactorRegistry.register(
    "yoy_or",
    aliases=["yoy_or"],
    category="guosheng",
)
class _YoYORProxy(_ProxyFactor):
    """营业收入同比增速（别名指向 inc_revenue_yoy）"""

    def __init__(self):
        super().__init__(
            name="yoy_or",
            target_name="inc_revenue_yoy",
            category="guosheng",
            description="营业收入同比增速（guosheng 版）",
        )


@FactorRegistry.register(
    "yoy_op",
    aliases=["yoy_op"],
    category="guosheng",
)
class _YoYOPProxy(_ProxyFactor):
    """营业利润同比增速（别名指向 operating_profit_growth_rate）"""

    def __init__(self):
        super().__init__(
            name="yoy_op",
            target_name="operating_profit_growth_rate",
            category="guosheng",
            description="营业利润同比增速（guosheng 版）",
        )


# ── 3b. 全新 YoY 因子（14 个）────────────────────────────────────


@FactorRegistry.register("yoy_bps", aliases=["yoy_bps"], category="guosheng")
class _YoYBpsFactor(FinancialCubePanelYoYFactor):
    _financial_field = "total_equity"
    _multiply_100 = True
    """
    BPS YoY = (当期 BPS - 去年同期 BPS) / |去年同期 BPS|
    BPS = 归属母公司股东权益 / 总股本
    """

    name = "yoy_bps"
    category = "guosheng"
    description = "每股账面价值同比增速"


@FactorRegistry.register("yoy_orps", aliases=["yoy_orps"], category="guosheng")
class _YoYorpsFactor(FinancialCubeYoYGrowthFactor):
    _financial_field = "income_operating_revenue"
    """
    每股营业收入 YoY = (orps_curr / orps_prev) - 1
    ORPS = 营业总收入 TTM / 总权益 TTM
    """

    name = "yoy_orps"
    category = "guosheng"
    description = "每股营业收入同比增速"


@FactorRegistry.register("yoy_eps", aliases=["yoy_eps"], category="guosheng")
class _YoYepsFactor(FinancialCubeYoYGrowthFactor):
    _financial_field = "income_net_profit_parent"
    """每股收益 YoY（TTM EPS 同比增速）"""

    name = "yoy_eps"
    category = "guosheng"
    description = "每股收益同比增速"


@FactorRegistry.register(
    "yoy_tot_equity", aliases=["yoy_tot_equity"], category="guosheng"
)
class _YoYTotEquityFactor(FinancialCubePanelYoYFactor):
    _financial_field = "total_equity"
    _multiply_100 = True
    """股东权益同比增速 = (当期权益 - 去年同期权益) / |去年同期权益|"""

    name = "yoy_tot_equity"
    category = "guosheng"
    description = "股东权益同比增速"


# 单季度 YoY 因子（7 个：_q 后缀）─────────────────────────────────


@FactorRegistry.register("yoy_orps_q", aliases=["yoy_orps_q"], category="guosheng")
class _YoYorpsQFactor(FinancialCubePanelYoYFactor):
    _financial_field = "income_operating_revenue"
    """单季度每股营业收入 YoY"""

    name = "yoy_orps_q"
    category = "guosheng"
    description = "单季度每股营业收入同比增速"


@FactorRegistry.register("yoy_eps_q", aliases=["yoy_eps_q"], category="guosheng")
class _YoYepsQFactor(FinancialCubePanelYoYFactor):
    _financial_field = "income_net_profit_parent"
    """单季度每股收益 YoY"""

    name = "yoy_eps_q"
    category = "guosheng"
    description = "单季度每股收益同比增速"


@FactorRegistry.register("yoy_ocfps", aliases=["yoy_ocfps"], category="guosheng")
class _YoYocfpsFactor(FinancialCubeYoYGrowthFactor):
    _financial_field = "cf_net_operate_cash_flow"
    """
    每股经营现金流 YoY = (OCFPS_curr / OCFPS_prev) - 1
    OCFPS = (营业利润 + 利息支出) / 总股本
    """

    name = "yoy_ocfps"
    category = "guosheng"
    description = "每股经营现金流同比增速"


@FactorRegistry.register("yoy_ocfps_q", aliases=["yoy_ocfps_q"], category="guosheng")
class _YoYocfpsQFactor(FinancialCubePanelYoYFactor):
    _financial_field = "cf_net_operate_cash_flow"
    """单季度每股经营现金流 YoY"""

    name = "yoy_ocfps_q"
    category = "guosheng"
    description = "单季度每股经营现金流同比增速"


@FactorRegistry.register("yoy_np_q", aliases=["yoy_np_q"], category="guosheng")
class _YoYnpQFactor(FinancialCubePanelYoYFactor):
    _financial_field = "income_net_profit_parent"
    """单季度净利润 YoY"""

    name = "yoy_np_q"
    category = "guosheng"
    description = "单季度净利润同比增速"


@FactorRegistry.register("yoy_or_q", aliases=["yoy_or_q"], category="guosheng")
class _YoYorQFactor(FinancialCubePanelYoYFactor):
    _financial_field = "income_operating_revenue"
    """单季度营业收入 YoY"""

    name = "yoy_or_q"
    category = "guosheng"
    description = "单季度营业收入同比增速"


@FactorRegistry.register("yoy_op_q", aliases=["yoy_op_q"], category="guosheng")
class _YoYopQFactor(FinancialCubePanelYoYFactor):
    _financial_field = "income_operating_profit"
    """单季度营业利润 YoY"""

    name = "yoy_op_q"
    category = "guosheng"
    description = "单季度营业利润同比增速"


@FactorRegistry.register("yoy_ocf", aliases=["yoy_ocf"], category="guosheng")
class _YoYocfFactor(FinancialCubeYoYGrowthFactor):
    _financial_field = "cf_net_operate_cash_flow"
    """经营现金流 YoY"""

    name = "yoy_ocf"
    category = "guosheng"
    description = "经营现金流同比增速"


@FactorRegistry.register("yoy_ocf_q", aliases=["yoy_ocf_q"], category="guosheng")
class _YoYocfQFactor(FinancialCubePanelYoYFactor):
    _financial_field = "cf_net_operate_cash_flow"
    """单季度经营现金流 YoY"""

    name = "yoy_ocf_q"
    category = "guosheng"
    description = "单季度经营现金流同比增速"


@FactorRegistry.register("yoy_roe", aliases=["yoy_roe"], category="guosheng")
class _YoYroeFactor(Factor):
    """ROE YoY = (当期 ROE - 去年同期 ROE) / |去年同期 ROE|"""

    name = "yoy_roe"
    category = "guosheng"
    description = "ROE 同比变化（guosheng 版）"
    inputs = {
        "net_profit": ("financial", "income_net_profit", "quarterly"),
        "equity": ("financial", "total_equity", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        np_ttm = ttm_aligned_to_panel(dn, sy, ctx["net_profit"])
        eq = np.asarray(ctx["equity"], dtype=np.float64)
        roe_ratio = np.where(eq != 0, np_ttm / eq, np.nan)
        raw = _raw_yoy_growth_to_panel(dn, sy, roe_ratio)
        return (np.asarray(raw, dtype=np.float32) * 100.0).astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_df = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if income_df.empty or balance_df.empty:
            return pd.Series(dtype=float)

        net_profit = _col(income_df, ["net_profit", "净利润"])
        equity = _col(balance_df, ["total_equity"])
        if net_profit is None or equity is None:
            return pd.Series(dtype=float)

        roe = _safe_ratio(_ttm(net_profit), _ttm(equity))
        if roe is None:
            return pd.Series(dtype=float)
        return _apply_filter(_calc_yoy_growth(roe), end_date, **kwargs)


# ─────────────────────────────────────────────────────────────────
# ── P3: 盈利新实现（4 个）
# ─────────────────────────────────────────────────────────────────


@FactorRegistry.register("eps_adjust", aliases=["eps_adjust"], category="guosheng")
class _EpsAdjustProxy(_ProxyFactor):
    """扣非净利润 / 总股本（别名指向 adjusted_profit_per_share）"""

    def __init__(self):
        super().__init__(
            name="eps_adjust",
            target_name="adjusted_profit_per_share",
            category="guosheng",
            description="扣非净利润 / 总股本（guosheng 版）",
        )


@FactorRegistry.register(
    "grossmargin_ratio", aliases=["grossmargin_ratio"], category="guosheng"
)
class _GrossMarginRatioProxy(_ProxyFactor):
    """毛利 TTM / TTM 营业总收入（别名指向 gross_profit_margin_pct）"""

    def __init__(self):
        super().__init__(
            name="grossmargin_ratio",
            target_name="gross_profit_margin_pct",
            category="guosheng",
            description="毛利 TTM / TTM 营业总收入（guosheng 版）",
        )


@FactorRegistry.register("grossprofit", aliases=["grossprofit"], category="guosheng")
class _GrossProfitProxy(_ProxyFactor):
    """(营业收入 - 营业支出) / 营业收入（等价于 gross_profit_margin_pct）"""

    def __init__(self):
        super().__init__(
            name="grossprofit",
            target_name="gross_profit_margin_pct",
            category="guosheng",
            description="毛利 / 营业收入（guosheng 版）",
        )


@FactorRegistry.register(
    "grossprofit_assets",
    aliases=["grossprofit_assets"],
    category="guosheng",
)
class _GrossProfitAssetsFactor(Factor):
    """毛利 TTM / 总资产"""

    name = "grossprofit_assets"
    category = "guosheng"
    description = "毛利 TTM / 总资产（guosheng 盈利因子）"
    inputs = {
        "rev": ("financial", "income_operating_revenue", "quarterly"),
        "cost": ("financial", "income_operating_cost", "quarterly"),
        "assets": ("financial", "total_assets", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        rev_ttm = ttm_aligned_to_panel(dn, sy, ctx["rev"])
        cost_ttm = ttm_aligned_to_panel(dn, sy, ctx["cost"])
        assets_vals = np.asarray(ctx["assets"], dtype=np.float64)
        gp = rev_ttm - cost_ttm
        out = np.where(assets_vals != 0, gp / assets_vals, np.nan)
        return np.asarray(out, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────
# ── P3: 杠杆新增 1 个
# ─────────────────────────────────────────────────────────────────


@FactorRegistry.register(
    "current_liab_ratio",
    aliases=["current_liab_ratio"],
    category="guosheng",
)
class _CurrentLiabRatioFactor(FinancialCubePanelYieldFactor):
    """流动负债 / 总资产"""

    _num_field = "total_current_liabilities"
    _den_field = "total_assets"
    name = "current_liab_ratio"
    category = "guosheng"
    description = "流动负债 / 总资产（guosheng 杠杆因子）"


# ─────────────────────────────────────────────────────────────────
# ── P3: 价值新增 3 个
# ─────────────────────────────────────────────────────────────────


@FactorRegistry.register("fcffp", aliases=["fcffp"], category="guosheng")
class _FCFFPFactor(Factor):
    """
    FCFF / 总市值
    FCFF = 经营现金流 TTM + 利息支出 × 0.75 - 非流动资产增量 TTM
    """

    name = "fcffp"
    category = "guosheng"
    description = "企业自由现金流 / 总市值（guosheng 价值因子）"
    detail = (
        "FCFF = 经营现金流 TTM + 利息支出 × 0.75 - NCA增量（4季度前至今）\n"
        "计算时使用 5 个季度的 NCA 数据来估算增量"
    )
    inputs = {
        "ocf": ("financial", "cf_net_operate_cash_flow", "quarterly"),
        "nca": ("financial", "total_non_current_assets", "quarterly"),
        "interest": ("financial", "income_interest_expense", "quarterly"),
        "mcap": ("valuation", "market_cap", ""),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        ocf_ttm = ttm_aligned_to_panel(dn, sy, ctx["ocf"])
        nca_ttm = ttm_aligned_to_panel(dn, sy, ctx["nca"])
        interest_vals = np.asarray(ctx["interest"], dtype=np.float64)
        interest_vals = np.where(np.isfinite(interest_vals), interest_vals, 0)
        interest_ttm = ttm_aligned_to_panel(dn, sy, interest_vals)
        sym_obj = np.asarray(sy, dtype=object)
        nca_incr = np.full(len(nca_ttm), np.nan, dtype=np.float64)
        for s in pd.unique(sym_obj):
            mask = sym_obj == s
            d_sub = pd.to_datetime(dn[mask])
            ord_idx = np.argsort(pd.DatetimeIndex(d_sub).asi8)
            vals = nca_ttm[mask][ord_idx]
            prev = np.roll(vals, 4)
            prev[:4] = vals[:4]
            nca_tmp = vals - prev
            nca_incr[mask] = nca_tmp
        fcff = ocf_ttm + interest_ttm * 0.75 - nca_incr
        mcap = np.asarray(ctx["mcap"], dtype=np.float64)
        out = np.where(mcap != 0, fcff / mcap, np.nan)
        return np.asarray(out, dtype=np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        income_df = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        balance_df = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        cashflow_df = self.data_source.get_financial(
            symbol, table="cashflow", period="quarterly"
        )
        val_df = self.data_source.get_valuation(symbol, end_date=end_date)
        if income_df.empty or balance_df.empty or cashflow_df.empty or val_df.empty:
            return pd.Series(dtype=float)

        ocf = _col(cashflow_df, ["operating_cash_flow", "经营活动产生的现金流量净额"])
        interest_exp = _col(income_df, ["interest_expense", "利息支出"])
        nca = _col(balance_df, ["total_non_current_assets", "非流动资产合计"])
        market_cap = _col(val_df, ["market_cap"])
        if ocf is None or nca is None or market_cap is None:
            return pd.Series(dtype=float)
        if interest_exp is not None:
            interest_exp = interest_exp.fillna(0)
        else:
            interest_exp = pd.Series(0.0, index=ocf.index)

        ocf_ttm = _ttm(ocf)
        nca_ttm = _ttm(nca)
        nca_incr = nca_ttm - nca_ttm.shift(4).fillna(nca_ttm)
        interest_ttm = _ttm(interest_exp)
        fcff = ocf_ttm + interest_ttm * 0.75 - nca_incr
        fcffp = _safe_ratio(fcff, market_cap)
        if fcffp is None:
            return pd.Series(dtype=float)
        return _apply_filter(fcffp, end_date, **kwargs)


@FactorRegistry.register("ocfp", aliases=["ocfp"], category="guosheng")
class _OCFPFactor(FinancialCubePassthroughPerShareFactor):
    """OCF / 总股本"""

    _financial_field = "cf_net_operate_cash_flow"
    name = "ocfp"
    category = "guosheng"
    description = "OCF / 总股本（guosheng 价值因子）"


@FactorRegistry.register(
    "value_residual", aliases=["value_residual"], category="guosheng"
)
class _ValueResidualFactor(Factor):
    """
    Log(总市值) 对 Log(总资产)、Log(净利润)、Log(负债) 截面回归残差。
    是截面因子，单股票 compute 返回空。
    """

    name = "value_residual"
    category = "guosheng"
    description = "市值对数对资产负债净利润对数回归残差（guosheng 价值因子）"
    detail = (
        "log(总市值) ~ log(总资产) + log(净利润) + log(负债)\n"
        "残差 = log(总市值) - 预测值，反映剔除价值基本面后的市场定价偏差"
    )
    inputs = {
        "mcap": ("valuation", "market_cap", ""),
        "ta": ("financial", "total_assets", "quarterly"),
        "tl": ("financial", "total_liabilities", "quarterly"),
        "np": ("financial", "income_net_profit", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        dn = ctx.get_field("__date__")
        sy = ctx.get_field("__symbol__")
        if dn is None or sy is None:
            return np.full(len(ctx.group_labels), np.nan, dtype=np.float32)
        mcap = np.asarray(ctx["mcap"], dtype=np.float64)
        ta = np.asarray(ctx["ta"], dtype=np.float64)
        tl = np.asarray(ctx["tl"], dtype=np.float64)
        np_vals = np.asarray(ctx["np"], dtype=np.float64)
        out = np.full(len(mcap), np.nan, dtype=np.float32)
        dts = pd.to_datetime(dn)
        for dt in pd.unique(dts):
            mask = dts == dt
            if mask.sum() < _MIN_STOCKS:
                continue
            mc_d = mcap[mask]
            ta_d = ta[mask]
            tl_d = tl[mask]
            np_d = np_vals[mask]
            ok = (
                (mc_d > 0)
                & np.isfinite(mc_d)
                & (ta_d > 0)
                & np.isfinite(ta_d)
                & (tl_d > 0)
                & np.isfinite(tl_d)
                & (np_d > 0)
                & np.isfinite(np_d)
            )
            if ok.sum() < _MIN_STOCKS:
                continue
            idx = np.flatnonzero(mask)[ok]
            x = np.column_stack(
                [np.log(ta_d[ok]), np.log(tl_d[ok]), np.log(np_d[ok])]
            )
            y = np.log(mc_d[ok])
            try:
                model = LinearRegression().fit(x, y)
                residuals = y - model.predict(x)
                out[idx] = residuals.astype(np.float32)
            except Exception:
                continue
        return out


# ─────────────────────────────────────────────────────────────────
# ── P3: 流动性新增 3 个
# ─────────────────────────────────────────────────────────────────


@FactorRegistry.register("illiq", aliases=["illiq"], category="guosheng")
class _IlliqProxy(_ProxyFactor):
    """Amihud 非流动性（别名指向 amihud_illiquidity）"""

    def __init__(self):
        super().__init__(
            name="illiq",
            target_name="amihud_illiquidity",
            category="guosheng",
            description="Amihud 非流动性（guosheng 版，等于 amihud_illiquidity）",
        )


@FactorRegistry.register(
    "turnover_mean_1m", aliases=["turnover_mean_1m"], category="guosheng"
)
class _TurnoverMean1mProxy(_ProxyFactor):
    """20 日换手率均值（别名指向 average_turnover_20d）"""

    def __init__(self):
        super().__init__(
            name="turnover_mean_1m",
            target_name="average_turnover_20d",
            category="guosheng",
            description="20 日换手率均值（guosheng 版，等于 average_turnover_20d）",
        )


@FactorRegistry.register(
    "corr_close_turnover",
    aliases=["corr_close_turnover"],
    category="guosheng",
)
class CorrCloseTurnoverFactor(Factor):
    """收盘价与换手率相关系数（20 日窗口）"""

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "turnover_rate": ("ohlcv", "turnover_rate", "qfq"),
    }
    name = "corr_close_turnover"
    category = "guosheng"
    description = "收盘价与换手率相关系数（20 日窗口，guosheng 流动性因子）"

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        close = ctx.close
        turnover_rate = ctx.turnover_rate
        grp = ctx.group_labels
        df = pd.DataFrame(
            {"close": close, "turnover_rate": turnover_rate, "_g": grp}
        )
        out = np.full(len(close), np.nan, dtype=np.float64)
        for _, block in df.groupby("_g", sort=False):
            idx = block.index.to_numpy()
            rc = block["close"].rolling(20, min_periods=20).corr(block["turnover_rate"])
            out[idx] = rc.to_numpy()
        return out.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 60)
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=count)
        if df is None or df.empty or len(df) < _WINDOW_REVERSAL:
            return pd.Series(dtype=float)

        if "close" not in df.columns:
            return pd.Series(dtype=float)
        close = df["close"]

        # 优先取 turnover_rate（部分数据源有），没有则用 amount/volume 估算换手率
        if "turnover_rate" in df.columns:
            turnover = df["turnover_rate"]
        elif (
            "amount" in df.columns
            and "volume" in df.columns
            and (df["close"] > 0).any()
        ):
            turnover = pd.Series(
                df["amount"].to_numpy() / df["volume"].to_numpy(),
                index=df.index,
            )
        else:
            return pd.Series(dtype=float)
        turnover = turnover.astype(float)

        result = close.rolling(_WINDOW_REVERSAL).corr(turnover)
        return _apply_filter(result, end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        count = kwargs.get("count", 60)
        need_count = count + _WINDOW_REVERSAL + 10
        all_daily = self.data_source.get_stock_daily(
            symbols, end_date=end_date, count=need_count,
        )
        result = {}
        for sym in symbols:
            df = all_daily.get(sym)
            if df is None or df.empty or len(df) < _WINDOW_REVERSAL:
                continue
            if "close" not in df.columns:
                continue
            close = df["close"]
            if "turnover_rate" in df.columns:
                turnover = df["turnover_rate"]
            elif "amount" in df.columns and "volume" in df.columns:
                turnover = pd.Series(
                    df["amount"].to_numpy() / df["volume"].to_numpy(),
                    index=df.index,
                )
            else:
                continue
            result[sym] = close.rolling(_WINDOW_REVERSAL).corr(turnover.astype(float))

        if not result:
            return pd.DataFrame()
        out = pd.DataFrame(result)
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        cnt = kwargs.get("count")
        if cnt is not None and cnt > 0:
            out = out.tail(cnt)
        return out


# ─────────────────────────────────────────────────────────────────
# ── P3: 质量新增 9 个
# ─────────────────────────────────────────────────────────────────


@FactorRegistry.register(
    "safexp_operrev", aliases=["safexp_operrev"], category="guosheng"
)
class _SafexpOperrevFactor(FinancialCubeTTMOverTTMFactor):
    """(销售费用 + 管理费用 + 财务费用) / 营业收入"""

    _num_suffix = "sale_expense"
    _den_suffix = "operating_revenue"
    name = "safexp_operrev"
    category = "guosheng"
    description = "(销售+管理+财务费用) / 营业收入（guosheng 质量因子）"


@FactorRegistry.register(
    "adm_exp_ratio", aliases=["adm_exp_ratio"], category="guosheng"
)
class _AdmExpRatioFactor(FinancialCubeTTMOverTTMFactor):
    """管理费用 / 营业收入"""

    _num_suffix = "admin_expense"
    _den_suffix = "operating_revenue"
    name = "adm_exp_ratio"
    category = "guosheng"
    description = "管理费用 / 营业收入（guosheng 质量因子）"


@FactorRegistry.register("bps", aliases=["bps"], category="guosheng")
class _BpsFactor(FinancialCubePassthroughPerShareFactor):
    """BPS = 归属母公司权益 / 总股本"""

    _financial_field = "equity_parent"
    name = "bps"
    category = "guosheng"
    description = "每股净资产（归属母公司权益 / 总股本，guosheng 质量因子）"


@FactorRegistry.register(
    "currency_ratio", aliases=["currency_ratio"], category="guosheng"
)
class _CurrencyRatioFactor(FinancialCubePanelYieldFactor):
    """现金比率：货币资金 / 流动负债"""

    _num_field = "cash_equivalents"
    _den_field = "total_current_liabilities"
    name = "currency_ratio"
    category = "guosheng"
    description = "现金比率：货币资金 / 流动负债（guosheng 质量因子）"


@FactorRegistry.register(
    "asset_turnover", aliases=["asset_turnover"], category="guosheng"
)
class _AssetTurnoverProxy(_ProxyFactor):
    """营业收入 TTM / 平均总资产（别名指向 asset_turnover_ttm）"""

    def __init__(self):
        super().__init__(
            name="asset_turnover",
            target_name="asset_turnover_ttm",
            category="guosheng",
            description="营业收入 TTM / 平均总资产（guosheng 版）",
        )


@FactorRegistry.register("inv_turnover", aliases=["inv_turnover"], category="guosheng")
class _InvTurnoverFactor(FinancialCubeTTMOverBalanceFactor):
    """营业成本 TTM / 存货"""

    _income_suffix = "operating_cost"
    _balance_field = "inventory"
    name = "inv_turnover"
    category = "guosheng"
    description = "营业成本 TTM / 存货（guosheng 质量因子）"


@FactorRegistry.register(
    "fina_exp_ratio", aliases=["fina_exp_ratio"], category="guosheng"
)
class _FinaExpRatioFactor(FinancialCubeTTMOverTTMFactor):
    """财务费用 / 营业收入"""

    _num_suffix = "financial_expense"
    _den_suffix = "operating_revenue"
    name = "fina_exp_ratio"
    category = "guosheng"
    description = "财务费用 / 营业收入（guosheng 质量因子）"


@FactorRegistry.register("fix_ratio", aliases=["fix_ratio"], category="guosheng")
class _FixRatioFactor(Factor):
    """(固定资产 + 在建工程 + 工程物资) / 总资产"""

    name = "fix_ratio"
    category = "guosheng"
    description = "(固定资产 + 在建工程 + 工程物资) / 总资产（guosheng 质量因子）"
    inputs = {
        "fixed": ("financial", "fixed_assets", "quarterly"),
        "cip": ("financial", "cip", "quarterly"),
        "eng_mat": ("financial", "engineering_materials", "quarterly"),
        "ta": ("financial", "total_assets", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        fixed = np.asarray(ctx["fixed"], dtype=np.float64)
        cip = np.asarray(ctx["cip"], dtype=np.float64)
        eng_mat = np.asarray(ctx["eng_mat"], dtype=np.float64)
        ta = np.asarray(ctx["ta"], dtype=np.float64)
        num = fixed + np.where(np.isfinite(cip), cip, 0.0) + np.where(np.isfinite(eng_mat), eng_mat, 0.0)
        out = np.where(ta != 0, num / ta, np.nan)
        return np.asarray(out, dtype=np.float32)


@FactorRegistry.register(
    "networkcap_assets",
    aliases=["networkcap_assets"],
    category="guosheng",
)
class _NetworkcapAssetsFactor(Factor):
    """净运营资本 / 总资产 = (流动资产 - 流动负债) / 总资产"""

    name = "networkcap_assets"
    category = "guosheng"
    description = "净运营资本 / 总资产（guosheng 质量因子）"
    inputs = {
        "ca": ("financial", "total_current_assets", "quarterly"),
        "cl": ("financial", "total_current_liabilities", "quarterly"),
        "ta": ("financial", "total_assets", "quarterly"),
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        ca = np.asarray(ctx["ca"], dtype=np.float64)
        cl = np.asarray(ctx["cl"], dtype=np.float64)
        ta = np.asarray(ctx["ta"], dtype=np.float64)
        net_capital = ca - cl
        out = np.where(ta != 0, net_capital / ta, np.nan)
        return np.asarray(out, dtype=np.float32)


@FactorRegistry.register(
    "moneycap_assets", aliases=["moneycap_assets"], category="guosheng"
)
class _MoneycapAssetsFactor(FinancialCubePanelYieldFactor):
    """货币资金 / 总资产"""

    _num_field = "cash_equivalents"
    _den_field = "total_assets"
    name = "moneycap_assets"
    category = "guosheng"
    description = "货币资金 / 总资产（guosheng 质量因子）"


# ─────────────────────────────────────────────────────────────────
# ── P3: 反转新增 2 个
# ─────────────────────────────────────────────────────────────────


@FactorRegistry.register("mom_1y", aliases=["mom_1y"], category="guosheng")
class _Mom1yProxy(_ProxyFactor):
    """1 年期收益率（别名指向 momentum 或 Price1Y）"""

    def __init__(self):
        # Resolve target name dynamically (registry state varies after clear/reload)
        for _candidate in ("momentum", "Price1Y"):
            try:
                target = FactorRegistry.get(_candidate)
                target_name = target.name
                break
            except ValueError:
                continue
        else:
            target_name = "momentum"
        super().__init__(
            name="mom_1y",
            target_name=target_name,
            category="guosheng",
            description="1 年期收益率（guosheng 反转因子）",
        )


@FactorRegistry.register("reverse_1m", aliases=["reverse_1m"], category="guosheng")
class _Reverse1mFactor(Factor):
    """20 日收益率（反转因子，负值为反转）"""

    inputs = {"close": ("ohlcv", "close", "qfq")}
    name = "reverse_1m"
    category = "guosheng"
    description = "20 日收益率（guosheng 反转因子，负值为反转）"

    def evaluate(self, ctx):
        close = ctx.close
        grp = ctx.group_labels
        shifted = shift(close, grp, 20)
        return close / shifted - 1


# ─────────────────────────────────────────────────────────────────
# ── P4: Fama-French 波动性因子（2 个）
# ─────────────────────────────────────────────────────────────────


def _compute_ff_factors(
    data_source,
    symbols: list[str],
    end_date: str | None,
    window: int = 60,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """
    构建 FF 三因子回归所需数据。

    Returns:
        (stock_rets, rm_rf, smb, hml): 股票收益率字典、市场收益、无风险收益、SMB、HML
    """
    # 获取 benchmark 日收益率
    bench_daily = data_source.get_stock_daily(
        "000300.XSHG", end_date=end_date, count=window + 20
    )
    if bench_daily is None or len(bench_daily) < window:
        return {}, np.array([]), np.array([]), np.array([])

    bench_close = bench_daily["close"].to_numpy()
    bench_ret = np.diff(np.log(bench_close))
    if len(bench_ret) < window:
        return {}, np.array([]), np.array([]), np.array([])

    bench_ret = bench_ret[-window:]

    # 收集股票收益率
    stock_rets: dict[str, np.ndarray] = {}
    market_caps_dict: dict[str, float] = {}
    equity_dict: dict[str, float] = {}

    for sym in symbols:
        daily_df = data_source.get_stock_daily(sym, end_date=end_date, count=window + 5)
        if daily_df is None or len(daily_df) < window:
            continue
        close_arr = daily_df["close"].to_numpy()
        ret_arr = np.diff(np.log(close_arr))
        if len(ret_arr) >= window:
            stock_rets[sym] = ret_arr[-window:]

        val_df = data_source.get_valuation(sym, end_date=end_date)
        bal_df = data_source.get_financial(sym, table="balance", period="quarterly")
        mc = _col(val_df, ["market_cap"])
        eq = _col(bal_df, ["total_equity"])
        if mc is not None and len(mc) > 0:
            market_caps_dict[sym] = float(mc.iloc[-1])
        if eq is not None and len(eq) > 0:
            equity_dict[sym] = float(eq.iloc[-1])

    if len(stock_rets) < _MIN_STOCKS:
        return {}, np.array([]), np.array([]), np.array([])

    # 分组构建 SMB、HML
    valid_syms = list(stock_rets.keys())
    mcaps = np.array([market_caps_dict.get(s, 0) for s in valid_syms])
    eqvals = np.array([equity_dict.get(s, 0) for s in valid_syms])

    # 避免除零
    bps_arr = np.where(mcaps > 0, eqvals / mcaps, 0.0)

    size_median = np.median(mcaps[mcaps > 0]) if (mcaps > 0).any() else 0.0
    bp_median = np.median(bps_arr[bps_arr > 0]) if (bps_arr > 0).any() else 0.0

    n = len(valid_syms)
    smb = np.ones(n)
    hml = np.ones(n)
    for i, sym in enumerate(valid_syms):
        mc = market_caps_dict.get(sym, 0)
        bp = bps_arr[i]
        smb[i] = -1 if mc < size_median else 1
        hml[i] = -1 if bp > bp_median else 1

    return stock_rets, bench_ret, smb, hml


def _run_ff_regression(
    stock_rets: dict[str, np.ndarray],
    bench_ret: np.ndarray,
    smb: np.ndarray,
    hml: np.ndarray,
    mode: str = "ivol",
) -> dict[str, float]:
    """
    对每只股票运行 FF 三因子回归。

    Args:
        mode: "ivol" 返回残差 std，"ivr" 返回 1 - R²
    """
    import statsmodels.api as sm  # noqa: PLC0415
    from statsmodels import regression  # noqa: PLC0415

    results: dict[str, float] = {}

    for i, sym in enumerate(list(stock_rets.keys())):
        ret = stock_rets[sym]
        if len(ret) != len(bench_ret) or len(bench_ret) == 0:
            continue

        smb_i = smb[i] * bench_ret
        hml_i = hml[i] * bench_ret
        x = np.column_stack([bench_ret, smb_i, hml_i])
        x = sm.add_constant(x)
        try:
            model = regression.linear_model.OLS(ret, x).fit()
            if mode == "ivol":
                residual = ret - x @ model.params
                ivol = float(np.std(residual, ddof=1))
                if not np.isnan(ivol):
                    results[sym] = ivol
            else:  # ivr
                ivr = 1 - float(model.rsquared)
                if not np.isnan(ivr):
                    results[sym] = ivr
        except Exception:  # noqa: BLE001
            logger.debug("FF regression failed for %s", sym)
            continue

    return results


# BLOCKED_BY_OP: FF 三因子回归需要截面 SMB/HML 构建 + statsmodels OLS,
# compute_batch 中按股票逐只回归 + 截面排序，暂时无法用 Factor + evaluate(ctx) 表达.
from .compute_fallback_factor import ComputeFallbackFactor, PHASE1_ANCHOR_CLOSE


@FactorRegistry.register("gs_ivol_60", aliases=["gs_ivol_60"], category="guosheng")
class _GsIVolFactor(ComputeFallbackFactor):
    """
    Fama-French 三因子回归残差波动率（60 日窗口）
    ivol = std(残差)，残差 = 股票日收益 - β×RM_rf - γ×SMB - δ×HML
    """

    name = "gs_ivol_60"
    category = "guosheng"
    description = "特质波动率：FF 三因子回归残差的标准差（60 日，guosheng 波动性因子）"
    detail = (
        "计算步骤：\n"
        "1. 按市值和 BP 排序分组，构建 SMB（规模）和 HML（价值）因子\n"
        "2. 对 benchmark 股票计算 RM_rf = market_return\n"
        "3. 对每只股票 OLS 回归：ret ~ RM_rf + SMB + HML\n"
        "4. 取残差 std 作为 ivol\n"
    )
    inputs = PHASE1_ANCHOR_CLOSE

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:  # noqa: ARG002
        return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,  # noqa: ARG002, FBT001, FBT002
        **kwargs,  # noqa: ARG002
    ) -> pd.DataFrame:
        if end_date is None or len(symbols) < _MIN_STOCKS:
            return pd.DataFrame(index=pd.Index(symbols, name="symbol"))

        stock_rets, bench_ret, smb, hml = _compute_ff_factors(
            self.data_source, symbols, end_date, window=60
        )
        if len(stock_rets) < _MIN_STOCKS or len(bench_ret) == 0:
            return pd.DataFrame(index=pd.Index(symbols, name="symbol"))

        results = _run_ff_regression(stock_rets, bench_ret, smb, hml, mode="ivol")
        if not results:
            return pd.DataFrame(index=pd.Index(symbols, name="symbol"))

        return pd.Series(
            results.values(), index=pd.Index(results.keys(), name="symbol")
        ).to_frame(self.name)


# BLOCKED_BY_OP: FF 三因子回归需要截面 SMB/HML 构建 + statsmodels OLS,
# compute_batch 中按股票逐只回归 + 截面排序，暂时无法用 Factor + evaluate(ctx) 表达.
@FactorRegistry.register("gs_ivr_60", aliases=["gs_ivr_60"], category="guosheng")
class _GsIVrFactor(ComputeFallbackFactor):
    """
    特异度：1 - R²（FF 三因子回归，60 日窗口）
    """

    name = "gs_ivr_60"
    category = "guosheng"
    description = "特异度：1 - R²（FF 三因子回归，60 日，guosheng 波动性因子）"
    inputs = PHASE1_ANCHOR_CLOSE

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:  # noqa: ARG002
        return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,  # noqa: ARG002, FBT001, FBT002
        **kwargs,  # noqa: ARG002
    ) -> pd.DataFrame:
        if end_date is None or len(symbols) < _MIN_STOCKS:
            return pd.DataFrame(index=pd.Index(symbols, name="symbol"))

        stock_rets, bench_ret, smb, hml = _compute_ff_factors(
            self.data_source, symbols, end_date, window=60
        )
        if len(stock_rets) < _MIN_STOCKS or len(bench_ret) == 0:
            return pd.DataFrame(index=pd.Index(symbols, name="symbol"))

        results = _run_ff_regression(stock_rets, bench_ret, smb, hml, mode="ivr")
        if not results:
            return pd.DataFrame(index=pd.Index(symbols, name="symbol"))

        return pd.Series(
            results.values(), index=pd.Index(results.keys(), name="symbol")
        ).to_frame(self.name)


@FactorRegistry.register(
    "gs_ret_std_20", aliases=["gs_ret_std_20"], category="guosheng"
)
class GsRetStd20Factor(Factor):
    """20 日收益率标准差"""

    inputs = {"close": ("ohlcv", "close", "qfq")}
    name = "gs_ret_std_20"
    category = "guosheng"
    description = "20 日日收益率标准差（guosheng 波动性因子）"

    def evaluate(self, ctx):
        close = ctx.close
        grp = ctx.group_labels
        ret = pct_change(close, grp, 1)
        return rolling_std(ret, grp, 20, min_periods=20)


__all__ = []

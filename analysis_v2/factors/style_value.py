"""
估值因子模块

实现：
- market_cap                总市值
- circulating_market_cap    流通市值
- pe_ratio                  市盈率
- pb_ratio                  市净率
- ps_ratio                  市销率
- pcf_ratio                 市现率
- turnover_ratio            换手率
- capitalization            总股本
- circulating_cap           流通股本
- natural_log_of_market_cap 市值对数
- cube_of_size              规模立方（正交化：residuals(z^3~z)，z=zscore(ln(market_cap))）

数据通过 Factor inputs + evaluate 获取。
"""

from __future__ import annotations

import numpy as np

from .base import Factor, FactorRegistry


@FactorRegistry.register("market_cap", aliases=["market_cap", "MCAP", "总市值"])
class MarketCapFactor(Factor):
    name = "market_cap"
    category = "valuation"
    description = "总市值（亿元）"
    detail = (
        "数据来源：从 self.data_source.get_valuation() 获取 market_cap 列\n"
        "构造/计算方法：\n1. 总市值 = 收盘价 × 总股本\n2. 流通市值 = 收盘价 × 流通股本\n3. 换手率 = 成交量 / 流通股本 × 100%"
        "\n经济含义：公司总市值 = 收盘价 × 总股本，反映公司整体规模\n"
        "符号处理/解读：正值，值越大公司规模越大，属于规模类因子\n"
        "缺失处理：缺失时通过 _clean_valuation_data 置为 NaN，空数据返回空 Series\n"
        "使用场景/局限：常用于市值分层、风格划分；受股价波动影响，且含非流通部分\n"
    )
    inputs = {"market_cap": ("valuation", "market_cap", "")}

    def evaluate(self, ctx):
        return np.asarray(ctx["market_cap"], dtype=np.float32)


@FactorRegistry.register(
    "circulating_market_cap", aliases=["circulating_market_cap", "CMCAP", "流通市值"]
)
class CirculatingMarketCapFactor(Factor):
    name = "circulating_market_cap"
    category = "valuation"
    description = "流通市值（亿元）"
    detail = (
        "数据来源：从 self.data_source.get_valuation() 获取 circulating_market_cap 列\n"
        "构造/计算方法：\n1. 总市值 = 收盘价 × 总股本\n2. 流通市值 = 收盘价 × 流通股本\n3. 换手率 = 成交量 / 流通股本 × 100%"
        "\n经济含义：流通市值 = 收盘价 × 流通股本，反映二级市场可交易部分的规模\n"
        "符号处理/解读：正值，值越大流通规模越大\n"
        "缺失处理：缺失时通过 _clean_valuation_data 置为 NaN，空数据返回空 Series\n"
        "使用场景/局限：比总市值更贴近实际可交易规模；流通市值数据更新频率依赖于估值数据披露\n"
    )
    inputs = {"val": ("valuation", "circulating_market_cap", "")}

    def evaluate(self, ctx):
        return np.asarray(ctx["val"], dtype=np.float32)


@FactorRegistry.register("pe_ratio", aliases=["pe_ratio", "PE", "市盈率"])
class PERatioFactor(Factor):
    name = "pe_ratio"
    category = "valuation"
    description = "市盈率"
    detail = (
        "数据来源：从 self.data_source.get_valuation() 获取 pe_ratio 列\n"
        "构造/计算方法：\n1. PE = 市价 / EPS = 收盘价 / 每股收益\n2. PB = 市价 / BPS = 总市值 / 账面净资产\n3. PS = 市价 / RevenuePerShare = 总市值 / 营业收入\n4. PCF = 市价 / CashFlowPerShare = 总市值 / 经营现金流\n注：均使用TTM数据计算分母"
        "\n经济含义：股价 / 每股收益，衡量投资者为每单位盈利支付的价格\n"
        "符号处理/解读：正值越高估，负值表示亏损；因子值本身可正可负\n"
        "缺失处理：缺失或异常值通过 _clean_valuation_data 置为 NaN，空数据返回空 Series\n"
        "使用场景/局限：经典估值指标，但盈利波动大或为负时失去参考意义；需结合行业和增长预期使用\n"
    )
    inputs = {"val": ("valuation", "pe_ratio", "")}

    def evaluate(self, ctx):
        return np.asarray(ctx["val"], dtype=np.float32)


@FactorRegistry.register("pb_ratio", aliases=["pb_ratio", "PB", "市净率"])
class PBRatioFactor(Factor):
    name = "pb_ratio"
    category = "valuation"
    description = "市净率"
    detail = (
        "数据来源：从 self.data_source.get_valuation() 获取 pb_ratio 列\n"
        "构造/计算方法：\n1. PE = 市价 / EPS = 收盘价 / 每股收益\n2. PB = 市价 / BPS = 总市值 / 账面净资产\n3. PS = 市价 / RevenuePerShare = 总市值 / 营业收入\n4. PCF = 市价 / CashFlowPerShare = 总市值 / 经营现金流\n注：均使用TTM数据计算分母"
        "\n经济含义：股价 / 每股净资产，衡量市场对公司净资产的定价倍数\n"
        "符号处理/解读：正值，PB < 1 表示折价（破净），PB > 1 表示溢价\n"
        "缺失处理：缺失或异常值通过 _clean_valuation_data 置为 NaN，空数据返回空 Series\n"
        "使用场景/局限：适用于重资产行业（银行、地产），轻资产或高科技行业参考价值有限\n"
    )
    inputs = {"val": ("valuation", "pb_ratio", "")}

    def evaluate(self, ctx):
        return np.asarray(ctx["val"], dtype=np.float32)


@FactorRegistry.register("ps_ratio", aliases=["ps_ratio", "PS", "市销率"])
class PSRatioFactor(Factor):
    name = "ps_ratio"
    category = "valuation"
    description = "市销率"
    detail = (
        "数据来源：从 self.data_source.get_valuation() 获取 ps_ratio 列\n"
        "构造/计算方法：\n1. PE = 市价 / EPS = 收盘价 / 每股收益\n2. PB = 市价 / BPS = 总市值 / 账面净资产\n3. PS = 市价 / RevenuePerShare = 总市值 / 营业收入\n4. PCF = 市价 / CashFlowPerShare = 总市值 / 经营现金流\n注：均使用TTM数据计算分母"
        "\n经济含义：股价 / 每股营业收入，衡量市场为每单位收入支付的价格\n"
        "符号处理/解读：正值，值越低估值越低；极少出现负值\n"
        "缺失处理：缺失或异常值通过 _clean_valuation_data 置为 NaN，空数据返回空 Series\n"
        "使用场景/局限：适用于盈利为负或波动大的公司（如成长股、周期股）；无法反映成本控制能力\n"
    )
    inputs = {"val": ("valuation", "ps_ratio", "")}

    def evaluate(self, ctx):
        return np.asarray(ctx["val"], dtype=np.float32)


@FactorRegistry.register("pcf_ratio", aliases=["pcf_ratio", "PCF", "市现率"])
class PCFRatioFactor(Factor):
    name = "pcf_ratio"
    category = "valuation"
    description = "市现率"
    detail = (
        "数据来源：从 self.data_source.get_valuation() 获取 pcf_ratio 列\n"
        "构造/计算方法：\n1. PE = 市价 / EPS = 收盘价 / 每股收益\n2. PB = 市价 / BPS = 总市值 / 账面净资产\n3. PS = 市价 / RevenuePerShare = 总市值 / 营业收入\n4. PCF = 市价 / CashFlowPerShare = 总市值 / 经营现金流\n注：均使用TTM数据计算分母"
        "\n经济含义：股价 / 每股经营性现金流，衡量市场为每单位现金流支付的价格\n"
        "符号处理/解读：正值，值越低估值越低；负值表示经营性现金流为负\n"
        "缺失处理：缺失或异常值通过 _clean_valuation_data 置为 NaN，空数据返回空 Series\n"
        "使用场景/局限：比 PE 更难被会计操纵，适用于现金流稳定的行业；但现金流波动大的公司参考价值有限\n"
    )
    inputs = {"val": ("valuation", "pcf_ratio", "")}

    def evaluate(self, ctx):
        return np.asarray(ctx["val"], dtype=np.float32)


@FactorRegistry.register(
    "turnover_ratio", aliases=["turnover_ratio", "turnover", "换手率"]
)
class TurnoverRatioFactor(Factor):
    name = "turnover_ratio"
    category = "valuation"
    description = "换手率（%）"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily() 获取 turnover_rate 列（前复权）\n"
        "构造/计算方法：\n1. 总市值 = 收盘价 × 总股本\n2. 流通市值 = 收盘价 × 流通股本\n3. 换手率 = 成交量 / 流通股本 × 100%"
        "\n经济含义：一定时间内股票转手买卖的频率，反映市场流动性和交投活跃度\n"
        "符号处理/解读：正值百分比，值越高流动性越好、交易越活跃\n"
        "缺失处理：缺失时返回空 float Series\n"
        "使用场景/局限：用于衡量流动性风险和市场情绪；极端高换手可能伴随操纵或过热\n"
    )
    inputs = {"val": ("ohlcv", "turnover_rate", "qfq")}

    def evaluate(self, ctx):
        return np.asarray(ctx["val"], dtype=np.float32)


@FactorRegistry.register("capitalization", aliases=["capitalization", "总股本"])
class CapitalizationFactor(Factor):
    name = "capitalization"
    category = "valuation"
    description = "总股本（亿股）"
    detail = (
        "数据来源：从 get_valuation() 获取 market_cap，从 get_stock_daily() 获取 close\n"
        "构造/计算方法：\n1. 总市值 = 收盘价 × 总股本\n2. 流通市值 = 收盘价 × 流通股本\n3. 换手率 = 成交量 / 流通股本 × 100%"
        "\n经济含义：公司发行的全部股份数量，含流通股和限售股\n"
        "符号处理/解读：正值，值越大股本规模越大\n"
        "缺失处理：缺失或异常值通过 _clean_valuation_data 置为 NaN，空数据返回空 Series\n"
        "使用场景/局限：用于计算市值和每股指标；总股本变动（增发、回购）会导致序列跳变\n"
    )
    inputs = {
        "mc": ("valuation", "market_cap", ""),
        "close": ("ohlcv", "close", "qfq"),
    }

    def evaluate(self, ctx):
        mc = np.asarray(ctx["mc"], dtype=np.float64)
        close = np.asarray(ctx["close"], dtype=np.float64)
        return np.where(close != 0, mc / close, np.nan).astype(np.float32)


@FactorRegistry.register("circulating_cap", aliases=["circulating_cap", "流通股本"])
class CirculatingCapFactor(Factor):
    name = "circulating_cap"
    category = "valuation"
    description = "流通股本（亿股）"
    detail = (
        "数据来源：从 get_valuation() 获取 circulating_market_cap，从 get_stock_daily() 获取 close\n"
        "构造/计算方法：\n1. 总市值 = 收盘价 × 总股本\n2. 流通市值 = 收盘价 × 流通股本\n3. 换手率 = 成交量 / 流通股本 × 100%"
        "\n经济含义：可以在二级市场自由交易的股份数量\n"
        "符号处理/解读：正值，值越大流通股本越多\n"
        "缺失处理：缺失或异常值通过 _clean_valuation_data 置为 NaN，空数据返回空 Series\n"
        "使用场景/局限：用于计算流通市值和流动性指标；解禁、增发等事件会导致序列跳变\n"
    )
    inputs = {
        "cmc": ("valuation", "circulating_market_cap", ""),
        "close": ("ohlcv", "close", "qfq"),
    }

    def evaluate(self, ctx):
        cmc = np.asarray(ctx["cmc"], dtype=np.float64)
        close = np.asarray(ctx["close"], dtype=np.float64)
        return np.where(close != 0, cmc / close, np.nan).astype(np.float32)


@FactorRegistry.register(
    "natural_log_of_market_cap",
    aliases=["natural_log_of_market_cap", "ln_market_cap", "市值对数"],
)
class NaturalLogOfMarketCapFactor(Factor):
    # TODO: 委托给 FactorRegistry.get("size")，无法直接使用 Mixin/Factor 迁移
    # 原实现通过 FactorRegistry.get("size").compute() 代理
    name = "natural_log_of_market_cap"
    category = "valuation"
    description = "市值对数 (size 因子的别名引用)"
    detail = (
        "数据来源：委托给 size 因子，由 FactorRegistry.get('size') 获取后调用其 compute\n"
        "构造/计算方法：ln(market_cap)，取总市值的自然对数\n"
        "经济含义：与 size 因子一致，即 ln(总市值)，常用于横截面回归中正交化处理\n"
        "符号处理/解读：正值，取对数后分布更接近正态，极端值影响减弱\n"
        "缺失处理：完全依赖 size 因子的缺失处理逻辑\n"
        "使用场景/局限：主要用于其他因子的正交化和标准化处理，不适合单独作为选股信号\n"
    )
    inputs = {"val": ("valuation", "market_cap", "")}

    def evaluate(self, ctx):
        mc = np.asarray(ctx["val"], dtype=np.float64)
        valid = mc > 0
        result = np.full_like(mc, np.nan, dtype=np.float32)
        result[valid] = np.log(mc[valid]).astype(np.float32)
        return result


@FactorRegistry.register("cube_of_size", aliases=["cube_of_size", "规模立方"])
class CubeOfSizeFactor(Factor):
    name = "cube_of_size"
    category = "valuation"
    description = "规模立方 (正交化：residuals(z^3~z)，z=zscore(ln(market_cap)))"
    detail = (
        "数据来源：从 self.data_source.get_valuation() 获取 market_cap 列\n"
        "构造/计算方法：ln(market_cap)³，横截面正交化 residuals(z³ ~ z)，其中 z = zscore(ln(market_cap))\n"
        "经济含义：ln(市值)³ 的非线性项，正交化后反映剔除 size 线性影响后的规模非线性特征\n"
        "符号处理/解读：原始立方值符号与 ln(market_cap) 一致；正交化后残差围绕零波动\n"
        "缺失处理：market_cap <= 0 或缺失时返回 NaN，空数据返回空 Series\n"
        "使用场景/局限：用于捕捉市值因子的非线性暴露，常用于 Barra 风格因子体系中的非线性规模因子\n"
    )
    inputs = {"val": ("valuation", "market_cap", "")}

    def evaluate(self, ctx):
        mc = np.asarray(ctx["val"], dtype=np.float64)
        valid = mc > 0
        result = np.full_like(mc, np.nan, dtype=np.float64)
        ln_mc = np.log(mc[valid])
        result[valid] = ln_mc**3
        # raw cube; cross-sectional orthogonalization is applied in
        # FactorComputer._compute_size_derived_factors()
        return result.astype(np.float32)


__all__ = [
    "CapitalizationFactor",
    "CirculatingCapFactor",
    "CirculatingMarketCapFactor",
    "CubeOfSizeFactor",
    "MarketCapFactor",
    "NaturalLogOfMarketCapFactor",
    "PBRatioFactor",
    "PCFRatioFactor",
    "PERatioFactor",
    "PSRatioFactor",
    "TurnoverRatioFactor",
]

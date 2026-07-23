"""ETF 择时因子实现。

按 ADR-0004：因子是唯一实现位置，分布在以下维度目录：
- trend/           D1: 市场趋势/技术面
- volatility/      D2: 波动/风险开关
- breadth/         D3: 市场广度
- money_flow/      D4: 资金面
- industry_rotation/ D5: 行业轮动
- sentiment/       D6: 情绪
- valuation/       D7: 基本面/估值
- macro/           D8: 宏观/跨资产
- event/           D9: 事件/日历
- etf_specific/    D10: ETF 特有
"""

from __future__ import annotations

# 触发 23 个 @FactorRegistry.register 装饰器
from . import _registers

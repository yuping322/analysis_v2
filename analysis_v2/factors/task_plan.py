
#!/usr/bin/env python3
"""
因子文档增强计划 - 任务拆分
"""

TASKS = [
    # 任务 0: 基础设施 &amp; 技术因子(1) - MA/EMA/MACD/RSI/KDJ/BOLL/ATR/AROON
    {
        "id": 0,
        "name": "基础设施 &amp; 技术因子-均线类",
        "files": [
            "technical.py",
        ],
        "factor_range": "ma_* 到 aroon_*",
        "description": "完善文件级文档 + 为前约30个技术因子添加detail"
    },
    
    # 任务 1: 技术因子(2) - MAC/换手率/BOLL辅助/量比/VWAP/量额比
    {
        "id": 1,
        "name": "技术因子-量价类",
        "files": [
            "technical.py",
        ],
        "factor_range": "MAC* 到 amount_ratio",
        "description": "继续处理 technical.py 中的约30个因子"
    },
    
    # 任务 2: 技术因子(3) - ROC/BIAS/Momentum/EMAC/MACDC
    {
        "id": 2,
        "name": "技术因子-动量类",
        "files": [
            "technical.py",
            "momentum.py",
        ],
        "factor_range": "roc_* 到 macdc 及 momentum.py 全部",
        "description": "完成 technical.py 剩余部分 + 完整处理 momentum.py"
    },
    
    # 任务 3: 风格因子 &amp; 价值因子
    {
        "id": 3,
        "name": "风格因子系列",
        "files": [
            "style_value.py",
            "style_growth.py",
            "style_quality.py",
        ],
        "factor_range": "全部",
        "description": "完整处理 3 个风格因子文件"
    },
    
    # 任务 4: 成交量 &amp; 波动率因子
    {
        "id": 4,
        "name": "成交量与波动率",
        "files": [
            "volume.py",
            "volume_extended.py",
            "volatility_extended.py",
        ],
        "factor_range": "全部",
        "description": "完整处理成交量和波动率相关因子"
    },
    
    # 任务 5: 财务 &amp; 风险 &amp; 分析师因子
    {
        "id": 5,
        "name": "财务、风险、分析师",
        "files": [
            "financials.py",
            "risk.py",
            "analyst.py",
        ],
        "factor_range": "全部",
        "description": "完整处理财务、风险、分析师相关因子"
    },
    
    # 任务 6: 其他技术因子 &amp; 日内因子
    {
        "id": 6,
        "name": "其他技术与日内",
        "files": [
            "technical_talib.py",
            "intraday.py",
            "intraday_pattern.py",
            "intraday_price_volume.py",
            "intraday_volatility.py",
            "intraday_autocorr.py",
            "intraday_distribution.py",
        ],
        "factor_range": "全部",
        "description": "完整处理talib技术指标和所有日内因子"
    },
    
    # 任务 7: 事件驱动 &amp; 资金流向 &amp; 情绪 &amp; 北向
    {
        "id": 7,
        "name": "事件、资金流、情绪",
        "files": [
            "events.py",  # 已经有两个，但检查是否还有更多
            "money_flow.py",
            "sentiment.py",
            "northbound.py",
            "news_sentiment_factor.py",
        ],
        "factor_range": "全部",
        "description": "完整处理事件驱动、资金流、情绪、北向因子"
    },
    
    # 任务 8: 高级因子库
    {
        "id": 8,
        "name": "高级因子库",
        "files": [
            "qlib_factors.py",
            "qlib_alpha.py",
            "gs_quant_factors.py",
            "champion_factors.py",
            "ai_gen_factors.py",
        ],
        "factor_range": "全部",
        "description": "完整处理qlib、gs_quant、冠军、AI生成的因子"
    },
    
    # 任务 9: 剩余因子
    {
        "id": 9,
        "name": "剩余因子与整合",
        "files": [
            "barra.py",
            "industry.py",
            "macro.py",
            "price_position.py",
            "candlestick.py",
            "signal_factors.py",
            "return_derived.py",
            "trend_efficiency.py",
            "compound.py",
            "custom.py",
        ],
        "factor_range": "全部",
        "description": "完整处理所有剩余的因子文件"
    }
]

DETAIL_TEMPLATE = """detail = (
    \"数据来源：从 self.data_source 获取 {data_source} 数据\\n\"
    \"构造/计算方法：{method}\\n\"
    \"经济含义：{meaning}\\n\"
    \"符号处理/解读：{interpretation}\\n\"
    \"缺失处理：{missing}\\n\"
    \"使用场景/局限：{usage}\\n\"
)
"""

FILE_DOCSTRING_TEMPLATE = '''"""
{category}因子

本文件汇总{description}相关的因子。

共性数据与使用注意：
- {note1}
- {note2}
- {note3}
"""'''


if __name__ == "__main__":
    print("="*80)
    print("因子文档增强计划 - 任务清单")
    print("="*80)
    for task in TASKS:
        print(f"\n[任务 {task['id']}] {task['name']}")
        print(f"  文件: {', '.join(task['files'])}")
        print(f"  范围: {task['factor_range']}")
        print(f"  说明: {task['description']}")
    print(f"\n总计: {len(TASKS)} 个任务")
    print("="*80)


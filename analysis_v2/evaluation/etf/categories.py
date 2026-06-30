"""
品类分类 + 权重矩阵 — 参考 docs/etf_fund_evaluation_framework.md 第4章
"""
from typing import Dict, List, Tuple

CATEGORY_RULES: List[Tuple[str, List[str], List[str]]] = [
    # ── 特殊类型（最高优先级）──
    ("REITs", ["REIT"], []),
    ("货币ETF", ["添利货币", "货币ETF", "保证金", "日日鑫", "华宝添益", "银华日利",
                 "天天金", "快钱", "招商快线", "财富宝", "鹏华添利", "交易货币", "融通货币", "嘉实快线", "理财金H", "理财金", "博时货币", "景顺货币", "现金增利", "华宝现金", "广发货币"], []),

    # ── 商品ETF ──
    ("商品-黄金", ["黄金ETF", "金ETF", "上海金"], []),
    ("商品-石油", ["石油ETF", "油气ETF"], []),
    ("商品-其他", ["豆粕", "能源化工", "白银", "大宗商品", "有色金属ETF",
                   "有色ETF"], []),

    # ── 债券ETF（保持前置于宽基/主题）──
    ("利率债ETF", ["国债", "政金债", "国开债", "口行债", "农发债",
                   "政策性金融债"], []),
    ("信用债ETF", ["信用债"], []),
    ("公司债ETF", ["公司债", "AAA"], []),
    ("科创债ETF", ["科创债"], []),
    ("可转债ETF", ["可转债", "转债"], []),
    ("短融ETF", ["短融"], []),

    # ── 宽基类（按规模/板块细分）──
    ("宽基-沪深300",    ["沪深300"], ["增强", "A500", "A50", "红利"]),
    ("宽基-中证500",    ["中证500"], ["增強", "红利"]),
    ("宽基-中证1000",   ["中证1000"], ["增强"]),
    ("宽基-中证2000",   ["中证2000"], []),
    ("宽基-中证800",    ["中证800"], []),
    ("宽基-A500",       ["A500"], []),
    ("宽基-A50",        ["A50"], []),
    ("宽基-上证50",     ["上证50"], []),
    ("宽基-上证180",    ["上证180"], []),
    ("宽基-上证指数",   ["上证指数", "上证综指", "上证580"], []),
    ("宽基-中证A100",   ["中证A100", "A100"], []),
    ("宽基-深证",       ["深证", "深100", "深成", "深证成指"], []),
    ("宽基-创业板",     ["创业板"], ["双创", "科创创业"]),
    ("宽基-科创板",     ["科创50", "科创100", "科创200", "科创综指"], []),
    ("宽基-科创创业50", ["科创创业", "双创"], []),
    ("宽基-其他宽基",   ["MSCI", "沪深港", "沪港深", "中证全指", "中证流通",
                        "500等权", "180治理", "超大盘", "基本面",
                        "中创400", "中小100", "深300", "创业大盘", "创100",
                        "创50", "上证中盘", "国证2000"], []),

    # ── 策略类 ──
    ("策略-红利", ["红利"], []),
    ("策略-SmartBeta", ["低波", "质量", "成长价值", "现金流", "龙头", "ESG",
                         "价值ETF", "成长ETF", "价值100", "股息龙头", "股东回报", "回报ETF"], []),

    # ── 跨境红利/SmartBeta（比普通跨境优先级高）──
    ("跨境-红利", ["恒生红利", "港股红利", "中证红利", "中证港股通高股息",
                   "恒生高股息", "港股高股息", "恒生中国内地企业高股息率",
                   "恒生港股通高股息", "恒生央企", "标普港股通低波红利"], []),
    ("跨境-SmartBeta", ["恒生低波", "港股低波", "标普港股通低波"], []),

    # ── 跨境类 ──
    ("跨境-港股", ["恒生", "H股", "港股", "中概", "恒指", "香港"], []),
    ("跨境-美股", ["纳斯达克", "标普", "美股", "纳指", "道琼斯"], []),
    ("跨境-日股", ["日经", "日本"], []),
    ("跨境-欧股", ["法国", "德国"], []),
    ("跨境-新兴", ["沙特", "印度", "巴西", "新兴", "东南亚"], []),
    ("跨境-其他", ["跨境ETF", "QDII", "全球", "欧洲", "亚太", "美国50",
                   "亚洲"], []),

    # ── 主题行业类（细分为各行业组，同类内可比）──
    ("主题-科技", ["科技ETF", "半导体", "芯片", "AI", "人工智能",
                   "数字经济", "云计算", "大数据", "机器人", "智能",
                   "通信ETF", "软件ETF", "5G", "物联网", "算力",
                   "信创", "信息安全", "互联网ETF", "工业互联网",
                   "集成电路", "电子ETF", "TMT", "VR", "信息技术",
                   "消电", "电子50"], []),
    ("主题-医药", ["创新药", "医药ETF", "医疗ETF", "生物ETF",
                   "中药ETF", "疫苗ETF", "药ETF", "医疗器械"], []),
    ("主题-金融", ["券商", "银行ETF", "保险ETF", "金融ETF",
                   "证券ETF", "金融科技"], []),
    ("主题-消费", ["酒ETF", "食品ETF", "食品饮料", "消费ETF",
                   "家电ETF", "旅游ETF"], []),
    ("主题-新能源", ["光伏", "新能源ETF", "电池ETF", "碳中和",
                   "储能", "新能源车", "绿色能源", "低碳",
                   "锂电池"], []),
    ("主题-军工", ["军工ETF", "国防ETF", "航天ETF", "航空航天",
                   "船舶ETF", "高端装备", "工业母机"], []),
    ("主题-周期", ["煤炭", "有色ETF", "化工ETF", "钢铁ETF",
                   "钢铁ETF", "稀土ETF", "稀有金属", "矿业",
                   "资源ETF", "建材ETF"], []),
    ("主题-地产基建", ["房地产ETF", "基建ETF", "地产ETF", "一带一路"], []),
    ("主题-农业", ["农业ETF", "畜牧ETF", "养殖ETF", "农牧",
                   "粮食ETF"], []),
    ("主题-电力公用", ["电力ETF", "电网", "绿电", "公用事业"], []),
    ("主题-交通物流", ["交运ETF", "物流ETF", "航空ETF", "交通运输"], []),
    ("主题-传媒游戏", ["传媒ETF", "游戏ETF", "影视ETF", "文娱"], []),
    ("主题-汽车", ["汽车ETF", "汽车零部件"], []),
    ("主题-央国企", ["央企ETF", "国企ETF", "国资ETF", "央企创新",
                   "央企50"], []),
    ("主题-教育", ["教育ETF"], []),
    ("主题-制造", ["制造ETF", "机床ETF", "机械ETF", "材料ETF",
                   "工程机械", "通用航空", "石化"], []),
    ("主题-综合", ["专精特新", "卫星ETF", "新经济",
                   "科创成长", "科创信息", "科创芯片",
                   "科创新材料", "科创机械", "科创创新药",
                   "科创价值", "成渝", "湾区", "长三角",
                   "长江保护", "湖北ETF", "浙江", "浙商",
                   "杭州湾", "国货", "央视50", "核心50",
                   "漂亮50", "可持续发展", "责任ETF",
                   "产业升级", "战略新兴"], []),

    # ── 主题-宏观（主题行业的兜底，产业/经济/改革类）──
    ("主题-宏观", ["消费电子", "数字经济", "数据要素", "数字中国",
                    "金融科技", "数字金融",
                    "国企改革", "混改", "改革ETF",
                    "一带一路", "西部大开发", "东北振兴", "粤港澳大湾区",
                    "上海自贸", "海南自贸",
                    "养老ETF", "医疗器械", "医美ETF",
                    "旅游ETF", "体育ETF",
                    "环保ETF", "环境治理", "生态ETF",
                    "碳中和", "碳达峰", "节能减排",
                    "光伏产业", "风电ETF", "氢能源", "核能ETF",
                    "农业ETF", "粮食ETF", "畜牧ETF", "养殖ETF",
                    "教育ETF", "游戏ETF", "传媒ETF", "影视ETF"], []),

    # ── 增强型ETF（放后面避免干扰纯被动）──
    ("增强型ETF", ["增强"], []),

    # ── 最后兜底 ──
    ("主题-其他", ["ETF"], []),
]

CATEGORY_WEIGHTS: Dict[str, Dict[str, float]] = {}

# 逐个类别设定权重
_CW = {
    # 债券类
    "利率债ETF":   {"return": 0.15, "risk": 0.20, "liquidity": 0.30, "cost": 0.20, "stability": 0.05, "tracking": 0.10},
    "信用债ETF":   {"return": 0.15, "risk": 0.25, "liquidity": 0.25, "cost": 0.15, "stability": 0.05, "tracking": 0.15},
    "科创债ETF":   {"return": 0.15, "risk": 0.15, "liquidity": 0.35, "cost": 0.20, "stability": 0.05, "tracking": 0.10},
    "公司债ETF":   {"return": 0.15, "risk": 0.20, "liquidity": 0.30, "cost": 0.20, "stability": 0.05, "tracking": 0.10},
    "可转债ETF":   {"return": 0.25, "risk": 0.25, "liquidity": 0.20, "cost": 0.10, "stability": 0.10, "tracking": 0.10},
    "短融ETF":     {"return": 0.10, "risk": 0.10, "liquidity": 0.40, "cost": 0.25, "stability": 0.05, "tracking": 0.10},
    "货币ETF":     {"return": 0.05, "risk": 0.05, "liquidity": 0.50, "cost": 0.25, "stability": 0.05, "tracking": 0.10},

    # 宽基类（大盘/中盘 → 流动+收益并重）
    "宽基-沪深300": {"return": 0.20, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.10},
    "宽基-中证500": {"return": 0.20, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.10},
    "宽基-中证1000":{"return": 0.20, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.10},
    "宽基-中证2000":{"return": 0.20, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.10},
    "宽基-中证800": {"return": 0.20, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.10},
    "宽基-上证50": {"return": 0.20, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.10},
    "宽基-上证180":{"return": 0.20, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.10},
    "宽基-上证指数":{"return": 0.20, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.10},
    "宽基-中证A100":{"return": 0.20, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.10},
    "宽基-深证":   {"return": 0.20, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.10},
    "宽基-其他宽基":{"return": 0.20, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.10},
    "宽基-其他":   {"return": 0.20, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.10},

    # 宽基类（高波动板块 → 风险权重更高）
    "宽基-A500":   {"return": 0.25, "risk": 0.25, "liquidity": 0.20, "cost": 0.10, "stability": 0.10, "tracking": 0.10},
    "宽基-A50":    {"return": 0.25, "risk": 0.25, "liquidity": 0.20, "cost": 0.10, "stability": 0.10, "tracking": 0.10},
    "宽基-创业板":  {"return": 0.25, "risk": 0.30, "liquidity": 0.20, "cost": 0.05, "stability": 0.10, "tracking": 0.10},
    "宽基-科创创业50":{"return": 0.25, "risk": 0.30, "liquidity": 0.20, "cost": 0.05, "stability": 0.10, "tracking": 0.10},
    "宽基-科创板":  {"return": 0.25, "risk": 0.30, "liquidity": 0.20, "cost": 0.05, "stability": 0.10, "tracking": 0.10},

    # 策略类
    "策略-红利":    {"return": 0.30, "risk": 0.25, "liquidity": 0.20, "cost": 0.10, "stability": 0.10, "tracking": 0.05},
    "策略-SmartBeta":{"return": 0.30, "risk": 0.25, "liquidity": 0.20, "cost": 0.10, "stability": 0.10, "tracking": 0.05},

    # 跨境类
    "跨境-港股":    {"return": 0.25, "risk": 0.20, "liquidity": 0.25, "cost": 0.15, "stability": 0.05, "tracking": 0.10},
    "跨境-美股":    {"return": 0.20, "risk": 0.20, "liquidity": 0.25, "cost": 0.20, "stability": 0.05, "tracking": 0.10},
    "跨境-日股":    {"return": 0.20, "risk": 0.20, "liquidity": 0.25, "cost": 0.20, "stability": 0.05, "tracking": 0.10},
    "跨境-红利":   {"return": 0.30, "risk": 0.20, "liquidity": 0.25, "cost": 0.15, "stability": 0.05, "tracking": 0.05},
    "跨境-SmartBeta":{"return": 0.25, "risk": 0.20, "liquidity": 0.25, "cost": 0.15, "stability": 0.10, "tracking": 0.05},
    "跨境-欧股":    {"return": 0.20, "risk": 0.20, "liquidity": 0.25, "cost": 0.20, "stability": 0.05, "tracking": 0.10},
    "跨境-新兴":    {"return": 0.25, "risk": 0.25, "liquidity": 0.20, "cost": 0.15, "stability": 0.05, "tracking": 0.10},
    "跨境-其他":    {"return": 0.20, "risk": 0.20, "liquidity": 0.20, "cost": 0.20, "stability": 0.10, "tracking": 0.10},

    # 商品类
    "商品-黄金":    {"return": 0.20, "risk": 0.25, "liquidity": 0.30, "cost": 0.10, "stability": 0.05, "tracking": 0.10},
    "商品-石油":    {"return": 0.25, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.05, "tracking": 0.10},
    "商品-其他":    {"return": 0.20, "risk": 0.25, "liquidity": 0.30, "cost": 0.10, "stability": 0.05, "tracking": 0.10},

    "REITs":       {"return": 0.20, "risk": 0.30, "liquidity": 0.30, "cost": 0.10, "stability": 0.05, "tracking": 0.05},

    # 所有主题行业类权重（收益+风险为主）
    "主题-科技": {"return": 0.35, "risk": 0.30, "liquidity": 0.20, "cost": 0.05, "stability": 0.10, "tracking": 0.0},
    "主题-医药": {"return": 0.35, "risk": 0.30, "liquidity": 0.20, "cost": 0.05, "stability": 0.10, "tracking": 0.0},
    "主题-金融": {"return": 0.30, "risk": 0.25, "liquidity": 0.25, "cost": 0.05, "stability": 0.10, "tracking": 0.05},
    "主题-消费": {"return": 0.35, "risk": 0.30, "liquidity": 0.20, "cost": 0.05, "stability": 0.10, "tracking": 0.0},
    "主题-新能源":{"return": 0.35, "risk": 0.30, "liquidity": 0.20, "cost": 0.05, "stability": 0.10, "tracking": 0.0},
    "主题-军工": {"return": 0.35, "risk": 0.30, "liquidity": 0.20, "cost": 0.05, "stability": 0.10, "tracking": 0.0},
    "主题-周期": {"return": 0.30, "risk": 0.30, "liquidity": 0.20, "cost": 0.05, "stability": 0.10, "tracking": 0.05},
    "主题-地产基建":{"return": 0.30, "risk": 0.25, "liquidity": 0.25, "cost": 0.05, "stability": 0.10, "tracking": 0.05},
    "主题-农业": {"return": 0.30, "risk": 0.25, "liquidity": 0.25, "cost": 0.05, "stability": 0.10, "tracking": 0.05},
    "主题-电力公用":{"return": 0.25, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.05},
    "主题-交通物流":{"return": 0.25, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.05},
    "主题-传媒游戏":{"return": 0.35, "risk": 0.30, "liquidity": 0.20, "cost": 0.05, "stability": 0.10, "tracking": 0.0},
    "主题-汽车": {"return": 0.35, "risk": 0.30, "liquidity": 0.20, "cost": 0.05, "stability": 0.10, "tracking": 0.0},
    "主题-央国企":{"return": 0.25, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.05},
    "主题-教育": {"return": 0.30, "risk": 0.25, "liquidity": 0.25, "cost": 0.05, "stability": 0.10, "tracking": 0.05},
    "主题-制造": {"return": 0.30, "risk": 0.25, "liquidity": 0.25, "cost": 0.05, "stability": 0.10, "tracking": 0.05},
    "主题-综合": {"return": 0.30, "risk": 0.25, "liquidity": 0.25, "cost": 0.05, "stability": 0.10, "tracking": 0.05},
    "主题-其他": {"return": 0.25, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.05},

    # 宏观主题类
    "主题-宏观": {"return": 0.35, "risk": 0.30, "liquidity": 0.20, "cost": 0.05, "stability": 0.10, "tracking": 0.0},

    # 增强型 / 兜底
    "增强型ETF": {"return": 0.30, "risk": 0.20, "liquidity": 0.25, "cost": 0.05, "stability": 0.10, "tracking": 0.10},
    "其他ETF":  {"return": 0.25, "risk": 0.25, "liquidity": 0.25, "cost": 0.10, "stability": 0.10, "tracking": 0.05},
}
CATEGORY_WEIGHTS.update(_CW)

FUND_CATEGORY_WEIGHTS: Dict[str, Dict[str, float]] = {
    "主动-股混":     {"return": 0.35, "risk": 0.20, "liquidity": 0.0, "cost": 0.10, "stability": 0.25, "tracking": 0.0},
    "主动-债券":     {"return": 0.25, "risk": 0.30, "liquidity": 0.0, "cost": 0.15, "stability": 0.20, "tracking": 0.0},
    "主动-灵活配置": {"return": 0.30, "risk": 0.25, "liquidity": 0.0, "cost": 0.10, "stability": 0.25, "tracking": 0.0},
    # ── 债券子品类（纯债：收益差异极小，风险为核心）──
    "主动-长债":     {"return": 0.10, "risk": 0.55, "liquidity": 0.0, "cost": 0.20, "stability": 0.15, "tracking": 0.0},
    "主动-中短债":   {"return": 0.10, "risk": 0.55, "liquidity": 0.0, "cost": 0.20, "stability": 0.15, "tracking": 0.0},
    "主动-信用债":   {"return": 0.10, "risk": 0.55, "liquidity": 0.0, "cost": 0.20, "stability": 0.15, "tracking": 0.0},
    "主动-利率债":   {"return": 0.10, "risk": 0.55, "liquidity": 0.0, "cost": 0.20, "stability": 0.15, "tracking": 0.0},
    # 含权债：收益差异大，收益+风险双核心
    "主动-混合一级": {"return": 0.25, "risk": 0.35, "liquidity": 0.0, "cost": 0.15, "stability": 0.25, "tracking": 0.0},
    "主动-混合二级": {"return": 0.30, "risk": 0.30, "liquidity": 0.0, "cost": 0.10, "stability": 0.30, "tracking": 0.0},
}


# ── 超级品类映射（13大类 → 子品类列表）──
SUPER_CATEGORIES = {
    "宽基A股":      ["宽基-沪深300", "宽基-中证500", "宽基-中证1000", "宽基-中证2000",
                    "宽基-中证800", "宽基-A500", "宽基-A50", "宽基-上证50",
                    "宽基-上证180", "宽基-上证指数", "宽基-中证A100", "宽基-深证",
                    "宽基-其他宽基", "宽基-创业板"],
    "宽基-科创板":   ["宽基-科创板", "宽基-科创创业50"],
    "策略-红利":     ["策略-红利"],
    "策略-SmartBeta":["策略-SmartBeta"],
    "跨境":          ["跨境-港股", "跨境-美股", "跨境-日股", "跨境-欧股",
                     "跨境-新兴", "跨境-其他"],
    "跨境-红利":     ["跨境-红利"],
    "跨境-SmartBeta":["跨境-SmartBeta"],
    "商品":          ["商品-黄金", "商品-石油", "商品-其他"],
    "债券":          ["利率债ETF", "信用债ETF", "公司债ETF", "科创债ETF",
                     "可转债ETF", "短融ETF", "货币ETF"],
    "货币":          ["货币ETF"],
    "REITs":         ["REITs"],
    "主题-科技":     ["主题-科技"],
    "主题-宏观":     ["主题-宏观"],
    "主题-行业":     ["主题-医药", "主题-金融", "主题-消费", "主题-新能源",
                     "主题-军工", "主题-周期", "主题-地产基建", "主题-农业",
                     "主题-电力公用", "主题-交通物流", "主题-传媒游戏",
                     "主题-汽车", "主题-央国企", "主题-教育", "主题-制造",
                     "主题-综合", "主题-其他"],
    "主动基金":      ["主动-股混", "主动-债券", "主动-灵活配置",
                     "主动-长债", "主动-中短债", "主动-信用债", "主动-利率债",
                     "主动-混合一级", "主动-混合二级"],
}

def classify_etf(name: str) -> Tuple[str, str]:
    """ETF名称分类 → (品类组, 匹配关键词)"""
    for group, keywords, excludes in CATEGORY_RULES:
        if excludes and any(ex in name for ex in excludes):
            continue
        for kw in keywords:
            if kw in name:
                return group, kw
    return "其他ETF", name


def classify_fund(name: str, fund_type: str = "") -> str:
    """开放式基金分类（优先基金类型，名称兜底）

    —— 债券基金拆分为 7 个子品类（框架第 4.2 节）：
       主动-长债 / 主动-中短债 / 主动-信用债 / 主动-利率债
       主动-混合一级 / 主动-混合二级 / 主动-债券（通用兜底）
    —— 修复：混合型-偏债（1406只）→ 归入主动-混合二级而非主动-股混
    """
    ft = fund_type or ""

    # ── 第1层：基金类型精确匹配 ──
    if "偏债" in ft:
        return "主动-混合二级"
    if "长债" in ft:
        return "主动-长债"
    if "中短债" in ft:
        return "主动-中短债"
    if "信用债" in ft:
        return "主动-信用债"
    if "利率债" in ft:
        return "主动-利率债"
    if "债券型-混合一级" in ft:
        return "主动-混合一级"
    if "债券型-混合二级" in ft:
        return "主动-混合二级"
    if "指数型-固收" in ft:
        return "主动-债券"
    if any(t in ft for t in ["偏股", "普通股票", "指数型-股票", "指数型-海外股票"]):
        return "主动-股混"
    if any(t in ft for t in ["灵活", "平衡", "绝对收益", "混合-灵活"]):
        return "主动-灵活配置"

    # ── 第2层：名称兜底（无基金类型或无法匹配时）──
    if any(w in name for w in ["混合", "灵活", "成长", "价值", "优选", "精选", "主题", "股票"]):
        return "主动-股混"
    if any(w in name for w in ["债券", "债", "短融"]):
        return "主动-债券"
    if any(t in ft for t in ["货币型"]):
        return "货币基金"
    if any(t in ft for t in ["Reits"]):
        return "REITs"
    return "主动-股混"
def get_weights(category_group: str) -> Dict[str, float]:
    if category_group in CATEGORY_WEIGHTS:
        return CATEGORY_WEIGHTS[category_group]
    if category_group in FUND_CATEGORY_WEIGHTS:
        return FUND_CATEGORY_WEIGHTS[category_group]
    return CATEGORY_WEIGHTS.get(category_group, CATEGORY_WEIGHTS["其他ETF"])


def get_all_groups() -> list:
    return list(CATEGORY_WEIGHTS.keys()) + list(FUND_CATEGORY_WEIGHTS.keys())


def is_bond_category(cat_grp: str) -> bool:
    """判断是否为债券相关品类"""
    return any(k in cat_grp for k in ["债", "货币", "短融"])



def is_pure_bond_category(cat_grp: str) -> bool:
    """是否为纯债品类（不含权益/可转债）

    纯债类收益差异极小（P90-P10 < 2%），需要特殊评分逻辑
    """
    return any(cat_grp == c for c in [
        "主动-长债", "主动-中短债", "主动-信用债", "主动-利率债",
        "利率债ETF", "信用债ETF", "公司债ETF", "短融ETF", "货币ETF",
    ])


def is_mixed_bond_category(cat_grp: str) -> bool:
    """是否为含权债品类（有可转债/权益敞口）"""
    return any(cat_grp == c for c in [
        "主动-混合一级", "主动-混合二级",
        "可转债ETF", "科创债ETF",
    ])


def is_any_bond_category(cat_grp: str) -> bool:
    """是否为任何债券相关品类"""
    return is_bond_category(cat_grp) or is_mixed_bond_category(cat_grp)
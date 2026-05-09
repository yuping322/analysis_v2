"""因子映射数据结构

商业数据源 (data_cache/ml_data/factors/) vs 我方 (data_cache/factors/)
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FactorMapping:
    comm_name: str          # 商业数据源因子名
    comm_formula: str       # 推断的商业源计算公式
    our_name: Optional[str] # 我方等价因子名 (None = 无等价)
    our_formula: str        # 我方计算公式或备注
    match_type: str         # "exact" | "semantic" | "comm_only" | "our_only"
    priority: str           # "high" | "medium" | "low"
    category: str           # 因子类别
    note: str = ""


# ─── 技术指标类 ──────────────────────────────────────

TECHNICAL_FACTORS = [
    # EMA 比值系列
    FactorMapping("EMA5",   "EMA(close,5)/close",  "emac_5",  "EMA(close,5)/close",  "exact", "high", "technical", "值一致"),
    FactorMapping("EMAC10", "EMA(close,10)/close", "emac_10", "EMA(close,10)/close", "exact", "high", "technical"),
    FactorMapping("EMAC12", "EMA(close,12)/close", "emac_12", "EMA(close,12)/close", "exact", "high", "technical"),
    FactorMapping("EMAC20", "EMA(close,20)/close", "emac_20", "EMA(close,20)/close", "exact", "high", "technical"),
    FactorMapping("EMAC26", "EMA(close,26)/close", "emac_26", "EMA(close,26)/close", "exact", "high", "technical"),
    FactorMapping("EMAC120","EMA(close,120)/close","emac_120","EMA(close,120)/close","exact", "high", "technical"),

    # MAC 比值系列 (SMA/close)
    FactorMapping("MAC5",   "SMA(close,5)/close",  "MAC5",  "SMA(close,5)/close",  "exact", "high", "technical"),
    FactorMapping("MAC10",  "SMA(close,10)/close", "MAC10", "SMA(close,10)/close", "exact", "high", "technical"),
    FactorMapping("MAC20",  "SMA(close,20)/close", "MAC20", "SMA(close,20)/close", "exact", "high", "technical"),
    FactorMapping("MAC60",  "SMA(close,60)/close", "MAC60", "SMA(close,60)/close", "exact", "high", "technical"),
    FactorMapping("MAC120", "SMA(close,120)/close","MAC120","SMA(close,120)/close","exact", "high", "technical"),

    # MACD 系列
    FactorMapping("MACDC",  "(MACD_hist.diff() ?), 实际=MACD_hist/close",    "macdc",   "MACD_hist/close=(DIF-DEA)*2/close",   "exact", "high", "technical"),
    FactorMapping("VMACD",  "VDIFF-VDEA",          "vmacd",   "VDIFF-VDEA",         "exact", "high", "technical"),
    FactorMapping("VDEA",   "EMA(VDIFF,9)",        "vdea",    "EMA(VDIFF,9)",       "exact", "high", "technical"),
    FactorMapping("VDIFF",  "EMA(v,12)-EMA(v,26)", "vdiff",   "EMA(v,12)-EMA(v,26)","exact", "high", "technical"),
    FactorMapping("MAWVAD", "SMA(WVAD,6)",         "mawvad",  "SMA(WVAD,6)",        "exact", "high", "technical"),

    # BIAS
    FactorMapping("BIAS5",  "(C-MA5)/MA5*100",     "bias_5",  "(C-MA5)/MA5*100",    "exact", "high", "technical", "值差~5%, 待查复权"),
    FactorMapping("BIAS10", "(C-MA10)/MA10*100",   "bias_10", "(C-MA10)/MA10*100",  "exact", "high", "technical"),
    FactorMapping("BIAS20", "(C-MA20)/MA20*100",   "bias_20", "(C-MA20)/MA20*100",  "exact", "high", "technical"),
    FactorMapping("BIAS60", "(C-MA60)/MA60*100",   "bias_60", "(C-MA60)/MA60*100",  "exact", "high", "technical"),

    # ROC
    FactorMapping("ROC6",   "(C-C6)/C6*100",       "roc_6",   "(C-C6)/C6*100",      "exact", "high", "technical"),
    FactorMapping("ROC12",  "(C-C12)/C12*100",     "roc_12",  "(C-C12)/C12*100",    "exact", "high", "technical"),
    FactorMapping("ROC20",  "(C-C20)/C20*100",     "roc_20",  "(C-C20)/C20*100",    "exact", "high", "technical"),
    FactorMapping("ROC60",  "(C-C60)/C60*100",     "roc_60",  "(C-C60)/C60*100",    "exact", "high", "technical"),
    FactorMapping("ROC120", "(C-C120)/C120*100",   "roc_120", "(C-C120)/C120*100",  "exact", "high", "technical"),

    # CCI
    FactorMapping("CCI10",  "(tp-MA(tp,10))/(0.015*MAD(tp,10))", "cci_10", "同上", "exact", "high", "technical"),
    FactorMapping("CCI15",  "CCI(N=15)",           "cci_15",  "CCI(N=15)",           "exact", "high", "technical"),
    FactorMapping("CCI20",  "CCI(N=20)",           "cci_20",  "CCI(N=20)",           "exact", "high", "technical"),
    FactorMapping("CCI88",  "CCI(N=88)",           "cci_88",  "CCI(N=88)",           "exact", "high", "technical"),

    # ATR (原始值)
    FactorMapping("ATR6",   "EMA(TR,6) 绝对值",   "ATR6_raw", "EMA(TR,6) 绝对值",   "exact", "medium", "technical"),
    FactorMapping("ATR14",  "EMA(TR,14) 绝对值",  "ATR14_raw","EMA(TR,14) 绝对值",  "exact", "medium", "technical"),

    # 布林带
    FactorMapping("boll_up", "SMA20+2*std20",      "boll_up",  "SMA20+2*std20",       "exact", "high", "technical"),
    FactorMapping("boll_down","SMA20-2*std20",     "boll_down","SMA20-2*std20",       "exact", "high", "technical"),
    FactorMapping("BBIC",    "(MA3+MA6+MA12+MA24)/4/close","bbic","同上",             "exact", "high", "technical"),

    # 其他技术
    FactorMapping("TRIX5",  "ROC(TRIMA(C,5),1)*100","trix_5",  "ROC(TRIMA,5,1)*100",  "exact", "high", "technical"),
    FactorMapping("TRIX10", "ROC(TRIMA(C,10),1)*100","trix_10","ROC(TRIMA,10,1)*100", "exact", "high", "technical"),
    FactorMapping("MASS",   "SUM(EMA(HL,9)/EMA(EMA(HL,9),9),25)", "mass", "同上",     "exact", "high", "technical"),
    FactorMapping("PLRC6",  "polyfit(t,C/mean(C),6).slope", "plrc_6", "同上",         "exact", "high", "technical"),
    FactorMapping("PLRC12", "polyfit(t,C/mean(C),12).slope","plrc_12", "同上",         "exact", "high", "technical"),
    FactorMapping("PLRC24", "polyfit(t,C/mean(C),24).slope","plrc_24", "同上",         "exact", "high", "technical"),
    FactorMapping("PSY",    "up_days(12)/12*100",   "psy",      "up_days(12)/12*100",  "exact", "high", "technical"),
    FactorMapping("AR",     "SUM(H-O,26)/SUM(O-L,26)*100", "ar", "同上",              "exact", "medium", "technical", ""),
    FactorMapping("BR",     "SUM(H-pC,26)/SUM(pC-L,26)*100","br", "同上",             "exact", "medium", "technical", ""),
    FactorMapping("ARBR",   "AR-BR",                "arbr",     "AR-BR",               "exact", "medium", "technical", ""),
    FactorMapping("VR",     "volume_ratio(N=26)",   "vr",       "volume_ratio(26)",    "exact", "medium", "technical"),
    FactorMapping("WVAD",   "SUM((C-O)/(H-L)*v,6)", "wvad",     "SUM((C-O)/(H-L)*v,6)","exact", "medium", "technical"),
    FactorMapping("CR20",   "SUM(rise,20)/SUM(fall,20)*100","cr_20","同上",            "exact", "high", "technical"),
    FactorMapping("MFI14",  "MFI(N=14)",            "talib_MFI_14","MFI(14)",          "exact", "high", "technical"),

    # 动量/价格位置
    FactorMapping("Rank1M", "1-pct_rank(ret_20)",   "rank_1m",  "1-pct_rank(ret_20)",  "exact", "high", "technical"),
    FactorMapping("Price1M","C/SMA(C,21)-1",        "price_1m", "C/SMA(C,21)-1",       "exact", "high", "technical"),
    FactorMapping("Price3M","C/SMA(C,61)-1",        "price_3m", "C/SMA(C,61)-1",       "exact", "high", "technical"),
    FactorMapping("Price1Y","C/SMA(C,250)-1",       "price_1y", "C/SMA(C,250)-1",      "exact", "high", "technical"),
    FactorMapping("fifty_two_week_close_rank","pct_rank(250)","fifty_two_week_close_rank","pct_rank(250)","exact","high","technical"),
    FactorMapping("bear_power","(L-EMA(C,13))/C",   "bear_power","(L-EMA(C,13))/C",   "exact", "high", "technical"),
    FactorMapping("bull_power","(H-EMA(C,13))/C",   "bull_power","(H-EMA(C,13))/C",   "exact", "high", "technical"),
    FactorMapping("arron_up_25","(25-days_since_high)/25*100","aroon_up_25","同上",   "exact", "high", "technical", "拼写arron/aroon"),
    FactorMapping("arron_down_25","(25-days_since_low)/25*100","aroon_down_25","同上","exact", "high", "technical", "拼写arron/aroon"),
    FactorMapping("price_no_fq","不复权价/复权价",  None,        "需不复权原始数据",     "comm_only", "low", "technical", "需不复权数据"),

    # VPT 系列
    FactorMapping("single_day_VPT","pct_change*vol","single_day_vpt","pct_change*vol","exact", "high", "technical"),
    FactorMapping("single_day_VPT_6","SMA(VPT,6)","single_day_vpt_6","SMA(VPT,6)","exact", "high", "technical"),
    FactorMapping("single_day_VPT_12","SMA(VPT,12)","single_day_vpt_12","SMA(VPT,12)","exact", "high", "technical"),

    # 量价均线
    FactorMapping("VEMA5",  "EMA(vol,5)",           "vema_5",   "EMA(vol,5)",          "exact", "high", "technical"),
    FactorMapping("VEMA10", "EMA(vol,10)",          "vema_10",  "EMA(vol,10)",         "exact", "high", "technical"),
    FactorMapping("VEMA12", "EMA(vol,12)",          "vema_12",  "EMA(vol,12)",         "exact", "high", "technical"),
    FactorMapping("VEMA26", "EMA(vol,26)",          "vema_26",  "EMA(vol,26)",         "exact", "high", "technical"),
    FactorMapping("TVMA6",  "SMA(amount,6)",        "tvma_6",   "SMA(amount,6)",       "exact", "high", "technical"),
    FactorMapping("TVMA20", "SMA(amount,20)",       "tvma_20",  "SMA(amount,20)",      "exact", "high", "technical"),
    FactorMapping("TVSTD6", "std(amount,6)",        "tvstd_6",  "std(amount,6)",       "exact", "high", "technical"),
    FactorMapping("TVSTD20","std(amount,20)",       "tvstd_20", "std(amount,20)",      "exact", "high", "technical"),
]


# ─── 成交量类 ──────────────────────────────────────

VOLUME_FACTORS = [
    FactorMapping("VOL5",  "SMA(vol,5)",   "vol_5",   "SMA(vol,5)",   "exact", "high", "volume"),
    FactorMapping("VOL10", "SMA(vol,10)",  "vol_10",  "SMA(vol,10)",  "exact", "high", "volume"),
    FactorMapping("VOL20", "SMA(vol,20)",  "vol_20",  "SMA(vol,20)",  "exact", "high", "volume"),
    FactorMapping("VOL60", "SMA(vol,60)",  "vol_60",  "SMA(vol,60)",  "exact", "high", "volume"),
    FactorMapping("VOL120","SMA(vol,120)", "vol_120", "SMA(vol,120)", "exact", "high", "volume"),
    FactorMapping("VOL240","SMA(vol,240)", "vol_240", "SMA(vol,240)", "exact", "high", "volume"),

    FactorMapping("DAVOL5", "VOL5/VOL120",  "davol_5",  "VOL5/VOL120",  "exact", "high", "volume"),
    FactorMapping("DAVOL10","VOL10/VOL120", "davol_10", "VOL10/VOL120", "exact", "high", "volume"),
    FactorMapping("DAVOL20","VOL20/VOL120", "davol_20", "VOL20/VOL120", "exact", "high", "volume"),

    FactorMapping("VROC6",  "(v-v6)/v6",    "vroc_6",  "(v-v6)/v6",   "exact", "high", "volume"),
    FactorMapping("VROC12", "(v-v12)/v12",  "vroc_12", "(v-v12)/v12",  "exact", "high", "volume"),

    FactorMapping("VSTD10", "std(v,10)",    "vstd_10", "std(v,10)",    "exact", "high", "volume"),
    FactorMapping("VSTD20", "std(v,20)",    "vstd_20", "std(v,20)",    "exact", "high", "volume"),

    FactorMapping("VOSC",   "(EMA(v,12)-EMA(v,26))/EMA(v,26)*100", "vosc", "同上", "exact", "high", "volume"),
    FactorMapping("money_flow_20", "SMA(amount,20)", "money_flow_20", "SMA(amount,20)", "exact", "high", "volume"),
    FactorMapping("Volume1M","SMA(v,20)*SMA(ret,20)","volume_1m","SMA(v,20)*SMA(ret,20)","exact", "high", "volume"),
    FactorMapping("share_turnover_monthly","turnover.roll(20).mean()","share_turnover_monthly","同上","exact","high","volume"),
    FactorMapping("average_share_turnover_annual","turnover.roll(240).mean()","average_share_turnover_annual","同上","exact","high","volume"),
    FactorMapping("average_share_turnover_quarterly","turnover.roll(60).mean()",None,"turnover.roll(60).mean()","comm_only","medium","volume","已添加batch计算"),
    FactorMapping("turnover_volatility","std(turnover,20)","turnover_volatility","std(turnover,20)","exact","high","volume"),
]


# ─── 估值/市值类 ──────────────────────────────────────

VALUATION_FACTORS = [
    FactorMapping("market_cap", "总市值(亿)", "market_cap", "总市值(亿)", "exact", "high", "valuation"),
    FactorMapping("circulating_market_cap","流通市值(亿)","circulating_market_cap","流通市值(亿)","exact","high","valuation"),
    FactorMapping("size","zscore(ln(市值))","size","zscore(ln(市值))","exact","high","valuation"),
    FactorMapping("non_linear_size","residuals(z^3~z), z=zscore(ln(市值))","non_linear_size","residuals(z^3~z), z=zscore(ln(市值))","exact","high","valuation"),
    FactorMapping("cube_of_size","residuals(z^3~z), z=zscore(ln(市值))","cube_of_size","residuals(z^3~z), z=zscore(ln(市值))","exact","high","valuation"),
    FactorMapping("natural_log_of_market_cap","ln(市值)","natural_log_of_market_cap","ln(市值)","exact","high","valuation"),
    FactorMapping("earnings_to_price_ratio","1/PE","earnings_yield","净利TTM/市值","semantic","high","valuation"),
    FactorMapping("earnings_yield","净利TTM/市值","earnings_yield","净利TTM/市值","exact","high","valuation"),
    FactorMapping("book_to_price_ratio","净资产/市值","book_to_price","净资产/市值","semantic","high","valuation"),
    FactorMapping("cash_earnings_to_price_ratio","经营CF/市值",None,"经营CF/市值","comm_only","medium","valuation","需新增"),
    FactorMapping("cash_flow_to_price_ratio","1/PCF","cash_flow_to_price_ratio","1/PCF","exact","high","valuation"),
    FactorMapping("predicted_earnings_to_price_ratio","预测EPS/C","predicted_earnings_to_price_ratio","预测EPS/C","exact","medium","valuation"),
    FactorMapping("cfo_to_ev","经营CFTTM/EV","cfo_to_ev","经营CFTTM/EV","exact","high","valuation"),
    FactorMapping("sales_to_price_ratio","营业TTM/市值",None,"营业TTM/市值","comm_only","medium","valuation","已注册financials.py"),
    FactorMapping("PEG","PE/(盈利增长率*100)","PEG","PE/(盈利增长率*100)","exact","high","valuation"),
]


# ─── 财报基本面类 ──────────────────────────────────────

FINANCIAL_FACTORS = [
    # 盈利
    FactorMapping("EBIT","净利+所得税+利息","ebit","净利+所得税+利息","exact","high","financial",""),
    FactorMapping("EBITDA","EBIT+折旧+摊销","ebitda","EBIT+折旧+摊销","exact","high","financial",""),
    FactorMapping("total_profit_ttm","利润总额TTM","total_profit_ttm","利润总额TTM","exact","high","financial"),
    FactorMapping("gross_profit_ttm","毛利TTM","gross_profit_ttm","毛利TTM","exact","high","financial"),
    FactorMapping("gross_income_ratio","毛利率","gross_income_ratio","毛利率","exact","high","financial"),
    FactorMapping("profit_margin_ttm","净利率TTM","net_profit_margin_pct","净利率TTM","semantic","high","financial"),
    FactorMapping("net_profit_ratio","净利率","net_profit_ratio","净利率","exact","high","financial"),
    FactorMapping("operating_profit_ratio","营业利润率","operating_profit_ratio","营业利润率","exact","high","financial"),
    FactorMapping("operating_profit_to_operating_revenue","营业利润/营业总收入",None,"营业利润/营业总收入","comm_only","medium","financial","已注册style_quality.py"),
    FactorMapping("operating_profit_to_total_profit","营业利润/利润总额",None,"营业利润/利润总额","comm_only","low","financial","可新增"),
    FactorMapping("ROAEBITTTM","(利润总额TTM+利息TTM)/平均总资产","ROAEBITTTM","同上","exact","high","financial"),
    FactorMapping("net_profit_to_total_operate_revenue_ttm","净利TTM/营业TTM",None,"净利TTM/营业TTM","comm_only","medium","financial","可新增"),
    FactorMapping("total_profit_to_cost_ratio","利润总额/总成本",None,"利润总额/总成本","comm_only","low","financial","可新增"),
    FactorMapping("OperateNetIncome","经营活动净收益","OperateNetIncome","经营活动净收益","exact","medium","financial"),

    # 每股指标
    FactorMapping("eps_ttm","归母净利TTM/总股本","eps_ttm","归母净利TTM/总股本","exact","high","financial"),
    FactorMapping("net_asset_per_share","(归母权益-其他)/总股本","net_asset_per_share","(归母权益-其他)/总股本","exact","high","financial"),
    FactorMapping("operating_revenue_per_share","营业/总股本","operating_revenue_per_share","营业/总股本","exact","high","financial"),
    FactorMapping("operating_revenue_per_share_ttm","营业TTM/总股本","operating_revenue_per_share_ttm","营业TTM/总股本","exact","high","financial"),
    FactorMapping("total_operating_revenue_per_share","营业总/总股本",None,"营业总/总股本","comm_only","medium","financial","已注册financials.py"),
    FactorMapping("total_operating_revenue_per_share_ttm","营业总TTM/总股本",None,"营业总TTM/总股本","comm_only","medium","financial","已注册financials.py"),
    FactorMapping("operating_profit_per_share","营业利润/总股本","operating_profit_per_share","营业利润/总股本","exact","high","financial"),
    FactorMapping("operating_profit_per_share_ttm","营业利润TTM/总股本","operating_profit_per_share_ttm","营业利润TTM/总股本","exact","high","financial"),
    FactorMapping("capital_reserve_fund_per_share","资本公积金/总股本","capital_reserve_fund_per_share","资本公积金/总股本","exact","medium","financial"),
    FactorMapping("surplus_reserve_fund_per_share","盈余公积金/总股本","surplus_reserve_fund_per_share","盈余公积金/总股本","exact","medium","financial"),
    FactorMapping("retained_earnings_per_share","(盈余公积+未分配)/总股本","retained_earnings_per_share","同上","exact","medium","financial"),
    FactorMapping("retained_profit_per_share","未分配利润/总股本","retained_profit_per_share","未分配利润/总股本","exact","medium","financial"),
    FactorMapping("cash_and_equivalents_per_share","货币资金/总股本","cash_and_equivalents_per_share","货币资金/总股本","exact","medium","financial"),
    FactorMapping("cashflow_per_share_ttm","CF净额TTM/总股本","cashflow_per_share_ttm","CF净额TTM/总股本","exact","medium","financial"),

    # 现金流
    FactorMapping("net_operate_cash_flow_per_share","经营CF/总股本","net_operate_cash_flow_per_share","经营CF/总股本","exact","high","financial"),
    FactorMapping("net_operate_cash_flow_ttm","经营CFTTM","net_operate_cash_flow_ttm","经营CFTTM","exact","high","financial"),
    FactorMapping("net_invest_cash_flow_ttm","投资CFTTM","net_invest_cash_flow_ttm","投资CFTTM","exact","medium","financial"),
    FactorMapping("net_finance_cash_flow_ttm","筹资CFTTM","net_finance_cash_flow_ttm","筹资CFTTM","exact","medium","financial"),
    FactorMapping("net_operate_cash_flow_to_operate_income","经营CF/营业利润","ocf_to_op_profit","经营CF/营业利润","semantic","high","financial"),
    FactorMapping("net_operate_cash_flow_to_total_liability","经营CFTTM/总负债",None,"经营CFTTM/总负债","comm_only","medium","financial","需新增"),
    FactorMapping("net_operate_cash_flow_to_total_current_liability","经营CFTTM/流动负债",None,"经营CFTTM/流动负债","comm_only","medium","financial","需新增"),
    FactorMapping("net_operate_cash_flow_to_asset","经营CFTTM/总资产",None,"经营CFTTM/总资产","comm_only","medium","financial","已注册style_quality.py"),
    FactorMapping("net_operate_cash_flow_to_net_debt","经营CFTTM/净债务",None,"经营CFTTM/净债务","comm_only","low","financial","已注册financial_ratios_extra.py"),
    FactorMapping("net_operating_cash_flow_coverage","经营CF/总负债",None,"经营CF/总负债","comm_only","low","financial","需新增"),
    FactorMapping("goods_sale_and_service_render_cash_ttm","销售收现TTM","goods_sale_and_service_render_cash_ttm","销售收现TTM","exact","medium","financial"),
    FactorMapping("goods_service_cash_to_operating_revenue_ttm","销售收现/营收比","goods_service_cash_to_operating_revenue_ttm","同上","exact","medium","financial"),
    FactorMapping("cash_rate_of_sales","经营CF_TTM/营收TTM","cash_rate_of_sales","经营CF_TTM/营收TTM","exact","high","financial"),

    # 资产负债
    FactorMapping("debt_to_asset_ratio","总负债/总资产","debt_to_asset_ratio","总负债/总资产","exact","high","financial"),
    FactorMapping("debt_to_assets","总负债/总资产","debt_to_asset_ratio","重复列","exact","low","financial"),
    FactorMapping("debt_to_equity_ratio","总负债/总权益","debt_to_equity_ratio","总负债/总权益","exact","high","financial"),
    FactorMapping("debt_to_tangible_equity_ratio","总负债/(权益-无形-商誉)","debt_to_tangible_equity_ratio","同上","exact","high","financial"),
    FactorMapping("long_debt_to_asset_ratio","长期负债/总资产",None,"长期负债/总资产","comm_only","medium","financial","需新增"),
    FactorMapping("long_debt_to_working_capital_ratio","长期负债/营运资本",None,"长期负债/营运资本","comm_only","low","financial","需新增"),
    FactorMapping("equity_to_asset_ratio","总权益/总资产","equity_ratio","总权益/总资产","semantic","high","financial"),
    FactorMapping("equity_to_fixed_asset_ratio","总权益/固定资产","equity_to_fixed_asset_ratio","总权益/固定资产","exact","high","financial"),
    FactorMapping("book_leverage","总负债/总资产","debt_to_asset_ratio","重复","exact","low","financial"),
    FactorMapping("leverage","总负债/总资产(Barra)","leverage","总负债/总资产","exact","high","financial"),
    FactorMapping("market_leverage","非流动负债/(非流动+市值)","MLEV","非流动负债/(非流动+市值)","semantic","high","financial"),
    FactorMapping("MLEV","市场杠杆","MLEV","市场杠杆","exact","high","financial"),
    FactorMapping("fixed_asset_ratio","固定资产/总资产","fixed_asset_ratio","固定资产/总资产","exact","high","financial"),

    # 流动性
    FactorMapping("current_ratio","流动资产/流动负债","current_ratio","流动资产/流动负债","exact","high","financial"),
    FactorMapping("quick_ratio","(流动资产-存货)/流动负债",None,"(流动资产-存货)/流动负债","comm_only","medium","financial","已注册,走individual path"),
    FactorMapping("super_quick_ratio","(货币+交易金融)/流动负债",None,"(货币+交易金融)/流动负债","comm_only","medium","financial","已注册financial_ratios_extra.py"),
    FactorMapping("cash_to_current_liability","货币资金/流动负债","cash_to_current_liability","货币资金/流动负债","exact","medium","financial"),
    FactorMapping("liquidity","换手率综合","liquidity_barra","换手率综合","semantic","high","financial"),
    FactorMapping("interest_carry_current_liability","带息流动负债","interest_carry_current_liability","带息流动负债","exact","medium","financial"),
    FactorMapping("interest_free_current_liability","无息流动负债","interest_free_current_liability","无息流动负债","exact","medium","financial"),

    # 周转率
    FactorMapping("asset_turnover_ttm","营收TTM/平均总资产",None,"营收TTM/平均总资产","comm_only","medium","financial","已注册financial_ratios_extra.py"),
    FactorMapping("equity_turnover_rate","营收TTM/平均总权益","equity_turnover_rate","营收TTM/平均总权益","exact","high","financial"),
    FactorMapping("fixed_assets_turnover_rate","营收TTM/平均固定资产","fixed_assets_turnover_rate","同上","exact","high","financial"),
    FactorMapping("total_asset_turnover_rate","同asset_turnover_ttm",None,"重复","comm_only","low","financial"),
    FactorMapping("current_asset_turnover_rate","营收TTM/平均流动资产","current_asset_turnover_rate","同上","exact","high","financial"),
    FactorMapping("inventory_turnover_rate","营业成本/平均存货",None,"营业成本/平均存货","comm_only","medium","financial","已注册style_quality.py"),
    FactorMapping("inventory_turnover_days","360/存货周转率","inventory_turnover_days","360/存货周转率","exact","high","financial"),
    FactorMapping("account_receivable_turnover_rate","营收TTM/平均应收账款","account_receivable_turnover_rate","同上","exact","high","financial"),
    FactorMapping("account_receivable_turnover_days","360/应收账款周转率","account_receivable_turnover_days","同上","exact","high","financial"),
    FactorMapping("accounts_payable_turnover_rate","营业成本TTM/平均应付","accounts_payable_turnover_rate","同上","exact","high","financial"),
    FactorMapping("accounts_payable_turnover_days","360/应付账款周转率","accounts_payable_turnover_days","同上","exact","high","financial"),
    FactorMapping("OperatingCycle","存货周转天+应收周转天","OperatingCycle","存货周转天+应收周转天","exact","high","financial"),

    # 费用率
    FactorMapping("administration_expense_ttm","管理费用TTM","administration_expense_ttm","管理费用TTM","exact","medium","financial"),
    FactorMapping("admin_expense_rate","管理费用率","admin_expense_rate","管理费用率","exact","medium","financial"),
    FactorMapping("financial_expense_ttm","财务费用TTM","financial_expense_ttm","财务费用TTM","exact","medium","financial"),
    FactorMapping("financial_expense_rate","财务费用率","financial_expense_rate","财务费用率","exact","medium","financial"),
    FactorMapping("sale_expense_ttm","销售费用TTM","sale_expense_ttm","销售费用TTM","exact","medium","financial"),
    FactorMapping("sale_expense_to_operating_revenue","销售费用率",None,"销售费用率","comm_only","medium","financial","已注册style_quality.py"),
    FactorMapping("net_interest_expense","利息支出-利息收入","net_interest_expense","利息支出-利息收入","exact","medium","financial"),
    FactorMapping("operating_cost_to_operating_revenue_ratio","营业成本/营业总收入",None,"营业成本/营业总收入","comm_only","medium","financial","可新增"),
    FactorMapping("operating_tax_to_operating_revenue_ratio_ttm","营业税金/营业总收入",None,"营业税金/营业总收入","comm_only","low","financial","可新增"),
    FactorMapping("operating_cost_ttm","营业成本TTM","operating_cost_ttm","营业成本TTM","exact","medium","financial"),
    FactorMapping("total_operating_cost_ttm","营业总成本TTM",None,"营业总成本TTM","comm_only","medium","financial","已注册financials.py"),

    # 其他
    FactorMapping("net_debt","总债务-货币资金","net_debt","总债务-货币资金","exact","medium","financial"),
    FactorMapping("net_working_capital","流动资产-流动负债","net_working_capital","流动资产-流动负债","exact","medium","financial"),
    FactorMapping("financial_assets","货币+交易金融+...","financial_assets","货币+交易金融+...","exact","medium","financial"),
    FactorMapping("financial_liability","有息负债合计","financial_liability","有息负债合计","exact","medium","financial"),
    FactorMapping("operating_assets","总资产-金融资产","operating_assets","总资产-金融资产","exact","medium","financial"),
    FactorMapping("operating_liability","总负债-金融负债","operating_liability","总负债-金融负债","exact","medium","financial"),
    FactorMapping("non_current_asset_ratio","非流动资产/总资产",None,"非流动资产/总资产","comm_only","low","financial","需新增"),
    FactorMapping("intangible_asset_ratio","(无形+研发+商誉)/总资产","intangible_asset_ratio","同上","exact","medium","financial"),
    FactorMapping("retained_earnings","盈余公积+未分配利润","retained_earnings","盈余公积+未分配利润","exact","medium","financial"),
    FactorMapping("asset_impairment_loss_ttm","资产减值损失TTM","asset_impairment_loss_ttm","资产减值损失TTM","exact","medium","financial"),
    FactorMapping("non_recurring_gain_loss","归母净利-扣非净利","non_recurring_gain_loss","归母净利-扣非净利","exact","medium","financial"),
    FactorMapping("adjusted_profit_to_total_profit","扣非净利/利润总额","adjusted_profit_to_total_profit","同上","exact","medium","financial"),
    FactorMapping("invest_income_associates_to_total_profit","联营投资收益/利润总额","invest_income_associates_to_total_profit","同上","semantic","low","financial"),
    FactorMapping("non_operating_net_profit_ttm","营业外收支净额TTM","non_operating_net_profit_ttm","营业外收支净额TTM","exact","medium","financial"),
    FactorMapping("value_change_profit_ttm","公允价值变动收益TTM","value_change_profit_ttm","公允价值变动收益TTM","exact","medium","financial"),
    FactorMapping("np_parent_company_owners_ttm","归母净利TTM","np_parent_company_owners_ttm","归母净利TTM","exact","high","financial"),
    FactorMapping("margin_stability","毛利率标准差(稳定性)",None,"毛利率标准差","comm_only","low","financial","需多年数据"),
]


# ─── 成长性 ──────────────────────────────────────

GROWTH_FACTORS = [
    FactorMapping("operating_revenue_growth_rate","营收同比增长","revenue_growth","营收同比增长","semantic","high","growth"),
    FactorMapping("net_profit_growth_rate","净利同比增长","earnings_growth","净利同比增长","semantic","high","growth"),
    FactorMapping("total_profit_growth_rate","利润总额增长率","total_profit_growth_rate","利润总额增长率","exact","high","growth"),
    FactorMapping("total_asset_growth_rate","总资产增长率",None,"总资产增长率","comm_only","medium","growth","已注册financials.py"),
    FactorMapping("net_asset_growth_rate","净资产增长率","net_asset_growth_rate","净资产增长率","exact","high","growth"),
    FactorMapping("np_parent_company_owners_growth_rate","归母净利增长率","np_parent_growth","归母净利增长率","semantic","high","growth"),
    FactorMapping("operating_profit_growth_rate","营业利润增长率",None,"营业利润增长率","comm_only","medium","growth","已注册style_quality.py"),
    FactorMapping("financing_cash_growth_rate","筹资CF增长率","financing_cash_growth_rate","筹资CF增长率","exact","medium","growth"),
    FactorMapping("net_operate_cashflow_growth_rate","经营CF增长率","net_operate_cashflow_growth_rate","经营CF增长率","exact","medium","growth"),
    FactorMapping("earnings_growth","盈利增长率YoY","earnings_growth","盈利增长率YoY","exact","high","growth"),
    FactorMapping("sales_growth","营收增长率YoY","revenue_growth","营收增长率YoY","semantic","medium","growth"),
    FactorMapping("growth","Barra成长因子","growth","Barra成长因子","exact","high","growth"),
    FactorMapping("short_term_predicted_earnings_growth","短期预测盈利增长","short_term_predicted_earnings_growth","短期预测盈利增长","exact","medium","growth"),
    FactorMapping("long_term_predicted_earnings_growth","长期预测盈利增长","long_term_predicted_earnings_growth","长期预测盈利增长","exact","low","growth"),
    FactorMapping("predicted_earnings_to_price_ratio","预测EP","predicted_earnings_to_price_ratio","预测EP","exact","medium","growth"),
]


# ─── 风险/波动率 ──────────────────────────────────────

RISK_FACTORS = [
    FactorMapping("beta","CAPMβ EWM(63,252)","beta","CAPMβ EWM(63,252)","exact","high","risk"),
    FactorMapping("raw_beta","OLSβ no-EWM",None,"OLSβ window=252","comm_only","medium","risk","需新增"),
    FactorMapping("residual_volatility","Barra残差波动率","residual_volatility","Barra残差波动率","exact","high","risk"),
    FactorMapping("historical_sigma","std(ret)*sqrt(252)","historical_sigma","std(ret)*sqrt(252)","exact","high","risk"),
    FactorMapping("daily_standard_deviation","std(ret)*sqrt(252)","volatility_20","近似","semantic","medium","risk"),

    FactorMapping("Variance20","var(ret,20)*252","variance_20","var(ret,20)*252","exact","high","risk"),
    FactorMapping("Variance60","var(ret,60)*252","variance_60","var(ret,60)*252","exact","high","risk"),
    FactorMapping("Variance120","var(ret,120)*252","variance_120","var(ret,120)*252","exact","high","risk"),
    FactorMapping("Skewness20","skew(ret,20)","skewness_20","skew(ret,20)","exact","high","risk"),
    FactorMapping("Skewness60","skew(ret,60)","skewness_60","skew(ret,60)","exact","high","risk"),
    FactorMapping("Skewness120","skew(ret,120)","skewness_120","skew(ret,120)","exact","high","risk"),
    FactorMapping("Kurtosis20","kurt(ret,20)","kurtosis_20","kurt(ret,20)","exact","high","risk"),
    FactorMapping("Kurtosis60","kurt(ret,60)","kurtosis_60","kurt(ret,60)","exact","high","risk"),
    FactorMapping("Kurtosis120","kurt(ret,120)","kurtosis_120","kurt(ret,120)","exact","high","risk"),

    FactorMapping("sharpe_ratio_20","(mean(ret,20)-rf)/std(ret,20)*sqrt(252)","sharpe_ratio_20","同上","exact","high","risk"),
    FactorMapping("sharpe_ratio_60","(mean(ret,60)-rf)/std(ret,60)*sqrt(252)","sharpe_ratio_60","同上","exact","high","risk"),
    FactorMapping("sharpe_ratio_120","(mean(ret,120)-rf)/std(ret,120)*sqrt(252)","sharpe_ratio_120","同上","exact","high","risk"),

    FactorMapping("cumulative_range","(H-L)/C1的滚动均值","cumulative_range","Barra累积区间","exact","high","risk"),
    FactorMapping("maximum_margin","max(ret,20)",None,"max(ret,20)","comm_only","low","risk","可新增"),
    FactorMapping("relative_strength","个股价/市场价",None,"个股价/市场价","comm_only","medium","risk","可新增"),
    FactorMapping("momentum","Barra动量lag21/504/126","momentum","Barra动量","exact","high","risk"),
]


# ─── Beneish/质量侦测 ──────────────────────────────────────

BENEISH_FACTORS = [
    FactorMapping("DSRI","(本期AR/收入)/(上期AR/收入)","DSRI","应收账款指数","exact","high","quality"),
    FactorMapping("GMI","上期毛利率/本期毛利率","GMI","毛利率指数","exact","high","quality"),
    FactorMapping("SGAI","本期SGA比率/上期SGA比率","SGAI","销售管理费指数","exact","high","quality"),
    FactorMapping("SGI","本期营收/上期营收","SGI","营业收入指数","exact","high","quality"),
    FactorMapping("LVGI","本期资产负债率/上期","LVGI","财务杠杆指数","exact","high","quality"),
    FactorMapping("DEGM","毛利率增长率","DEGM","毛利率增长率","exact","high","quality"),
    FactorMapping("DEGM_8y","(1+DEGM)^(1/8)-1","DEGM_8y","8年复合毛利率增长","exact","medium","quality"),
    FactorMapping("ACCA","CFO/总资产-ROA_TTM","ACCA","应计项目差异","exact","high","quality"),

    FactorMapping("roe_ttm","净利TTM/平均净资产","roe_ttm","净利TTM/平均净资产","exact","high","quality","style_quality.py ROETTMQualityFactor"),
    FactorMapping("roe_ttm_8y","ROE8年几何均值","roe_ttm_8y","ROE8年均值","exact","low","quality","style_quality.py ROETTM8YFactor"),
    FactorMapping("roa_ttm","净利TTM/平均总资产","roa_ttm","净利TTM/平均总资产","exact","high","quality","financials.py ROATTMFactor"),
    FactorMapping("roa_ttm_8y","ROA8年几何均值","roa_ttm_8y","ROA8年均值","exact","low","quality","style_quality.py ROATTM8YFactor"),
    FactorMapping("roic_ttm","营业利润*(1-t)/(净债务+净资产)","roic_ttm","ROIC","exact","high","quality","financials.py ROICTTMFactor"),
    FactorMapping("rnoa_ttm","经营利润TTM/平均净经营资产","rnoa_ttm","净经营资产收益率","exact","high","quality"),
]


# ─── 汇总 ──────────────────────────────────────

ALL_MAPPINGS = (
    TECHNICAL_FACTORS + VOLUME_FACTORS + VALUATION_FACTORS +
    FINANCIAL_FACTORS + GROWTH_FACTORS + RISK_FACTORS + BENEISH_FACTORS
)


def summary():
    exact = sum(1 for m in ALL_MAPPINGS if m.match_type == "exact")
    semantic = sum(1 for m in ALL_MAPPINGS if m.match_type == "semantic")
    comm_only = sum(1 for m in ALL_MAPPINGS if m.match_type == "comm_only")
    high_priority = sum(1 for m in ALL_MAPPINGS if m.priority == "high" and m.match_type == "comm_only")
    medium_priority = sum(1 for m in ALL_MAPPINGS if m.priority == "medium" and m.match_type == "comm_only")

    print(f"总计映射: {len(ALL_MAPPINGS)}")
    print(f"  直接映射: {exact}")
    print(f"  语义映射: {semantic}")
    print(f"  商业独有待新增: {comm_only}")
    print(f"    高优先级: {high_priority}")
    print(f"    中优先级: {medium_priority}")


if __name__ == "__main__":
    summary()

"""financial 域的 Tushare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/tushare.py::TushareSource.fetch() 按表名分发到这里的
FETCHERS 字典。字段映射/单位换算的研究依据是 data/tushare_adapter.py 里对应
方法的真实实现，但那份代码本身对多张表有明确的、可验证的 bug（下面逐表说明），
本文件在福 bug 处做了修正而不是照抄，修正依据是 2026-08-04 用真实 token 对
income()/dividend()/fina_audit()/fina_mainbz() 端点发起的真实调用返回的
真实列名（不是凭空猜测）。

真实 API 验证范围（本会话，2026-08-04；Tushare 账号 IP 配额在这之后打满，
本轮验证到此为止，不代表更早支持范围）：
- financial_income（income() 端点）：真实调用验证，_INCOME_COL_MAP 的 17 个
  字段全部在真实返回列里能找到，映射正确，未发现问题。
- dividend（dividend() 端点）：真实调用验证。**旧 adapter 的 get_dividend()
  有 bug**——它的 col_map 找的 key 是 "cash_dividend"/"stock_dividend"/
  "stock_split"/"stk_ew_ratio"/"stk_coverage"，但真实返回列是
  "cash_div"/"stk_div"/"stk_bo_rate"/"stk_co_rate"（真实列名一个都不在旧
  col_map 的 key 里），整个 rename 是死代码，cash_dividend/stock_dividend/
  stock_split 三列永远是空。本文件用真实验证到的列名重新写了映射。
- audit_opinion（fina_audit() 端点）：真实调用验证。旧 adapter 的
  get_audit_opinion() 只做了日期归一化，从未把 audit_agency/audit_result
  重命名为 schema 要求的 auditor/opinion_type——同样是从未被生产使用过的
  空子集。本文件按真实验证到的列名补上这两个字段的映射。
- revenue_composition（fina_mainbz() 端点）：真实调用验证（默认不传 type
  参数）。真实返回列是 ts_code/end_date/bz_item/bz_code/bz_sales/bz_profit/
  bz_cost/curr_type——**没有 bz_type 列**，旧 adapter 里
  `df.rename(columns={"bz_type": "segment_type"})` 同样是死代码（bz_type
  从不存在）。本文件改为对 type=P/D/I 三个分类分别发起请求，用请求参数本身
  的语义手工赋值 segment_type（tushare 官方文档定义的三分类），
  **这部分因为 IP 配额在验证 type= 参数期间打满未能实际发起成功请求确认**，
  按官方文档语义实现，标记为未验证。revenue_ratio/profit_ratio 两列
  fina_mainbz 端点根本不提供（没有同期总收入分母做除法），本文件不生造，
  留空。

其余表（analyst_forecast/disclosure_date/dividend_detail/fina_indicator/
finance_indicators/financial_balance/financial_cashflow）未做真实 API 调用
验证，字段映射来自旧 adapter 代码研究（部分辅以 tushare 官方文档字段名的
已知常识，逐表在函数 docstring 里说明依据强弱），见文件末尾"未验证清单"。

跳过的表（不在 FETCHERS 里）：
- balance_detailed / cashflow_detailed / income_detailed：
  table_inventory.csv 的 sources_implementing 是 "(none)"，旧 tushare/akshare
  adapter 都没有对应实现，不编造。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.data._error import collect_per_symbol

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


def _ts_date(d: str | None) -> str | None:
    if not d:
        return None
    from ...core.date_utils import tushare_date

    return tushare_date(d)


def _concat_per_symbol(
    pro: Any, api_name: str, symbols: Sequence[str] | None, **extra_kwargs: Any
) -> pd.DataFrame:
    """financial/审计/分红这类端点大多只接受单个 ts_code，不支持批量逗号拼接
    （与 daily()/adj_factor() 那类行情端点不同）。逐 symbol 请求再拼接，与
    旧 adapter 的调用方式（每次一个 symbol）保持一致。
    """
    import pandas as pd

    if not symbols:
        return pd.DataFrame()

    def _fetch_one(symbol: str) -> Any | None:
        raw = getattr(pro, api_name)(ts_code=symbol, **extra_kwargs)
        return raw if raw is not None and not raw.empty else None

    frames = collect_per_symbol(symbols, _fetch_one, table=api_name)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# ==================== analyst_forecast ====================

_ANALYST_FORECAST_COLUMNS = [
    "symbol",
    "report_date",
    "eps_mean",
    "num_analysts",
    "_source",
]


def _fetch_analyst_forecast(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """**未验证**。走 pro.consensus()（一致预期）。

    旧 adapter（get_analyst_forecast, tushare_adapter.py:1331）自己的注释就
    写明这个端点"requires pro license"，调用失败会抛 NotImplementedError——
    换句话说旧 adapter 自己都不确定当前 token 权限是否覆盖这个端点，本次
    会话预算内没有安排真实调用去确认（IP 配额已在验证其它表时打满）。
    旧 adapter 对返回结果只做了日期列归一化（trade_date/ann_date → date，
    end_date → report_date），没有对 eps_mean/num_analysts 做任何 rename，
    暗示 consensus() 原始返回列就叫这两个名字——本文件照此假设，未经验证。
    """
    import pandas as pd

    raw = _concat_per_symbol(
        pro,
        "consensus",
        symbols,
        start_date=_ts_date(start),
        end_date=_ts_date(end),
    )
    if raw.empty:
        return pd.DataFrame(columns=_ANALYST_FORECAST_COLUMNS)
    df = raw.rename(columns={"ts_code": "symbol", "end_date": "report_date"})
    df["_source"] = "tushare"
    keep = [c for c in _ANALYST_FORECAST_COLUMNS if c in df.columns]
    return df[keep]


# ==================== audit_opinion ====================

_AUDIT_OPINION_COLUMNS = ["symbol", "report_date", "auditor", "opinion_type", "_source"]


def _fetch_audit_opinion(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。走 pro.fina_audit()，真实返回列：
    ts_code, ann_date, end_date, audit_result, audit_fees, audit_agency,
    audit_sign。旧 adapter 从未把 audit_agency/audit_result 重命名为
    schema 要求的 auditor/opinion_type，这里补上（真实验证过，不是猜测）。
    """
    import pandas as pd

    raw = _concat_per_symbol(
        pro,
        "fina_audit",
        symbols,
        start_date=_ts_date(start),
        end_date=_ts_date(end),
    )
    if raw.empty:
        return pd.DataFrame(columns=_AUDIT_OPINION_COLUMNS)
    df = raw.rename(
        columns={
            "ts_code": "symbol",
            "end_date": "report_date",
            "audit_agency": "auditor",
            "audit_result": "opinion_type",
        }
    )
    df["_source"] = "tushare"
    keep = [c for c in _AUDIT_OPINION_COLUMNS if c in df.columns]
    return df[keep]


# ==================== disclosure_date ====================

_DISCLOSURE_DATE_COLUMNS = [
    "symbol",
    "report_date",
    "disclosure_date",
    "actual_date",
    "report_type",
]


def _fetch_disclosure_date(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """**未验证**。走 pro.disclosure_date()。

    旧 adapter（get_disclosure_date）只用 OutputNormalizer.resolve_date_column
    （该类已随旧栈 adapter 一并删除）把 end_date 归一成 date、丢弃
    ann_date，pre_date/actual_date/modify_date
    完全没处理——对本表要填的 disclosure_date/actual_date 两列没有帮助，
    等于旧代码这部分从未被真正用起来过。这里按 tushare 官方文档公开的
    disclosure_date() 字段名（ts_code/ann_date/end_date/pre_date/
    actual_date/modify_date）手写映射：pre_date（预约披露日）→
    disclosure_date，actual_date 是原始字段直接同名保留，end_date →
    report_date。本次会话没有真实调用验证这几个字段名（IP 配额已打满），
    如果字段名有出入需要用真实数据核对。report_type 该端点未见有对应字段，
    不生造，留空。
    """
    import pandas as pd

    raw = _concat_per_symbol(
        pro,
        "disclosure_date",
        symbols,
        start_date=_ts_date(start),
        end_date=_ts_date(end),
    )
    if raw.empty:
        return pd.DataFrame(columns=_DISCLOSURE_DATE_COLUMNS)
    df = raw.rename(
        columns={
            "ts_code": "symbol",
            "end_date": "report_date",
            "pre_date": "disclosure_date",
        }
    )
    keep = [c for c in _DISCLOSURE_DATE_COLUMNS if c in df.columns]
    return df[keep]


# ==================== dividend ====================

_DIVIDEND_COLUMNS = [
    "symbol",
    "ex_date",
    "cash_dividend",
    "stock_dividend",
    "stock_split",
    "_source",
]


def _fetch_dividend(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。走 pro.dividend()，真实返回列：
    ts_code, end_date, ann_date, div_proc, stk_div, stk_bo_rate, stk_co_rate,
    cash_div, cash_div_tax, record_date, ex_date, pay_date, div_listdate,
    imp_ann_date。

    旧 adapter 的 get_dividend()（tushare_adapter.py:803）有 bug：它的
    col_map 找 "cash_dividend"/"stock_dividend"/"stock_split"/"stk_ew_ratio"/
    "stk_coverage" 这几个 key，没有一个在真实返回列里出现过（真实列是
    cash_div/stk_div/stk_bo_rate/stk_co_rate），整个 rename 从未生效，
    三个目标列在旧代码路径下永远是 NaN。本文件用真实验证到的列名重写：
    cash_div → cash_dividend；stk_bo_rate（每股送股比例）→ stock_dividend；
    stk_co_rate（每股转增比例）→ stock_split。ex_date/record_date 是
    tushare 原始字段名，与 schema 直接同名，不需要 rename。
    """
    import pandas as pd

    raw = _concat_per_symbol(pro, "dividend", symbols)
    if raw.empty:
        return pd.DataFrame(columns=_DIVIDEND_COLUMNS)
    df = raw.rename(
        columns={
            "ts_code": "symbol",
            "cash_div": "cash_dividend",
            "stk_bo_rate": "stock_dividend",
            "stk_co_rate": "stock_split",
        }
    )
    df["ex_date"] = pd.to_datetime(df["ex_date"], format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["ex_date"])  # ex_date 是主键的一部分，缺失的行没法落盘
    df["ex_date"] = df["ex_date"].dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    keep = [c for c in _DIVIDEND_COLUMNS if c in df.columns]
    return df[keep]


# ==================== dividend_detail ====================

_DIVIDEND_DETAIL_COLUMNS = [
    "symbol",
    "ex_date",
    "record_date",
    "cash_div",
    "stock_div",
    "transfer_div",
    "bonus_distribution",
    "div_describe",
    "_source",
]


def _fetch_dividend_detail(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（同一个 dividend() 端点，见上面 dividend 表的验证记录）。

    与 dividend 表用同一个 pro.dividend() 端点，只是目标列名不同——
    dividend_detail 的 schema 恰好直接用了 cash_div/ex_date/record_date 这些
    真实字段名，旧 adapter 的 get_dividend_detail()（tushare_adapter.py:3920）
    对 stk_div/stk_bo_rate/stk_co_rate/div_proc 的 rename 目标名与本表
    schema 完全一致，照抄。
    """
    import pandas as pd

    raw = _concat_per_symbol(pro, "dividend", symbols)
    if raw.empty:
        return pd.DataFrame(columns=_DIVIDEND_DETAIL_COLUMNS)
    df = raw.rename(
        columns={
            "ts_code": "symbol",
            "stk_div": "stock_div",
            "stk_bo_rate": "transfer_div",
            "stk_co_rate": "bonus_distribution",
            "div_proc": "div_describe",
        }
    )
    df["_source"] = "tushare"
    keep = [c for c in _DIVIDEND_DETAIL_COLUMNS if c in df.columns]
    return df[keep]


# ==================== fina_indicator ====================

_FINA_INDICATOR_COLUMNS = [
    "symbol",
    "report_date",
    "pub_date",
    "eps",
    "bps",
    "roe",
    "roa",
    "grossprofit_margin",
    "netprofit_margin",
    "debt_to_assets",
    "current_ratio",
    "quick_ratio",
    "ocf_to_or",
    "or_yoy",
    "op_yoy",
    "netprofit_yoy",
    "netprofit_cut_yoy",
    "equity_yoy",
    "assets_yoy",
    "assets_turnover",
    "ar_turnover",
    "inventory_turnover",
    "ap_turnover",
    "cash_ratio",
    "equity_to_asset",
    "free_cash_flow",
]


def _fetch_fina_indicator(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """**部分未验证**。走 pro.fina_indicator()。

    旧 adapter 的 get_fina_indicator()（tushare_adapter.py:3895）是裸透传，
    完全没做任何列名映射，直接把 tushare 原始列名返回——这与本表 schema
    要求的目标列名（如 assets_turnover/ap_turnover/equity_to_asset/
    netprofit_cut_yoy）不一致，说明这条路径从未被验证过是否真能填出
    schema 要求的列（这张表在 schemas/contracts/financial.py 里也没有配
    sync spec，大概率本来就是未激活的表）。

    本文件在裸透传之外，只补了我有把握的部分——eps/bps/roe/roa/
    grossprofit_margin/netprofit_margin/current_ratio/quick_ratio/
    ocf_to_or/or_yoy/op_yoy/netprofit_yoy/equity_yoy/assets_yoy/cash_ratio/
    debt_to_assets 这些字段本身就是 tushare fina_indicator() 的官方文档
    原始字段名，与 schema 目标名逐字相同，不需要 rename。assets_turnover/
    ar_turnover/inventory_turnover 有把握是 assets_turn/ar_turn/inv_turn
    的 rename（同 get_finance_indicators 的 _INDICATOR_COL_MAP 逻辑）。
    ap_turnover/equity_to_asset/netprofit_cut_yoy/free_cash_flow 这四个
    在 tushare fina_indicator() 官方字段里没有确切对应（equity_to_asset
    与真实字段 assets_to_eqt 互为倒数关系，不是同一个值，不能直接改名），
    本文件不生造，这四列会缺失——如实标注，不冒充已实现。
    """
    import pandas as pd

    raw = _concat_per_symbol(
        pro,
        "fina_indicator",
        symbols,
        start_date=_ts_date(start),
        end_date=_ts_date(end),
    )
    if raw.empty:
        return pd.DataFrame(columns=_FINA_INDICATOR_COLUMNS)
    df = raw.rename(
        columns={
            "ts_code": "symbol",
            "end_date": "report_date",
            "ann_date": "pub_date",
            "debt_to_assets": "debt_to_assets",  # 已经同名，占位标明来源
            "assets_turn": "assets_turnover",
            "ar_turn": "ar_turnover",
            "inv_turn": "inventory_turnover",
        }
    )
    keep = [c for c in _FINA_INDICATOR_COLUMNS if c in df.columns]
    return df[keep]


# ==================== finance_indicators ====================

_INDICATOR_COL_MAP = {
    # 2026-08-10 修复：真实 fina_indicator() 返回同时含 roe 和 roe_waa 两列
    # （前者官方"净资产收益率"，后者"加权平均净资产收益率"，都是真实字段，
    # 不是互斥的历史版本），"roe_waa"→"roe" 与 "roe"→"roe" 撞了同一个目标名，
    # rename 后 df["roe"] 变成两列的 DataFrame 而非 Series，
    # pd.to_numeric(df["roe"]) 直接 TypeError 崩溃下载（旧 adapter
    # tushare_adapter.py 的同款映射有一模一样的撞车，只是外层裹了
    # broad except 把异常吞掉、静默返回空表——get_finance_indicators()
    # 在真实生产里大概率从未真正吐出过 roe 数据，一直在悄悄退化到
    # compute() 的手动计算兜底路径，这也是 roe_pct 等财务因子
    # compute() vs compute_batch() 等价性测试用 MockDataSource 对不上的
    # 根因之一）。只保留官方 "roe" 字段，不再引入撞车的 roe_waa。
    "roe": "roe",
    "roa": "roa",
    "grossprofit_margin": "gross_profit_margin",
    "netprofit_margin": "net_profit_margin",
    "debt_to_assets": "debt_to_asset",
    "current_ratio": "current_ratio",
    "quick_ratio": "quick_ratio",
    "assets_turn": "asset_turnover",
    "inv_turn": "inventory_turnover",
    "ar_turn": "receivables_turnover",
    "eps": "eps",
    "bps": "bps",
}
_PCT_COLS = ["roe", "roa", "gross_profit_margin", "net_profit_margin", "debt_to_asset"]
_FINANCE_INDICATORS_COLUMNS = [
    "symbol",
    "report_date",
    "pub_date",
    *set(_INDICATOR_COL_MAP.values()),
    "_source",
]


def _fetch_finance_indicators(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """未做真实调用验证本轮（同一个 fina_indicator() 端点，financial_income
    验证过同一批次的其它端点是可用的，这里假设端点本身可用，只是没有专门
    再打一次）。字段映射 100% 照抄旧 adapter
    get_finance_indicators()（tushare_adapter.py:746）的 _INDICATOR_COL_MAP，
    包括百分比字段除以 100（tushare 原始返回是百分数点，schema 约定小数）。

    与上面的 fina_indicator 表是同一个 tushare 端点、两套不同的目标列名——
    这个是旧 adapter 里实际做了 rename 的那一套，字段少但映射可信；
    fina_indicator 表是裸透传，字段多但映射薄弱。两个 TableDef 都保留，
    分别按各自的可信度实现。
    """
    import pandas as pd

    raw = _concat_per_symbol(pro, "fina_indicator", symbols)
    if raw.empty:
        return pd.DataFrame(columns=_FINANCE_INDICATORS_COLUMNS)
    rename_dict = {k: v for k, v in _INDICATOR_COL_MAP.items() if k in raw.columns}
    df = raw.rename(columns=rename_dict)
    df = df.rename(columns={"ts_code": "symbol", "end_date": "report_date"})
    if "ann_date" in df.columns:
        df = df.rename(columns={"ann_date": "pub_date"})
    elif "f_ann_date" in df.columns:
        df = df.rename(columns={"f_ann_date": "pub_date"})
    for col in _PCT_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce") / 100.0
    df["_source"] = "tushare"
    keep = [c for c in _FINANCE_INDICATORS_COLUMNS if c in df.columns]
    return df[keep]


# ==================== financial_balance / financial_cashflow / financial_income ====================

_INCOME_COL_MAP = {
    "revenue": "operating_revenue",
    "total_revenue": "total_revenue",
    "oper_cost": "operating_cost",
    "total_cogs": "total_operating_cost",
    "operate_profit": "operating_profit",
    "total_profit": "total_profit",
    "n_income": "net_profit",
    "n_income_attr_p": "net_profit_parent",
    "net_after_nr_lp_correct": "adjusted_net_profit",
    "sell_exp": "sale_expense",
    "admin_exp": "admin_expense",
    "fin_exp": "financial_expense",
    "rd_exp": "research_expense",
    "invest_income": "invest_income",
    "basic_eps": "eps",
    "diluted_eps": "diluted_eps",
    "income_tax": "income_tax_expense",
}
# 旧 adapter 的 _BALANCE_COL_MAP 原样搬过来，但修正了两处目标名——
# 旧代码写的 "non_current_assets"/"non_current_liabilities" 与
# financial_balance schema 实际的列名 "total_non_current_assets"/
# "total_non_current_liabilities" 对不上（这张表其它字段名旧 adapter 都是
# 对的，唯独这两个漏了 "total_" 前缀），源字段（total_nca/total_ncl）
# 本身是真实 tushare 字段（未在本轮重新验证，但与已验证的 income() 同一批
# 三大报表接口，字段名风格一致，可信度高），只是把目标名对齐 schema。
_BALANCE_COL_MAP = {
    "total_assets": "total_assets",
    "total_liab": "total_liabilities",
    "total_hldr_eqy_inc_min_int": "total_equity",
    "total_hldr_eqy_exc_min_int": "equity_parent",
    "total_cur_assets": "current_assets",
    "total_cur_liab": "current_liabilities",
    "total_nca": "total_non_current_assets",  # 旧 adapter 写的是 non_current_assets
    "total_ncl": "total_non_current_liabilities",  # 旧 adapter 写的是 non_current_liabilities
    "inventories": "inventory",
    "accounts_receiv": "accounts_receivable",
    "acct_payable": "accounts_payable",
    "money_cap": "cash_equivalents",
    "fix_assets": "fixed_assets",
    "intan_assets": "intangible_assets",
    "total_share": "total_shares",
}
# 旧 adapter 的 _CASHFLOW_COL_MAP 目标名（net_operate_cash_flow/
# net_invest_cash_flow/net_finance_cash_flow/change_in_cash）跟
# financial_cashflow schema 的列名（operating_cf/investing_cf/
# financing_cf/net_increase_cash）完全不是一套命名，四个里三个对不上——
# 疑似这套 col_map 是给另一张老表用的，从未适配过 financial_cashflow。
# 源字段（n_cashflow_act 等）保留不动，只改目标名对齐当前 schema。
_CASHFLOW_COL_MAP = {
    "n_cashflow_act": "operating_cf",  # 旧: net_operate_cash_flow
    "c_fr_sale_sg": "goods_service_cash",
    "n_cashflow_inv_act": "investing_cf",  # 旧: net_invest_cash_flow
    "n_cash_flows_fnc_act": "financing_cf",  # 旧: net_finance_cash_flow
    "n_incr_cash_cash_equ": "net_increase_cash",  # 旧: change_in_cash
}

_FINANCIAL_TABLE_MAP = {
    "financial_income": ("income", _INCOME_COL_MAP),
    "financial_balance": ("balancesheet", _BALANCE_COL_MAP),
    "financial_cashflow": ("cashflow", _CASHFLOW_COL_MAP),
}


def _fetch_financial(
    table: str, pro: Any, symbols: Sequence[str] | None
) -> pd.DataFrame:
    """financial_balance/financial_cashflow/financial_income 共用的取数逻辑
    ——对应旧 adapter 的 get_financial(symbol, table, period)。

    真实验证：income 分支（financial_income）2026-08-04 用真实 token 验证，
    _INCOME_COL_MAP 的 17 个字段全部命中真实返回列，未发现问题。
    balancesheet/cashflow 分支未单独验证（同一批三大报表接口，字段命名
    风格与 income 一致，可信度较高，但严格说未经真实调用确认）。

    report_type 过滤为 '1'（合并报表）：与旧 adapter 一致，避免同一
    report_date 出现多行（调整前/调整后/母公司等）。但旧 adapter 过滤完
    之后把 report_type 这一列直接丢弃了——这里改成保留（值固定是 "1"），
    因为新 schema 的主键是 [symbol, report_date, report_type]，需要这一列
    才能落盘。
    """
    import pandas as pd

    api_name, col_map = _FINANCIAL_TABLE_MAP[table]

    def _fetch_one(symbol: str) -> Any | None:
        raw = getattr(pro, api_name)(ts_code=symbol)
        if raw is None or raw.empty:
            return None
        if "report_type" in raw.columns:
            raw = raw[raw["report_type"].astype(str) == "1"]
        return None if raw.empty else raw

    frames = collect_per_symbol(symbols, _fetch_one, table=table)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    rename_dict = {k: v for k, v in col_map.items() if k in df.columns}
    df = df.rename(columns=rename_dict)
    df = df.rename(
        columns={"ts_code": "symbol", "end_date": "report_date", "ann_date": "pub_date"}
    )
    df["_source"] = "tushare"
    canonical = {
        "symbol",
        "report_date",
        "pub_date",
        "report_type",
        "_source",
        *col_map.values(),
    }
    keep = [c for c in df.columns if c in canonical]
    return df[keep]


def _fetch_financial_income(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    return _fetch_financial("financial_income", pro, symbols)


def _fetch_financial_balance(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    return _fetch_financial("financial_balance", pro, symbols)


def _fetch_financial_cashflow(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    return _fetch_financial("financial_cashflow", pro, symbols)


# ==================== revenue_composition ====================

_REVENUE_COMPOSITION_COLUMNS = [
    "symbol",
    "report_date",
    "segment_type",
    "segment_name",
    "revenue",
    "revenue_ratio",
    "cost",
    "profit",
    "profit_ratio",
    "_source",
]
_MAINBZ_TYPE_MAP = {"P": "product", "D": "district", "I": "industry"}


def _fetch_revenue_composition(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """默认（不传 type）分支真实验证（2026-08-04）：pro.fina_mainbz()
    真实返回列是 ts_code/end_date/bz_item/bz_code/bz_sales/bz_profit/
    bz_cost/curr_type，**没有 bz_type 列**。旧 adapter
    的 get_revenue_composition()（tushare_adapter.py:3324）里
    `df.rename(columns={"bz_type": "segment_type"})` 和
    `df.rename(columns={"revenue": "revenue"})` 这几行全是死代码——bz_type
    不存在，revenue/cost/profit 也不是真实列名（真实是 bz_sales/bz_cost/
    bz_profit），rename 从未生效过，旧代码实际只做了日期归一化 +
    bz_item→segment_name 一项有效改名。

    本文件的改动：(1) bz_sales/bz_cost/bz_profit 按真实验证到的列名重新
    映射到 revenue/cost/profit；(2) 用 type=P/D/I 三次独立请求换取
    segment_type（按 tushare 官方文档定义的三分类语义手工赋值，不依赖任何
    返回列）——**这部分未经真实调用验证**，IP 配额在验证 type= 参数期间
    打满，如果 type 参数实际不生效或报错需要用真实数据重新核对。
    revenue_ratio/profit_ratio 两列 fina_mainbz 端点不提供（没有同期总营收
    分母），不生造，留空。
    """
    import pandas as pd

    if not symbols:
        return pd.DataFrame(columns=_REVENUE_COMPOSITION_COLUMNS)

    def _fetch_one(symbol: str) -> list[Any] | None:
        parts = []
        for type_code, segment_type in _MAINBZ_TYPE_MAP.items():
            raw = pro.fina_mainbz(
                ts_code=symbol,
                type=type_code,
                start_date=_ts_date(start),
                end_date=_ts_date(end),
            )
            if raw is None or raw.empty:
                continue
            raw = raw.copy()
            raw["segment_type"] = segment_type
            parts.append(raw)
        return parts or None

    frames = [
        part
        for parts in collect_per_symbol(
            symbols, _fetch_one, table="revenue_composition"
        )
        for part in parts
    ]
    if not frames:
        return pd.DataFrame(columns=_REVENUE_COMPOSITION_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(
        columns={
            "ts_code": "symbol",
            "end_date": "report_date",
            "bz_item": "segment_name",
            "bz_sales": "revenue",
            "bz_cost": "cost",
            "bz_profit": "profit",
        }
    )
    df["_source"] = "tushare"
    keep = [c for c in _REVENUE_COMPOSITION_COLUMNS if c in df.columns]
    return df[keep]


FETCHERS = {
    "analyst_forecast": _fetch_analyst_forecast,
    "audit_opinion": _fetch_audit_opinion,
    "disclosure_date": _fetch_disclosure_date,
    "dividend": _fetch_dividend,
    "dividend_detail": _fetch_dividend_detail,
    "fina_indicator": _fetch_fina_indicator,
    "finance_indicators": _fetch_finance_indicators,
    "financial_balance": _fetch_financial_balance,
    "financial_cashflow": _fetch_financial_cashflow,
    "financial_income": _fetch_financial_income,
    "revenue_composition": _fetch_revenue_composition,
}

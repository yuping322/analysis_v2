"""数据标准化管道 — 将 adapter 返回的 DataFrame 转为存储格式

用法:
    normalizer = DataNormalizer()
    df = normalizer.normalize(table_name, raw_df, context={"symbol": "000001"})
"""

from __future__ import annotations

import logging

import pandas as pd

from ..core.schemas import get_table_schema
from ..core.store.normalize import normalize_for_storage
from ..core.field_mapping import normalize_symbol

logger = logging.getLogger(__name__)


def _to_storage_symbol(sym: str) -> str:
    """标准化 symbol 为存储格式: sz000001, sh600000, bj920002

    使用 normalize_symbol 统一为 000001.SZ 格式后，再转为存储格式。
    输入支持: 000001, 600000.SH, SZ000001, sz000001, 000001.SZ, 000001.XSHE 等。
    """
    if sym is None or (isinstance(sym, float) and pd.isna(sym)):
        return sym
    sym_str = str(sym).strip()
    try:
        normalized = normalize_symbol(sym_str)
    except (ValueError, Exception):
        return sym_str
    parts = normalized.split('.')
    exchange_lower = parts[1].lower()
    return exchange_lower + parts[0]


class DataNormalizer:
    """标准化从 adapter 获取的数据，匹配目标表 schema。"""

    @staticmethod
    def normalize(
        table_name: str,
        df: pd.DataFrame,
        context: dict[str, str] | None = None,
    ) -> pd.DataFrame:
        """将 DataFrame 标准化为存储格式。

        Args:
            table_name: 目标表名
            df: 原始 DataFrame（来自 adapter）
            context: 补充的上下文信息 {"symbol": ..., "date": ..., "index_code": ...}

        Returns:
            标准化后的 DataFrame，列和类型匹配目标 schema
        """
        if df is None or df.empty:
            return pd.DataFrame()

        schema_def = get_table_schema(table_name)
        if schema_def is None:
            raise ValueError(f"Unknown table: {table_name}")

        context = context or {}
        result = df.copy()

        # 1. DatetimeIndex → date 列
        if isinstance(result.index, pd.DatetimeIndex):
            if result.index.name and result.index.name in result.columns:
                result = result.drop(columns=[result.index.name])
            result = result.reset_index()
            if "date" in result.columns:
                result["date"] = result["date"].dt.date

        # 1a. 中文列名 → 英文列名映射（东方财富等API返回中文列名）
        _CHINESE_COL_MAP = {
            # 通用
            "股票代码": "symbol",
            "代码": "symbol",
            "SECURITY_CODE": "symbol",
            "股票简称": "name",
            "名称": "name",
            "股票名称": "name",
            "日期": "date",
            "交易日期": "date",
            "上榜日": "date",
            # block_trade 大宗交易
            "证券代码": "symbol",
            "证券简称": "name",
            "成交价": "price",
            "收盘价": "close",
            "涨跌幅": "change_pct",
            "成交总量": "volume",
            "成交总额": "amount",
            "成交总额/流通市值": "amount_to_float_ratio",
            "成交笔数": "trade_count",
            "折溢率": "premium_rate",
            "买方营业部": "buyer_broker",
            "卖方营业部": "seller_broker",
            "序号": "rank",
            # block_trade_summary 大宗交易统计
            "上证指数": "index_close",
            "上证指数涨跌幅": "index_change_pct",
            "大宗交易成交总额": "total_amount",
            "溢价成交总额": "premium_amount",
            "溢价成交总额占比": "premium_ratio",
            "折价成交总额": "discount_amount",
            "折价成交总额占比": "discount_ratio",
            # dragon_tiger 龙虎榜
            "龙虎榜净买额": "net_amount",
            "龙虎榜买入额": "buy_amount",
            "龙虎榜卖出额": "sell_amount",
            "上榜原因": "reason",
            "净买额": "net_amount",
            "买入额": "buy_amount",
            "卖出额": "sell_amount",
            # ah_premium AH股溢价
            "A股代码": "symbol",
            "A股简称": "a_name",
            "A股价格": "a_price",
            "H股代码": "h_symbol",
            "H股简称": "h_name",
            "H股价格": "h_price",
            "AH溢价": "premium_rate",
            # industry_daily 行业日度数据
            "开盘": "open",
            "最高": "high",
            "最低": "low",
            "收盘": "close",
            "成交量": "volume",
            "成交额": "amount",
            # market_spot 市场快照
            "总市值": "market_cap",
            "流通市值": "circulating_market_cap",
            "市盈率": "pe_ratio",
            "市净率": "pb_ratio",
            "换手率": "turnover_rate",
            # money_flow 资金流向
            "净流入": "net_inflow",
            "小单净流入": "net_inflow_small",
            "中单净流入": "net_inflow_medium",
            "大单净流入": "net_inflow_large",
            "超大单净流入": "net_inflow_super",
            # north_money 北向资金
            "北向资金": "north_net_inflow",
            "南向资金": "south_net_inflow",
            # margin_trading 融资融券
            "融资余额": "margin_balance",
            "融资买入额": "margin_buy",
            "融资偿还额": "margin_repay",
            "融券余量": "short_balance",
            "融券卖出量": "short_sell",
            # limit_data 涨跌停
            "涨停次数": "limit_times",
            "首次封板时间": "first_time",
            "最后封板时间": "last_time",
            "封板资金": "float_mkt_cap",
            # bond_yield 国债收益率
            "1年": "yield_1y",
            "5年": "yield_5y",
            "10年": "yield_10y",
            "30年": "yield_30y",
            "1Y": "yield_1y",
            "5Y": "yield_5y",
            "10Y": "yield_10y",
            "30Y": "yield_30y",
            # index_daily 指数日线
            "开盘价": "open",
            "最高价": "high",
            "最低价": "low",
            "指数代码": "index_code",
            "涨跌额": "change",
            "成交股数": "volume",
            "成交金额": "amount",
            # stock_daily 股票日线
            "开盘点位": "open",
            "最高点位": "high",
            "最低点位": "low",
            "收盘点位": "close",
            # 龙虎榜统计/明细
            "营业部": "broker",
            "类型": "type",
            "买方": "buy",
            "卖方": "sell",
            "买方机构次数": "buy_institution_count",
            "卖方机构次数": "sell_institution_count",
            "机构买入净额": "institution_net_amount",
            "机构买入总额": "institution_buy_amount",
            "机构卖出总额": "institution_sell_amount",
            # 股票信息
            "上市日期": "list_date",
            "退市日期": "delist_date",
            "特殊标识": "special_name",
            "行业": "industry",
            "股票行业": "industry",
            "所属行业": "industry",
            # 板块与概念
            "板块代码": "concept_code",
            "板块名称": "concept_name",
            # 财务数据
            "净利润": "net_profit",
            "营业收入": "operating_revenue",
            "营业利润": "operating_profit",
            # goodwill 商誉
            "商誉": "goodwill",
            "商誉占净资产比例": "goodwill_ratio",
            "商誉减值": "goodwill_impairment",
            "上年商誉": "goodwill_prior",
            # 业绩快报 (performance_express: ak.stock_yjkb_em 返回带连字符的列名)
            "营业收入-营业收入": "operating_revenue",
            "净利润-净利润": "net_profit",
            "营业收入-去年同期": "operating_revenue_last",
            "净利润-去年同期": "net_profit_last",
            # 业绩预告 (performance_forecast: ak.stock_yjyg_em)
            "预告类型": "forecast_type",
            "预测数值": "net_profit_lower",
            "业绩变动幅度": "change_ratio_lower",
            "业绩变动原因": "change_reason",
            "预测指标": "period",
            "资产总计": "total_assets",
            "负债合计": "total_liabilities",
            "流动资产合计": "current_assets",
            "流动负债合计": "current_liabilities",
            "流动负债": "current_liabilities",
            "固定资产净额": "fixed_assets",
            "固定资产合计": "fixed_assets",
            "在建工程合计": "construction_in_progress",
            "每股收益": "eps",
            "每股净资产": "bps",
            "净资产收益率": "roe",
            "销售毛利率": "gross_margin",
            "净利润率": "net_margin",
            # 股东数据
            "股东人数": "num_shareholders",
            "股东户数": "num_shareholders",
            "户均持股数": "avg_hold_shares",
            "户均持股变化": "num_shareholders_change",
            # 宏观数据 - M2 货币供应（Tushare 中文列名）
            "货币和准货币(M2)-数量(亿元)": "m2",
            "货币和准货币(M2)-同比增长": "m2_yoy",
            "货币和准货币(M2)-环比增长": "m2_mom",
            "货币(M1)-数量(亿元)": "m1",
            "货币(M1)-同比增长": "m1_yoy",
            "货币(M1)-环比增长": "m1_mom",
            "流通中的现金(M0)-数量(亿元)": "m0",
            "流通中的现金(M0)-同比增长": "m0_yoy",
            "流通中的现金(M0)-环比增长": "m0_mom",
            # 宏观数据 - CPI
            "居民消费价格指数(CPI)-当月": "cpi_level",
            "居民消费价格指数(CPI)-同比增长": "cpi_yoy",
            "居民消费价格指数(CPI)-环比增长": "cpi_mom",
            # 宏观数据 - PPI
            "工业生产者出厂价格指数(PPI)-当月": "ppi_level",
            "工业生产者出厂价格指数(PPI)-同比增长": "ppi_yoy",
            "工业生产者出厂价格指数(PPI)-环比增长": "ppi_mom",
            # 宏观数据 - GDP
            "国内生产总值-当季值(亿元)": "gdp",
            "国内生产总值-同比增长": "gdp_yoy",
            "国内生产总值-环比增长": "gdp_qoq",
            # 宏观数据 - 进出口
            "当月出口金额(千美元)": "export_amount",
            "出口金额-同比增长": "export_yoy",
            "当月进口金额(千美元)": "import_amount",
            "进口金额-同比增长": "import_yoy",
            # 宏观数据 - PMI（东方财富中文列名）
            "制造业-指数": "pmi_manufacturing",
            "非制造业-指数": "pmi_non_manufacturing",
            # 宏观数据 - 社会融资（东方财富中文列名）
            "当月": "total_amount",
            "当月-同比增长": "total_yoy",
            "累计": "total_amount_cum",
            # 宏观数据 - Shibor 利率（东方财富/其他源列名）
            "shibor": "shibor_overnight",
            "O/N-定价": "shibor_overnight",
            "1W-定价": "shibor_1w",
            "2W-定价": "shibor_2w",
            "1M-定价": "shibor_1m",
            "3M-定价": "shibor_3m",
            "6M-定价": "shibor_6m",
            "9M-定价": "shibor_9m",
            "1Y-定价": "shibor_1y",
            # 股权质押
            "质押数量": "pledge_shares",
            "质押比例": "pledge_ratio",
            "占流通股本比例": "float_pledge_ratio",
            "未解押股权质押数量": "unreleased_pledge_shares",
            # 股份解禁
            "解禁数量": "release_shares",
            "解禁市值": "release_market_value",
            "占流通市值比例": "release_ratio",
            "实际解禁数量": "release_shares",
            # 回购
            "回购价格": "repurchase_price",
            "回购数量": "repurchase_shares",
            "回购金额": "repurchase_amount",
            "回购状态": "status",
            # 定向增发
            "增发价格": "issue_price",
            "增发数量": "issue_shares",
            "募集资金": "raised_amount",
            "锁定期": "lock_period",
            # 机构调研
            "调研机构数量": "org_count",
            "参会方式": "meet_type",
            "接待人员": "staff",
            "接待地点": "location",
            "公告日期": "announce_date",
            "公告日": "announce_date",
            "解禁时间": "release_date",
            "解禁前一交易日收盘价": "release_price",
            "实际解禁市值": "release_market_value",
            "占解禁前流通市值比例": "release_ratio",
            "限售股类型": "share_type",
            "计划回购数量区间-下限": "repurchase_shares_low",
            "计划回购数量区间-上限": "repurchase_shares_high",
            "计划回购金额区间-下限": "repurchase_amount_low",
            "计划回购金额区间-上限": "repurchase_amount_high",
            "已回购股份数量": "repurchase_shares",
            "已回购金额": "repurchase_amount",
            "已回购股份价格区间-下限": "price_low",
            "已回购股份价格区间-上限": "price_high",
            "计划回购价格区间": "price_range",
            "实施进度": "status",
            "接待机构数量": "org_count",
            "接待方式": "meet_type",
            "接待日期": "date",
            "股票价格": "price",
            "最新价": "price",
            "出质人": "pledgor",
            "质权人": "pledgee",
            "总质押比例": "total_pledge_ratio",
            "回购价格下限": "price_low",
            "回购价格上限": "price_high",
            "报告期": "period",
            "业绩预告类型": "forecast_type",
            "预测类型": "forecast_type",
            "净利润下限": "net_profit_lower",
            "净利润上限": "net_profit_upper",
            "预计净利润下限": "net_profit_lower",
            "预计净利润上限": "net_profit_upper",
            "净利润变动下限": "change_ratio_lower",
            "净利润变动上限": "change_ratio_upper",
            "变动比例下限": "change_ratio_lower",
            "变动比例上限": "change_ratio_upper",
            "营业总收入": "operating_revenue",
            "接待机构": "institution",
            "调研机构": "institution",
            "机构名称": "institution",
            "参会数量": "num_participants",
            "参与人数": "num_participants",
            "调研日期": "survey_date",
            "调查日期": "survey_date",
            "调研内容": "summary",
            "调研摘要": "summary",
            "股东名称": "shareholder",
            "变动股东": "shareholder",
            "变动数量": "change_shares",
            "变动后持股数": "after_shares",
            "变动后剩余股份": "after_shares",
            "变动比例": "change_ratio",
            "变动原因": "change_reason",
            "变动途径": "change_reason",
        }
        # deduplicate: if multiple sources map to same target, keep first
        _rename = {}
        _seen_targets = set()
        for k, v in _CHINESE_COL_MAP.items():
            if (
                k in result.columns
                and v not in _seen_targets
                and v not in result.columns
            ):
                _rename[k] = v
                _seen_targets.add(v)
        result = result.rename(columns=_rename)

        # 1a2. adapter 返回的英文列名 → schema 标准列名（统一不同 adapter 的命名差异）
        _ADAPTER_ALIASES = {
            # 通用
            "ts_code": "symbol",
            "trade_date": "date",
            "end_date": "report_date",           # 财务数据（tushare）
            "sec_code": "symbol",
            "con_code": "symbol",
            # 量价
            "vol": "volume",
            "pct_chg": "change_pct",
            "prev_close": "pre_close",
            # 机构持仓
            "hold_shares": "holding_shares",
            "hold_ratio": "holding_ratio",
            # 资金流（不同 adapter 命名差异）
            "net_inflow_super": "super_large_net_inflow",
            "net_inflow_large": "large_net_inflow",
            "net_inflow_medium": "medium_net_inflow",
            "net_inflow_small": "small_net_inflow",
            # 股票信息
            "outstanding_share": "total_shares",
            "float_share": "circulating_shares",
            "instrument": "adjust",
            "st_code": "stock_code",
            "st_name": "stock_name",
        }
        for src, tgt in _ADAPTER_ALIASES.items():
            if src in result.columns and tgt not in result.columns:
                result = result.rename(columns={src: tgt})

        # 1a3. 丢弃 pandas 内部索引列和无关元数据列
        _DROP_COLS = {"__index_level_0__", "Unnamed: 0", "level_0", "index"}
        to_drop = [c for c in result.columns if c in _DROP_COLS]
        if to_drop:
            result = result.drop(columns=to_drop, errors="ignore")

        # 1b. 日期列自动重命名（adapter可能返回date但schema用其他名字）
        # 仅当 schema 没有 date 列时，才把 data 的 date 列重命名为其他日期列名
        _DATE_ALIAS_TARGETS = (
            "report_date",
            "announce_date",
            "release_date",
            "effective_date",
            "change_date",
            "survey_date",
            "ex_date",
            "fetch_date",
        )
        if "date" in result.columns and "date" not in schema_def.schema:
            for target_col in _DATE_ALIAS_TARGETS:
                if target_col in schema_def.schema and target_col not in result.columns:
                    result = result.rename(columns={"date": target_col})
                    break

        # 1c. limit_data/涨跌停: adapter列名 → schema列名
        if table_name == "limit_data":
            _limit_renames = {}
            for src, tgt in {
                "code": "symbol",
                "limit_count": "limit_times",
                "first_limit_time": "first_time",
                "last_limit_time": "last_time",
                "limit_amount": "float_mkt_cap",
            }.items():
                if src in result.columns and tgt not in _limit_renames.values():
                    _limit_renames[src] = tgt
            if _limit_renames:
                result = result.rename(columns=_limit_renames)

        # 1d. concept_list: 计算 stock_count (上涨家数 + 下跌家数)
        if (
            table_name == "concept_list"
            and "上涨家数" in result.columns
            and "下跌家数" in result.columns
        ):
            up = result["上涨家数"].fillna(0).astype("int64")
            down = result["下跌家数"].fillna(0).astype("int64")
            result["stock_count"] = up + down

        # 1e. performance_forecast: API returns single values, copy lower→upper when upper is NaN
        if table_name == "performance_forecast":
            if (
                "net_profit_upper" in result.columns
                and result["net_profit_upper"].isna().all()
            ):
                result["net_profit_upper"] = (
                    result["net_profit_lower"]
                    if "net_profit_lower" in result.columns
                    else pd.NA
                )
            if (
                "change_ratio_upper" in result.columns
                and result["change_ratio_upper"].isna().all()
            ):
                result["change_ratio_upper"] = (
                    result["change_ratio_lower"]
                    if "change_ratio_lower" in result.columns
                    else pd.NA
                )

        # 1f. ETF / LOF / 可转债列表列名映射（Tushare → Schema）
        _ts_col_map = {}
        if table_name == "etf_list":
            _ts_col_map = {"ts_code": "etf_code", "list_date": "listing_date"}
        elif table_name == "lof_list":
            _ts_col_map = {"ts_code": "lof_code", "list_date": "listing_date"}
        elif table_name == "convert_bond_list":
            _ts_col_map = {
                "ts_code": "bond_code",
                "st_code": "stock_code",
                "st_name": "stock_name",
                "list_date": "listing_date",
            }
        elif table_name == "fund_nav":
            _ts_col_map = {
                "symbol": "fund_code",
                "unit_nav": "nav",
                "accum_nav": "acc_nav",
                "adj_nav": "nav",
                "nav_date": "date",
            }
        elif table_name == "fund_list":
            _ts_col_map = {
                "symbol": "fund_code",
                "fund_code": "fund_code",
                "name": "name",
                "fund_type": "fund_type",
                "management": "management",
                "custodian": "custodian",
                "issue_date": "issue_date",
                "found_date": "found_date",
                "invest_type": "invest_type",
            }
        elif table_name == "fund_portfolio":
            _ts_col_map = {
                "ts_code": "fund_code",
                "share": "shares",
                "mkv": "market_value",
                "ratio": "weight",
                "holding_shares": "shares",
                "holding_ratio": "weight",
                "hold_amount": "market_value",
                "stk_mkv_ratio": "weight",
                "amount": "shares",
            }
        elif table_name == "etf_hist":
            _ts_col_map = {
                "symbol": "etf_code",
            }
        elif table_name == "name_history":
            _ts_col_map = {"change_date": "effective_date"}
        elif table_name == "top10_float_shareholders":
            _ts_col_map = {"trade_date": "date"}
        if _ts_col_map:
            rename_map = {
                k: v
                for k, v in _ts_col_map.items()
                if k in result.columns and v not in result.columns
            }
            if rename_map:
                result = result.rename(columns=rename_map)

        # 1g. 自动补充 fetch_date（meta 类型的表）
        fetch_date_cols = (
            "etf_list",
            "lof_list",
            "fund_list",
            "convert_bond_list",
            "concept_list",
            "concept_member",
        )
        if (
            table_name in fetch_date_cols
            and "fetch_date" in schema_def.schema
            and "fetch_date" not in result.columns
        ):
            from datetime import date as _date

            result["fetch_date"] = _date.today()

        # 2. 从上下文补全缺失的 PK 列
        for pk_col in schema_def.primary_key:
            if pk_col not in result.columns and pk_col in context:
                result[pk_col] = context[pk_col]

        # 2b. 财务数据：报告类型映射（类型 → report_type）
        if (
            table_name.startswith("financial_")
            and "类型" in result.columns
            and "report_type" not in result.columns
        ):
            result["report_type"] = (
                result["类型"]
                .map(
                    {
                        "合并期末": "quarterly",
                        "合并期初": "quarterly",
                        "合并本期": "quarterly",
                        "母公司期末": "annual",
                        "母公司期初": "annual",
                        "母公司本期": "annual",
                    }
                )
                .fillna("quarterly")
            )

        # 3. 补全缺失的其它列（用 pd.NA 填充）

        # 3a. institution_holdings: adapter 返回聚合数据，补全 institution_code/name/change 默认值
        if table_name == "institution_holdings":
            for col, default in [
                ("institution_code", "TOTAL"),
                ("institution_name", "\u673a\u6784\u6c47\u603b"),
                ("change", 0.0),
            ]:
                if col in schema_def.schema and (
                    col not in result.columns or result[col].isna().all()
                ):
                    result[col] = default

        for col in schema_def.schema:
            if col not in result.columns:
                result[col] = pd.NA

        # 3b. 财务表 report_type 必须不为空（作为 PK 之一）
        if table_name.startswith("financial_") and "report_type" in result.columns:
            result["report_type"] = result["report_type"].fillna("quarterly")

        # 4. 检测 extra 列，告警并保留（不再静默丢弃）
        extra_cols = [c for c in result.columns if c not in schema_def.schema]
        if extra_cols:
            logger.warning(
                "Table %s: data has %d extra column(s) not in schema: %s — preserving for diagnostics",
                table_name, len(extra_cols), extra_cols[:10],
            )

        # 5. 日期列类型转换（只处理 schema 列，extra 列保留原始类型）
        schema_col_set = set(schema_def.schema.keys())
        for col in result.columns:
            if col not in schema_col_set:
                continue
            target = schema_def.schema[col]
            if target in ("date", "timestamp", "datetime"):
                try:
                    result[col] = pd.to_datetime(result[col], errors="coerce")
                except Exception:
                    pass
            elif target in ("float64", "float32"):
                result[col] = pd.to_numeric(result[col], errors="coerce").astype(
                    "float64"
                )
            elif target in ("int64", "int32"):
                result[col] = pd.to_numeric(result[col], errors="coerce").astype(
                    "Int64"
                )
            elif target == "bool":
                result[col] = result[col].astype(bool)
            elif target == "string":
                # 先保留原始 NA 再转换为字符串，避免把 NA 变成 "nan"
                result[col] = (
                    result[col].where(result[col].notna(), pd.NA).astype(object)
                )

        # 6. 标准化 symbol 格式（直接转 000001.SZ，委托 normalize_for_storage 的 schema 对齐）
        if "symbol" in result.columns:
            result["symbol"] = result["symbol"].astype(str).map(
                lambda x: normalize_symbol(x) if x.strip() and x not in ("<NA>", "nan", "None", "") else x
            )

        # 7. 去重
        pk_cols = [c for c in schema_def.primary_key if c in result.columns]
        if pk_cols:
            result = result.drop_duplicates(subset=pk_cols, keep="last")

        # 8. 统一归一化（补全列、类型转换、去重、列排序）
        return normalize_for_storage(
            result,
            schema=schema_def.schema,
            primary_key=schema_def.primary_key,
            preserve_extra=True,
        )

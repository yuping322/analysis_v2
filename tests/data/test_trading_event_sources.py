"""trading_event 域 Source FETCHERS 的离线测试——不需要真实凭证/网络。

只验证字段重命名/单位换算逻辑本身：构造一个模拟 tushare/akshare SDK 原始
返回列名的假 DataFrame（真实列名来自本轮真实 API 调用记录，见
data/sources/_tushare_trading_event.py / _akshare_trading_event.py 头部
注释），喂给 FETCHERS 里的函数，检查输出列名/值是否符合
schemas/contracts/trading_event.py 里对应 TableDef 的 schema。

limit_data/limit_up_pool/limit_down_pool/limit_stats（2026-08-05 补，见
_tushare_trading_event.py 文件头"涨跌停四张表"）：这四张表用的假数据取自
真实 `pro.limit_list_d(trade_date="20260803")` 调用返回的真实几行（不是
凭空构造的列名），字段值本身是脱敏前的真实市场数据快照。
"""

from __future__ import annotations

import sys
import types

import pandas as pd
import pytest

from analysis_v2.data.sources._akshare_trading_event import FETCHERS as AK_FETCHERS
from analysis_v2.data.sources._tushare_trading_event import FETCHERS as TS_FETCHERS
from analysis_v2.schemas.contracts.trading_event import TABLES


@pytest.fixture(autouse=True)
def _restore_akshare_module():
    """`_install_fake_akshare` 直接写 `sys.modules["akshare"]`，不清理会
    污染其它测试文件的真实 akshare 模块，导致跨文件失败。"""
    original = sys.modules.get("akshare")
    yield
    if original is not None:
        sys.modules["akshare"] = original
    else:
        sys.modules.pop("akshare", None)


class _FakePro:
    """伪 tushare pro_api：按方法名返回预先注入的 DataFrame（忽略入参）。"""

    def __init__(self, **method_to_df: pd.DataFrame) -> None:
        self._method_to_df = method_to_df

    def __getattr__(self, name: str):
        df = self._method_to_df.get(name)
        if df is None:
            return lambda **_kwargs: pd.DataFrame()
        return lambda **_kwargs: df.copy()


def _install_fake_akshare(**funcs) -> None:
    fake_ak = types.SimpleNamespace(**funcs)
    sys.modules["akshare"] = fake_ak


# ==================== tushare: dragon_tiger ====================


def test_ts_dragon_tiger_fixes_l_buy_l_sell_not_buy_sell():
    """回归测试：旧 adapter 的 rename 找的是 "buy"/"sell"，真实列是
    "l_buy"/"l_sell"（见文件头真实验证记录），旧代码的 rename 是死代码。
    """
    raw = pd.DataFrame(
        {
            "trade_date": ["20260731"],
            "ts_code": ["000009.SZ"],
            "name": ["中国宝安"],
            "close": [7.87],
            "pct_change": [10.07],
            "turnover_rate": [5.6],
            "amount": [1495614588.0],
            "l_sell": [157334800.0],
            "l_buy": [519859200.0],
            "l_amount": [677193900.0],
            "net_amount": [362524400.0],
            "net_rate": [24.24],
            "amount_rate": [45.28],
            "float_values": [20273280000.0],
            "reason": ["连续三个交易日内，涨幅偏离值累计达到20%的证券"],
        }
    )
    pro = _FakePro(top_list=raw)
    out = TS_FETCHERS["dragon_tiger"](None, pro, "2026-07-31", "2026-07-31", None, None)
    row = out.iloc[0]
    assert row["symbol"] == "000009.SZ"
    assert row["date"] == "2026-07-31"
    assert row["buy_amount"] == 519859200.0
    assert row["sell_amount"] == 157334800.0
    assert row["net_amount"] == 362524400.0
    assert row["reason"] == "连续三个交易日内，涨幅偏离值累计达到20%的证券"
    assert row["_source"] == "tushare"


def test_ts_dragon_tiger_filters_by_symbols():
    raw = pd.DataFrame(
        {
            "trade_date": ["20260731", "20260731"],
            "ts_code": ["000009.SZ", "000506.SZ"],
            "l_buy": [1.0, 2.0],
            "l_sell": [0.5, 1.0],
            "net_amount": [0.5, 1.0],
            "reason": ["a", "b"],
        }
    )
    pro = _FakePro(top_list=raw)
    out = TS_FETCHERS["dragon_tiger"](
        None, pro, "2026-07-31", "2026-07-31", ["000009.SZ"], None
    )
    assert list(out["symbol"]) == ["000009.SZ"]


def test_dragon_tiger_rank_transform_assigns_within_date():
    td = next(t for t in TABLES if t.name == "dragon_tiger")
    assert td.transform is not None
    df = pd.DataFrame(
        {
            "date": ["2026-07-31", "2026-07-31", "2026-08-01"],
            "symbol": ["000009.SZ", "000506.SZ", "000009.SZ"],
        }
    )
    out = td.transform(df)
    assert out.loc[out["date"] == "2026-07-31", "rank"].tolist() == [1, 2]
    assert out.loc[out["date"] == "2026-08-01", "rank"].tolist() == [1]


def test_block_trade_rank_transform_shared_with_dragon_tiger():
    td = next(t for t in TABLES if t.name == "block_trade")
    assert td.transform is not None
    df = pd.DataFrame({"date": ["2026-07-31", "2026-07-31"], "symbol": ["a", "b"]})
    out = td.transform(df)
    assert out["rank"].tolist() == [1, 2]


def test_rank_transform_does_not_overwrite_existing_rank():
    td = next(t for t in TABLES if t.name == "dragon_tiger")
    df = pd.DataFrame({"date": ["2026-07-31"], "symbol": ["a"], "rank": [5]})
    out = td.transform(df)
    assert out["rank"].tolist() == [5]


# ==================== tushare: 涨跌停四张表 ====================
# 假数据取自真实 pro.limit_list_d(trade_date="20260803") 返回的真实几行
# （000037.SZ 涨停、000571.SZ 涨停炸板过一次、002199.SZ 跌停），不是构造的。


def _real_limit_list_d_sample() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": ["20260803", "20260803", "20260803"],
            "ts_code": ["000037.SZ", "000571.SZ", "002199.SZ"],
            "industry": ["电力", "煤炭开采", "元件"],
            "name": ["深南电A", "新大洲A", "东晶电子"],
            "close": [10.08, 4.61, 12.3],
            "pct_chg": [10.04, 10.0, -10.02],
            "amount": [366879168.0, 2.5e8, 257367121.0],
            "limit_amount": [None, None, None],
            "float_mv": [3416194152.0, 5250249000.0, 2840464743.9],
            "total_mv": [6075846927.36, 5.3e9, 2994341064.9],
            "turnover_ratio": [11.06, 5.37, 8.95],
            "fd_amount": [79876944.0, None, 11406823.0],
            "first_time": ["095800", "130657", None],
            "last_time": ["095800", "140630", "133451"],
            "open_times": [0, 1, 1],
            "up_stat": ["1/1", "1/1", None],
            "limit_times": [1.0, 1.0, None],
            "limit": ["U", "U", "D"],
        }
    )


def test_ts_limit_data_maps_all_three_limit_types():
    pro = _FakePro(limit_list_d=_real_limit_list_d_sample())
    out = TS_FETCHERS["limit_data"](None, pro, "2026-08-03", "2026-08-03", None, None)
    assert set(out["symbol"]) == {"000037.SZ", "000571.SZ", "002199.SZ"}
    by_symbol = out.set_index("symbol")
    assert by_symbol.loc["000037.SZ", "limit_type"] == "up"
    assert by_symbol.loc["002199.SZ", "limit_type"] == "down"
    assert by_symbol.loc["000037.SZ", "date"] == "2026-08-03"
    assert by_symbol.loc["000037.SZ", "turnover_rate"] == 11.06
    assert by_symbol.loc["000037.SZ", "float_mkt_cap"] == 3416194152.0
    assert by_symbol.loc["000037.SZ", "_source"] == "tushare"


def test_ts_limit_up_pool_only_keeps_u_rows_and_renames_time_columns():
    pro = _FakePro(limit_list_d=_real_limit_list_d_sample())
    out = TS_FETCHERS["limit_up_pool"](
        None, pro, "2026-08-03", "2026-08-03", None, None
    )
    assert set(out["symbol"]) == {"000037.SZ", "000571.SZ"}
    row = out.set_index("symbol").loc["000037.SZ"]
    assert row["first_limit_time"] == "095800"
    assert row["last_limit_time"] == "095800"
    assert row["pool_type"] == "today"
    assert pd.isna(row["limit_reason"])


def test_ts_limit_down_pool_only_keeps_d_rows_and_uses_last_time():
    pro = _FakePro(limit_list_d=_real_limit_list_d_sample())
    out = TS_FETCHERS["limit_down_pool"](
        None, pro, "2026-08-03", "2026-08-03", None, None
    )
    assert list(out["symbol"]) == ["002199.SZ"]
    row = out.iloc[0]
    assert row["limit_time"] == "133451"
    assert row["turnover_rate"] == 8.95


def test_ts_limit_stats_counts_by_limit_type():
    pro = _FakePro(limit_list_d=_real_limit_list_d_sample())
    out = TS_FETCHERS["limit_stats"](None, pro, "2026-08-03", "2026-08-03", None, None)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["date"] == "2026-08-03"
    assert row["limit_up_count"] == 2
    assert row["limit_down_count"] == 1
    assert row["break_upboard_count"] == 0
    assert row["break_downboard_count"] == 0  # 已知缺口，恒为 0，见文件头注释


def test_ts_limit_stats_break_upboard_counts_z_rows():
    """Z（炸板）单独算一类，不是漏掉的第三种状态。"""
    sample = _real_limit_list_d_sample()
    sample.loc[1, "limit"] = "Z"  # 000571.SZ 改成炸板而不是涨停封住
    pro = _FakePro(limit_list_d=sample)
    out = TS_FETCHERS["limit_stats"](None, pro, "2026-08-03", "2026-08-03", None, None)
    row = out.iloc[0]
    assert row["limit_up_count"] == 1
    assert row["break_upboard_count"] == 1


# ==================== akshare: dragon_tiger ====================


def test_ak_dragon_tiger_maps_real_columns_and_fixes_code_to_symbol():
    """真实验证过的列名（见文件头）：旧 adapter 把"代码"重命名为"code"，这里
    直接改名为 schema 要求的 "symbol"。"""

    def _fake_stock_lhb_detail_em(start_date, end_date):
        assert start_date == end_date == "20260731"
        return pd.DataFrame(
            {
                "序号": [1],
                "代码": ["000009"],
                "名称": ["中国宝安"],
                "上榜日": ["2026-07-31"],
                "收盘价": [7.87],
                "涨跌幅": [10.07],
                "龙虎榜净买额": [362524400.0],
                "龙虎榜买入额": [519859200.0],
                "龙虎榜卖出额": [157334800.0],
                "上榜原因": ["连续三个交易日内，涨幅偏离值累计达到20%的证券"],
            }
        )

    _install_fake_akshare(stock_lhb_detail_em=_fake_stock_lhb_detail_em)
    out = AK_FETCHERS["dragon_tiger"](None, "2026-07-31", "2026-07-31", None, None)
    row = out.iloc[0]
    assert row["symbol"] == "000009.SZ"
    assert row["date"] == "2026-07-31"
    assert row["buy_amount"] == 519859200.0
    assert row["sell_amount"] == 157334800.0
    assert row["net_amount"] == 362524400.0
    assert row["_source"] == "akshare"


# ==================== akshare: dragon_tiger_detail（两段式） ====================


def test_ak_dragon_tiger_detail_two_stage_orchestration():
    def _fake_stock_lhb_detail_em(start_date, end_date):
        return pd.DataFrame({"代码": ["000009"], "上榜日": ["2026-07-31"]})

    def _fake_stock_lhb_stock_detail_em(symbol, date, flag):
        assert symbol == "000009"
        assert date == "20260731"
        assert flag in ("买入", "卖出")
        return pd.DataFrame(
            {
                "序号": [1],
                "交易营业部名称": ["国信证券股份有限公司深圳泰然九路证券营业部"],
                "买入金额": [326588100.0],
                "卖出金额": [15125521.0],
                "净额": [311462600.0],
            }
        )

    _install_fake_akshare(
        stock_lhb_detail_em=_fake_stock_lhb_detail_em,
        stock_lhb_stock_detail_em=_fake_stock_lhb_stock_detail_em,
    )
    out = AK_FETCHERS["dragon_tiger_detail"](
        None, "2026-07-31", "2026-07-31", None, None
    )
    assert len(out) == 2  # 买入 + 卖出 两次调用各一行
    assert set(out["type"]) == {"买入", "卖出"}
    assert (out["symbol"] == "000009.SZ").all()
    assert (out["date"] == "2026-07-31").all()
    assert (out["broker"] == "国信证券股份有限公司深圳泰然九路证券营业部").all()
    assert (out["buy_amount"] == 326588100.0).all()
    assert (out["net_amount"] == 311462600.0).all()


def test_ak_dragon_tiger_detail_filters_stage1_symbols_by_requested_symbols():
    calls = []

    def _fake_stock_lhb_detail_em(start_date, end_date):
        return pd.DataFrame(
            {"代码": ["000009", "000506"], "上榜日": ["2026-07-31"] * 2}
        )

    def _fake_stock_lhb_stock_detail_em(symbol, date, flag):
        calls.append(symbol)
        return pd.DataFrame(
            {
                "交易营业部名称": ["x"],
                "买入金额": [1.0],
                "卖出金额": [1.0],
                "净额": [0.0],
            }
        )

    _install_fake_akshare(
        stock_lhb_detail_em=_fake_stock_lhb_detail_em,
        stock_lhb_stock_detail_em=_fake_stock_lhb_stock_detail_em,
    )
    AK_FETCHERS["dragon_tiger_detail"](
        None, "2026-07-31", "2026-07-31", ["000009.SZ"], None
    )
    assert set(calls) == {"000009"}


# ==================== akshare: block_deal_summary ====================


def test_ak_block_deal_summary_maps_real_columns_and_filters_by_date():
    def _fake_stock_dzjy_sctj():
        return pd.DataFrame(
            {
                "序号": [1, 2],
                "交易日期": ["2026-08-04", "2026-07-01"],
                "上证指数": [3822.28, 3700.0],
                "上证指数涨跌幅": [0.33, -0.1],
                "大宗交易成交总额": [727955100.0, 1.0],
                "溢价成交总额": [23526800.0, 0.0],
                "溢价成交总额占比": [3.23, 0.0],
                "折价成交总额": [567355000.0, 1.0],
                "折价成交总额占比": [77.94, 100.0],
            }
        )

    _install_fake_akshare(stock_dzjy_sctj=_fake_stock_dzjy_sctj)
    out = AK_FETCHERS["block_deal_summary"](
        None, "2026-08-01", "2026-08-04", None, None
    )
    assert len(out) == 1
    row = out.iloc[0]
    assert row["date"] == "2026-08-04"
    assert row["index_close"] == 3822.28
    assert row["index_change_pct"] == 0.33
    assert row["total_amount"] == 727955100.0
    assert row["premium_amount"] == 23526800.0
    assert row["premium_ratio"] == 3.23
    assert row["discount_amount"] == 567355000.0
    assert row["discount_ratio"] == 77.94
    assert row["_source"] == "akshare"


# ==================== akshare: block_trade ====================


def test_ak_block_trade_uses_a_gu_category_not_stock_code():
    """回归测试：旧 adapter 把股票代码当 symbol 参数传给
    ak.stock_dzjy_mrmx()——真实语义是证券类别，传股票代码会 KeyError（见
    文件头 bug 说明 1）。这里验证固定传 "A股"。"""

    captured = {}

    def _fake_stock_dzjy_mrmx(symbol, start_date, end_date):
        captured["symbol"] = symbol
        captured["start_date"] = start_date
        captured["end_date"] = end_date
        return pd.DataFrame(
            {
                "序号": [1, 2],
                "交易日期": ["2026-07-09", "2026-07-15"],
                "证券代码": ["000001", "600000"],
                "证券简称": ["平安银行", "浦发银行"],
                "涨跌幅": [-1.04, 0.29],
                "收盘价": [10.49, 10.21],
                "成交价": [10.49, 10.21],
                "折溢率": [0.0, 0.0],
                "成交量": [8867200, 2000000],
                "成交额": [93016900.0, 20420000.0],
                "成交额/流通市值": [0.045694, 0.577287],
                "买方营业部": ["机构专用", "华鑫证券营业部"],
                "卖方营业部": ["机构专用", "华鑫证券营业部"],
            }
        )

    _install_fake_akshare(stock_dzjy_mrmx=_fake_stock_dzjy_mrmx)
    out = AK_FETCHERS["block_trade"](None, "2026-07-01", "2026-07-31", None, None)
    assert captured["symbol"] == "A股"
    assert set(out["symbol"]) == {"000001.SZ", "600000.SH"}
    assert out["trade_count"].isna().all()
    assert (out["_source"] == "akshare").all()


def test_ak_block_trade_filters_by_requested_symbols_locally():
    def _fake_stock_dzjy_mrmx(symbol, start_date, end_date):
        return pd.DataFrame(
            {
                "交易日期": ["2026-07-09", "2026-07-15"],
                "证券代码": ["000001", "600000"],
                "证券简称": ["平安银行", "浦发银行"],
                "涨跌幅": [0.0, 0.0],
                "收盘价": [1.0, 1.0],
                "成交价": [1.0, 1.0],
                "折溢率": [0.0, 0.0],
                "成交量": [1, 1],
                "成交额": [1.0, 1.0],
                "成交额/流通市值": [0.0, 0.0],
                "买方营业部": ["a", "b"],
                "卖方营业部": ["a", "b"],
            }
        )

    _install_fake_akshare(stock_dzjy_mrmx=_fake_stock_dzjy_mrmx)
    out = AK_FETCHERS["block_trade"](
        None, "2026-07-01", "2026-07-31", ["000001.SZ"], None
    )
    assert set(out["symbol"]) == {"000001.SZ"}

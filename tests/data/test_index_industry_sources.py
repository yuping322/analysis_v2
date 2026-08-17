"""index_industry 域 Source FETCHERS 的离线测试——不需要真实凭证/网络。

只验证字段重命名/单位换算逻辑本身：构造一个模拟 tushare/akshare SDK 原始
返回列名的假 DataFrame（真实列名来自本轮真实 API 调用记录，见
data/sources/_tushare_index_industry.py / _akshare_index_industry.py
头部注释），喂给 FETCHERS 里的函数，检查输出列名/值是否符合
schemas/contracts/index_industry.py 里对应 TableDef 的 schema。
"""

from __future__ import annotations

import sys
import types

import pandas as pd
import pytest

from analysis_v2.data.sources._akshare_index_industry import FETCHERS as AK_FETCHERS
from analysis_v2.data.sources._tushare_index_industry import FETCHERS as TS_FETCHERS
from analysis_v2.schemas.contracts.index_industry import TABLES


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


# ==================== tushare: index_daily ====================


def test_ts_index_daily_renames_real_columns():
    """真实验证过的列名（见文件头注释）：ts_code/trade_date/vol -> index_code/date/volume。"""
    raw = pd.DataFrame(
        {
            "ts_code": ["000001.SH"],
            "trade_date": ["20260731"],
            "close": [3832.26],
            "open": [3833.54],
            "high": [3847.09],
            "low": [3822.37],
            "pre_close": [3804.69],
            "change": [27.57],
            "pct_chg": [0.72],
            "vol": [597529427.0],
            "amount": [1187682000.0],
        }
    )
    pro = _FakePro(index_daily=raw)
    out = TS_FETCHERS["index_daily"](
        None, pro, "2026-07-01", "2026-07-31", ["000001.SH"], None
    )
    assert out.loc[0, "index_code"] == "000001.SH"
    assert out.loc[0, "date"] == "2026-07-31"
    assert out.loc[0, "volume"] == 597529427.0
    assert out.loc[0, "_source"] == "tushare"
    assert list(out.columns) == [
        "index_code",
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "_source",
    ]


# ==================== tushare: index_components / index_weight ====================


def _index_weight_raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "index_code": ["399300.SZ", "399300.SZ"],
            "con_code": ["300750.SZ", "600519.SH"],
            "trade_date": ["20260731", "20260731"],
            "weight": [4.012, 3.239],
        }
    )


def test_ts_index_components_drops_weight_column():
    pro = _FakePro(index_weight=_index_weight_raw())
    out = TS_FETCHERS["index_components"](
        None, pro, "2026-07-31", "2026-07-31", ["399300.SZ"], None
    )
    assert list(out.columns) == ["index_code", "date", "symbol", "_source"]
    assert set(out["symbol"]) == {"300750.SZ", "600519.SH"}
    assert out.loc[0, "date"] == "2026-07-31"


def test_ts_index_weight_keeps_weight_as_percentage_points():
    """真实验证：weight 是百分数点（如 4.012 = 4.012%），不做换算。"""
    pro = _FakePro(index_weight=_index_weight_raw())
    out = TS_FETCHERS["index_weight"](
        None, pro, "2026-07-31", "2026-07-31", ["399300.SZ"], None
    )
    assert out.loc[out["symbol"] == "300750.SZ", "weight"].iloc[0] == 4.012


# ==================== tushare: index_minute ====================


def test_ts_index_minute_splits_date_and_time():
    raw = pd.DataFrame(
        {
            "ts_code": ["000001.SH"],
            "trade_time": ["2026-07-31 09:35:00"],
            "open": [3830.0],
            "high": [3832.0],
            "low": [3829.0],
            "close": [3831.0],
            "vol": [1000.0],
            "amount": [500000.0],
        }
    )
    pro = _FakePro(stk_mins=raw)
    out = TS_FETCHERS["index_minute"](
        None, pro, "2026-07-31", "2026-07-31", ["000001.SH"], None
    )
    assert out.loc[0, "index_code"] == "000001.SH"
    assert out.loc[0, "date"] == "2026-07-31"
    assert out.loc[0, "time"] == "09:35:00"
    assert out.loc[0, "freq"] == "5min"
    assert pd.isna(out.loc[0, "avg_price"])


# ==================== tushare: index_monthly / index_weekly ====================


def test_ts_index_monthly_and_weekly_rename_shared_columns():
    raw = pd.DataFrame(
        {
            "ts_code": ["000001.SH"],
            "trade_date": ["20260731"],
            "open": [3800.0],
            "high": [3850.0],
            "low": [3790.0],
            "close": [3832.0],
            "vol": [1000.0],
            "amount": [500.0],
        }
    )
    pro = _FakePro(index_monthly=raw, index_weekly=raw)
    for table in ("index_monthly", "index_weekly"):
        out = TS_FETCHERS[table](
            None, pro, "2026-07-01", "2026-07-31", ["000001.SH"], None
        )
        assert out.loc[0, "index_code"] == "000001.SH"
        assert out.loc[0, "date"] == "2026-07-31"
        assert out.loc[0, "_source"] == "tushare"


# ==================== tushare: index_spot ====================


def test_ts_index_spot_keeps_only_latest_date_per_index():
    raw = pd.DataFrame(
        {
            "ts_code": ["000001.SH", "000001.SH"],
            "trade_date": ["20260730", "20260731"],
            "close": [3804.69, 3832.26],
            "open": [3812.11, 3833.54],
            "high": [3839.34, 3847.09],
            "low": [3767.50, 3822.37],
            "pre_close": [3828.47, 3804.69],
            "change": [-23.78, 27.57],
            "pct_chg": [-0.62, 0.72],
            "vol": [592298923.0, 597529427.0],
            "amount": [1106477000.0, 1187682000.0],
        }
    )
    pro = _FakePro(index_daily=raw)
    out = TS_FETCHERS["index_spot"](None, pro, None, None, ["000001.SH"], None)
    assert len(out) == 1
    assert out.loc[0, "date"] == "2026-07-31"
    assert out.loc[0, "close"] == 3832.26
    assert pd.isna(out.loc[0, "name"])


# ==================== tushare: industry ====================


def test_ts_industry_uses_index_member_all_when_available():
    """真实验证过的列名：l1_code/l1_name/l2_code/l2_name/l3_code/l3_name/..."""
    memb = pd.DataFrame(
        {
            "l1_code": ["801780.SI"],
            "l1_name": ["银行"],
            "l2_code": ["801783.SI"],
            "l2_name": ["股份制银行Ⅱ"],
            "l3_code": ["857831.SI"],
            "l3_name": ["股份制银行Ⅲ"],
            "ts_code": ["000001.SZ"],
            "in_date": ["19910403"],
            "out_date": [None],
        }
    )
    pro = _FakePro(index_member_all=memb)
    out = TS_FETCHERS["industry"](None, pro, None, None, ["000001.SZ"], None)
    row = out.iloc[0]
    assert row["industry_l1"] == "银行"
    assert row["industry_l2"] == "股份制银行Ⅱ"
    assert row["industry_l3"] == "股份制银行Ⅲ"
    assert row["source"] == "tushare"
    assert row["_source"] == "tushare"


def test_ts_industry_falls_back_to_stock_basic_when_member_all_empty():
    pro = _FakePro(
        index_member_all=pd.DataFrame(),
        stock_basic=pd.DataFrame({"ts_code": ["000001.SZ"], "industry": ["银行"]}),
    )
    out = TS_FETCHERS["industry"](None, pro, None, None, ["000001.SZ"], None)
    row = out.iloc[0]
    assert row["industry_l1"] == "银行"
    assert row["source"] == "tushare_stock_basic"


def test_industry_fetch_date_transform_fills_missing():
    td = next(t for t in TABLES if t.name == "industry")
    assert td.transform is not None
    df = pd.DataFrame({"symbol": ["000001.SZ"], "industry_l1": ["银行"]})
    out = td.transform(df)
    assert out["fetch_date"].notna().all()


# ==================== tushare: industry_daily ====================


def test_ts_industry_daily_renames_and_drops_extra_columns():
    raw = pd.DataFrame(
        {
            "ts_code": ["801780.SI"],
            "trade_date": ["20260731"],
            "name": ["银行"],
            "open": [1000.0],
            "high": [1010.0],
            "low": [990.0],
            "close": [1005.0],
            "vol": [1234.0],
            "amount": [5678.0],
            "pct_change": [0.5],
            "pe": [12.3],  # 不在 schema 里，应被丢弃
            "float_mv": [999.0],  # 同上
        }
    )
    pro = _FakePro(sw_daily=raw)
    out = TS_FETCHERS["industry_daily"](
        None, pro, "2026-07-01", "2026-07-31", None, None
    )
    assert out.loc[0, "industry_code"] == "801780.SI"
    assert out.loc[0, "industry_name"] == "银行"
    assert out.loc[0, "change_pct"] == 0.5
    assert "pe" not in out.columns
    assert "float_mv" not in out.columns


# ==================== akshare: index_daily ====================


def test_ak_index_daily_uses_sina_no_amount():
    def _fake_stock_zh_index_daily(symbol):
        assert symbol == "sh000001"
        return pd.DataFrame(
            {
                "date": ["2026-07-31", "2026-08-03"],
                "open": [3833.5, 3812.6],
                "high": [3847.1, 3827.6],
                "low": [3822.4, 3797.6],
                "close": [3832.3, 3809.7],
                "volume": [59752942700, 52451696000],
            }
        )

    _install_fake_akshare(stock_zh_index_daily=_fake_stock_zh_index_daily)
    out = AK_FETCHERS["index_daily"](
        None, "2026-07-31", "2026-08-03", ["000001.SH"], None
    )
    assert set(out["index_code"]) == {"000001.SH"}
    assert out["amount"].isna().all()
    assert out.loc[out["date"] == "2026-07-31", "close"].iloc[0] == 3832.3
    assert (out["_source"] == "akshare_sina").all()


# ==================== akshare: index_components ====================


def test_ak_index_components_guesses_exchange_suffix():
    def _fake_index_stock_cons(symbol):
        assert symbol == "000300"
        return pd.DataFrame(
            {
                "品种代码": ["600118", "002532"],
                "品种名称": ["中国卫星", "天山铝业"],
                "纳入日期": ["2026-06-15", "2026-06-15"],
            }
        )

    _install_fake_akshare(index_stock_cons=_fake_index_stock_cons)
    out = AK_FETCHERS["index_components"](None, None, "2026-08-04", ["000300.SH"], None)
    assert set(out["symbol"]) == {"600118.SH", "002532.SZ"}
    assert (out["index_code"] == "000300.SH").all()
    assert (out["date"] == "2026-08-04").all()

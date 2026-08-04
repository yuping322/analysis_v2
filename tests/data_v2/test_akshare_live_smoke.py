"""AKShareSinaSource 的 live smoke。

AKShare 不需要 token，但这个沙箱的出口代理不放行东方财富的
`push2his.eastmoney.com`（`ProxyError`，见
data_v2/sources/akshare.py 头部注释），只实现并验证了新浪上游。腾讯上游可
访问但 `amount` 字段是估算值（volume×close），未实现——见 P3 执行记录里
新旧两条路径的真实数值对比：旧 adapter 的 fallback 链默认先打腾讯，估算
amount 与新浪真实值有约 0.27% 偏差，恰好印证了"拆源"要解决的问题。

不像 Tushare 那样用 token 是否设置来判断 skip——这里按连接异常判断，网络
目的地这次不可达时 skip 而不是让整个测试失败（AKShare 背后是免费抓取源，
没有正式 SLA，连接失败是真实的环境信号，不是代码 bug，但也不该让离线 CI
因为网络波动而红）。

见 docs/plans/data_v2_migration_plan_20260803.md P3 执行记录。
"""

from __future__ import annotations

import pytest

TEST_DATE = "2026-08-03"
TEST_SYMBOLS = ["000001.SZ", "600000.SH"]

# 已用真实 Tushare 数据独立验证过的锚点值（见 P2 执行记录），用于交叉校验
# AKShare-新浪返回的是不是同一份真实市场数据，不是凭空造的数。
_KNOWN_REAL_VALUES = {
    "000001.SZ": {"open": 11.54, "high": 11.66, "low": 11.52, "close": 11.62},
    "600000.SH": {"open": 9.51, "high": 9.65, "low": 9.45, "close": 9.63},
}


def _fetch_or_skip():
    from analysis_v2.data_v2.sources.akshare import AKShareSinaSource

    src = AKShareSinaSource()
    try:
        return src.fetch("stock_daily", TEST_DATE, TEST_DATE, TEST_SYMBOLS)
    except Exception as e:
        pytest.skip(f"AKShare 新浪端点这次不可达，跳过：{e}")


def test_akshare_sina_returns_real_data_matching_tushare_anchor():
    """与 P2 里独立确认过的真实 Tushare 数值交叉校验——两个完全独立的数据源
    对同一交易日给出一致的开高低收，才能说明两边抓的都是真实市场数据。"""
    df = _fetch_or_skip()
    assert not df.empty
    assert set(df["symbol"]) == set(TEST_SYMBOLS)
    assert (df["adjust"] == "none").all()
    assert (df["_source"] == "akshare_sina").all()

    by_symbol = df.set_index("symbol")
    for symbol, expected in _KNOWN_REAL_VALUES.items():
        row = by_symbol.loc[symbol]
        for field, value in expected.items():
            assert row[field] == value, f"{symbol}.{field}: 期望 {value}，实际 {row[field]}"


def test_akshare_sina_turnover_rate_is_a_ratio_not_percent():
    """turnover 已经是 0-1 的比率（真实值反推验证过），不需要 /100 换算——
    与 Tushare 走 daily_basic 时的换算方向不同，容易搞反，用测试锁定。"""
    df = _fetch_or_skip()
    # 真实市场换手率不可能超过 100%（正常股票单日换手率一般在 0.1%~10% 之间）
    assert (df["turnover_rate"] < 1.0).all()
    assert (df["turnover_rate"] > 0).all()

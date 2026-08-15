"""回测拿不到价格时必须报错，不能产出全 0 的"成功"报告。

背景（实测，见 docs/reference/data_sync_runbook.md §10）：

`backtest run --mode single` 会输出 `trades: 0`、所有指标 0.00%、退出码 0 的
`summary.json`，`data/` 目录为空——跟"跑完了，收益恰好为零"完全无法区分。

已核实**不是上游缺因子**：同一批 symbol/日期，`FactorAPI().get_factors()`
能拿到 264 日 × 3 只、792 个非空因子值。空的是**价格**：同一个
`SessionDataSource` 实例，`get_factors` 之前 `get_stock_daily` 返回 261 行，
之后返回 0 行（`session_cache.py` 的负缓存命中空表就直接返回，不重载）。

负缓存本身的修复是独立议题；这里锁住的是"不静默"这条底线。
"""

from __future__ import annotations

import ast
import pathlib

import pandas as pd

from analysis_v2.cli_commands.backtest import _ohlcv_is_unusable

_BACKTEST_PY = (
    pathlib.Path(__file__).resolve().parent.parent
    / "analysis_v2"
    / "cli_commands"
    / "backtest.py"
)


def test_empty_ohlcv_is_reported_as_unusable(capsys):
    """空价格面板 → 返回 True（调用方据此退出），并打印可操作原因。"""
    assert _ohlcv_is_unusable(pd.DataFrame(), ["000001.SZ"], "2025-01-01", "2025-12-31")

    out = capsys.readouterr().out
    assert "没取到收盘价" in out
    # 必须点明"这不是收益为零"——这正是原来最容易被误读的地方
    assert "收益为零" in out
    assert "data sync" in out, "报错里要给出可执行的下一步"


def test_nonempty_ohlcv_passes_through(capsys):
    """有价格就不该拦——护栏不能反过来把正常回测挡掉。"""
    ohlcv = pd.DataFrame(
        {"000001.SZ": [10.0, 10.5]},
        index=pd.to_datetime(["2025-01-02", "2025-01-03"]),
    )
    assert not _ohlcv_is_unusable(ohlcv, ["000001.SZ"], "2025-01-01", "2025-12-31")
    assert capsys.readouterr().out == "", "正常路径不该打印任何东西"


def test_none_ohlcv_is_unusable(capsys):
    """None 与空 DataFrame 同等对待。"""
    assert _ohlcv_is_unusable(None, ["000001.SZ"], "2025-01-01", "2025-12-31")
    assert "没取到收盘价" in capsys.readouterr().out


def test_every_ohlcv_construction_site_is_guarded():
    """门禁：每一处构造 `ohlcv` 的地方后面都必须紧跟护栏。

    这段"逐 symbol 取 close → concat"的代码在 backtest.py 里复制了 5 份
    （single/batch/compare/compare-cmd/walkforward），**每一份都有同样的
    静默风险**。只修一处等于没修，所以用 AST 数一遍：
    赋值给 `ohlcv` 的语句有几条，`_ohlcv_is_unusable` 就要被调用几次。
    """
    tree = ast.parse(_BACKTEST_PY.read_text(encoding="utf-8"))

    assigns = sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "ohlcv" for t in node.targets
        )
    )
    guards = sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_ohlcv_is_unusable"
    )

    assert assigns > 0, "没找到 ohlcv 赋值，测试本身失效了"
    assert guards == assigns, (
        f"{assigns} 处构造 ohlcv，但只有 {guards} 处加了护栏——"
        "漏掉的那些模式会继续产出全 0 的'成功'报告"
    )

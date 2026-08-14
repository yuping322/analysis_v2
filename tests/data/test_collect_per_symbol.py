"""逐 symbol 取数的失败隔离——一只票挂掉不能连坐整批。

真实事故（2026-08-14，见 docs/reference/data_sync_runbook.md §9.5）：
用 akshare 回补 40 只 HS300 成分股，拆成 5 批 × 8 只顺序跑，前两批都是

    WARNING table=stock_daily: 一批（8 个 symbol）重试耗尽后仍失败:
        ('Connection aborted.', ConnectionResetError(104, 'Connection reset by peer'))
    Sync complete: 0 ok, 1 fail

8 只一只没落盘。原因不是 8 只全都拉不到，而是
`data/sources/akshare.py::_fetch_stock_daily` 的循环没有 per-symbol 兜底，
而上层 `engine.py::download_and_write` 是「**先整批 fetch 完再一次性
write**」——循环里任意一次抛异常，前面已经成功取到的 symbol 全部作废。
按实测 4.9s/symbol、默认 batch_size=500 算，倒数第二只报错等于丢掉
40 分钟的成功请求，而重试还是整批重来。

本文件锁的是 `collect_per_symbol` 的三条语义：部分失败要留下成功的部分、
要打日志（不静默）、全部失败才抛。不联网。
"""

from __future__ import annotations

import logging

import pytest

from analysis_v2.data._error import collect_per_symbol


def test_partial_failure_keeps_successful_symbols():
    """中间一只抛异常，前后成功的都要留下——这正是事故里丢掉的东西。"""

    reset = ConnectionError("Connection reset by peer")

    def fetch_one(symbol: str) -> str:
        if symbol == "BAD":
            raise reset
        return f"data:{symbol}"

    got = collect_per_symbol(["A", "BAD", "B"], fetch_one, table="stock_daily")

    assert got == ["data:A", "data:B"], "失败的那只把整批连坐了"


def test_partial_failure_is_logged(caplog):
    """不静默：日志要写清失败了几只、是哪几只、什么错。"""

    reset = ConnectionError("Connection reset by peer")

    def fetch_one(symbol: str) -> str:
        if symbol == "BAD":
            raise reset
        return symbol

    with caplog.at_level(logging.WARNING):
        collect_per_symbol(["A", "BAD"], fetch_one, table="stock_daily")

    msgs = [r.getMessage() for r in caplog.records]
    assert any("stock_daily" in m and "BAD" in m for m in msgs), (
        f"没有点名失败的 symbol：{msgs}"
    )
    assert any("1/2" in m for m in msgs), f"没有给出失败/总数：{msgs}"


def test_all_failed_raises_first_exception():
    """全挂才抛——保住上层 `is_retryable()` 分类和「所有批次都失败才上抛」。"""

    first = ConnectionError("first")

    second = ConnectionError("second")

    def fetch_one(symbol: str) -> str:
        raise first if symbol == "A" else second

    with pytest.raises(ConnectionError) as exc:
        collect_per_symbol(["A", "B"], fetch_one, table="stock_daily")

    assert exc.value is first, "抛的不是第一个异常，上层看到的错因会漂移"


def test_none_means_no_data_not_failure(caplog):
    """返回 None 是"这只没数据"，不是错误——不该进失败计数，也不该打警告。"""

    with caplog.at_level(logging.WARNING):
        got = collect_per_symbol(
            ["A", "B"], lambda sym: None if sym == "A" else sym, table="t"
        )

    assert got == ["B"]
    assert not caplog.records, "没数据被误报成失败了"


def test_all_none_returns_empty_without_raising():
    """整批都没数据 ≠ 整批失败：返回空列表，不抛。"""
    assert collect_per_symbol(["A", "B"], lambda _sym: None, table="t") == []


def test_empty_symbols_is_noop():
    assert collect_per_symbol(None, lambda sym: sym, table="t") == []
    assert collect_per_symbol([], lambda sym: sym, table="t") == []


def test_no_akshare_per_symbol_loop_lacks_isolation():
    """门禁：`data/sources/` 里逐 symbol 取数的循环必须走 `collect_per_symbol`。

    裸的 `for symbol in symbols or []:` 就是事故现场那种写法——单只失败连坐
    整批。新增取数实现时很容易照抄旁边的老写法，靠这条静态检查拦住。
    """
    import ast
    import pathlib

    sources = (
        pathlib.Path(__file__).resolve().parents[2] / "analysis_v2" / "data" / "sources"
    )
    offenders: list[str] = []

    for path in sorted(sources.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
        for node in ast.walk(tree):
            if not isinstance(node, ast.For):
                continue
            # 只认 `for symbol in symbols ...` 这一种形状
            if not (isinstance(node.target, ast.Name) and node.target.id == "symbol"):
                continue
            names = {n.id for n in ast.walk(node.iter) if isinstance(n, ast.Name)}
            if "symbols" not in names:
                continue
            # 只管**取数**循环。`mootdx.py` 的 subscribe/unsubscribe 也逐 symbol
            # 循环，但那是往本地 dict 里登记/注销回调，不发请求、不攒结果——
            # 没有"取到一半失败"这回事，套 collect_per_symbol 反而是噪音。
            # 判据：循环体里有没有 `frames`/`rows` 这类结果累加。
            body_names = {
                n.id
                for stmt in node.body
                for n in ast.walk(stmt)
                if isinstance(n, ast.Name)
            }
            if not body_names & {"frames", "rows"}:
                continue
            offenders.append(f"{path.name}:{node.lineno}")

    assert not offenders, (
        "以下逐 symbol 循环没有失败隔离，单只报错会作废整批已取到的数据：\n  "
        + "\n  ".join(offenders)
        + "\n改成 analysis_v2.data._error.collect_per_symbol(symbols, _fetch_one, table=...)"
    )


def test_akshare_stock_daily_keeps_survivors_when_one_symbol_fails(monkeypatch):
    """端到端：走真实的 `AKShareSinaSource.fetch()`，只把 akshare 换成假的。

    上面几条测的是 `collect_per_symbol` 本身；这条测的是它**真的接在**
    事故现场那条取数路径上——`_fetch_stock_daily` 的循环。第 3 只抛
    `ConnectionResetError`（事故里的真实异常），其余 4 只必须照常落盘。

    修复前这里的表现是：异常直接穿透 `fetch()` 抛出去，`download_and_write`
    的 `write_table` 根本没机会执行，5 只一只不剩。
    """
    import sys
    import types

    import pandas as pd

    calls: list[str] = []
    reset_msg = "Connection reset by peer"

    def fake_daily(symbol, start_date, end_date, adjust):
        calls.append(symbol)
        if symbol.endswith("000003"):
            raise ConnectionError(reset_msg)
        return pd.DataFrame(
            {
                "date": ["2025-01-02", "2025-01-03"],
                "open": [1.0, 1.1],
                "high": [1.2, 1.3],
                "low": [0.9, 1.0],
                "close": [1.1, 1.2],
                "volume": [100, 200],
                "amount": [110.0, 240.0],
                "outstanding_share": [1e8, 1e8],
                "turnover": [0.01, 0.02],
            }
        )

    fake_ak = types.ModuleType("akshare")
    fake_ak.stock_zh_a_daily = fake_daily
    monkeypatch.setitem(sys.modules, "akshare", fake_ak)

    from analysis_v2.data.sources.akshare import AKShareSinaSource

    syms = [f"00000{i}.SZ" for i in range(1, 6)]
    df = AKShareSinaSource().fetch(
        "stock_daily", "2025-01-01", "2025-01-31", syms, adjust="qfq"
    )

    assert len(calls) == 5, "失败那只之后的 symbol 根本没被请求——循环断了"
    assert len(df) == 8, f"期望存活 4 只 × 2 行，实际 {len(df)} 行"
    assert sorted(df["symbol"].unique()) == [
        "000001.SZ",
        "000002.SZ",
        "000004.SZ",
        "000005.SZ",
    ]

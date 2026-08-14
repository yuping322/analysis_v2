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

    def fetch_one(symbol: str) -> str:
        if symbol == "BAD":
            raise ConnectionError("Connection reset by peer")
        return f"data:{symbol}"

    got = collect_per_symbol(["A", "BAD", "B"], fetch_one, table="stock_daily")

    assert got == ["data:A", "data:B"], "失败的那只把整批连坐了"


def test_partial_failure_is_logged(caplog):
    """不静默：日志要写清失败了几只、是哪几只、什么错。"""

    def fetch_one(symbol: str) -> str:
        if symbol == "BAD":
            raise ConnectionError("Connection reset by peer")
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

    def fetch_one(symbol: str) -> str:
        raise first if symbol == "A" else ConnectionError("second")

    with pytest.raises(ConnectionError) as exc:
        collect_per_symbol(["A", "B"], fetch_one, table="stock_daily")

    assert exc.value is first, "抛的不是第一个异常，上层看到的错因会漂移"


def test_none_means_no_data_not_failure(caplog):
    """返回 None 是"这只没数据"，不是错误——不该进失败计数，也不该打警告。"""

    with caplog.at_level(logging.WARNING):
        got = collect_per_symbol(
            ["A", "B"], lambda s: None if s == "A" else s, table="t"
        )

    assert got == ["B"]
    assert not caplog.records, "没数据被误报成失败了"


def test_all_none_returns_empty_without_raising():
    """整批都没数据 ≠ 整批失败：返回空列表，不抛。"""
    assert collect_per_symbol(["A", "B"], lambda s: None, table="t") == []


def test_empty_symbols_is_noop():
    assert collect_per_symbol(None, lambda s: s, table="t") == []
    assert collect_per_symbol([], lambda s: s, table="t") == []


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

"""pandas 3.0 移除/改签名的 API —— 崩溃回归。

这批问题是 2026-08-13 装上 `pandas-stubs` 后由 mypy 报出来的，**此前测试全绿**：
出问题的代码路径一条都没被覆盖，所以"跑通测试"完全看不出来。

两个都是**硬崩溃**，不是行为漂移：

- `DataFrame.stack(dropna=...)`：pandas 3.0 起传这个参数直接
  `ValueError: dropna must be unspecified as the new implementation does not
  introduce rows of NA values`。仓库里 4 处全都传的 `dropna=False`，而新实现
  默认就保留 NaN，所以去掉参数是等价改写（本文件第一个测试锁住这个等价性）。
- `Series.reindex(columns=...)`：`TypeError: Series.reindex() got an unexpected
  keyword argument 'columns'`。这个是 mypy 顺着
  `FactorCache.get_many()` 的联合返回类型 `dict[...] | DataFrame` 推出来的——
  调用方都传了 `return_format="dict"`，运行时拿到的是 dict，所以并没有真的
  崩；已给 `get_many` 加 `Literal` 重载把运行时分支表达成类型分支。

不联网、不读 data_cache。
"""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
# quant-core pins pandas 2.2+, whose opt-in engine became the default in 3.0.
_STACK_OPTIONS = {"future_stack": True} if pd.__version__.startswith("2.") else {}


def test_stack_without_dropna_keeps_nan_rows():
    """去掉 `dropna=False` 必须等价：NaN 行仍然保留。

    这是上面 4 处改写的正确性前提。若某天 pandas 又改回"默认丢 NaN"，
    这条会红，提醒去复查那几个调用点。
    """
    wide = pd.DataFrame(
        {"A": [1.0, np.nan], "B": [np.nan, 4.0]},
        index=pd.to_datetime(["2026-01-01", "2026-01-02"]),
    )
    stacked = wide.stack(**_STACK_OPTIONS)  # noqa: PD013 - 本测试的对象就是 stack 本身
    assert len(stacked) == 4, f"NaN 行被丢了，只剩 {len(stacked)} 行"
    assert int(stacked.isna().sum()) == 2


def test_stack_with_dropna_still_raises():
    """确认这不是"以后可能坏"，而是当前 pandas 上确定会崩。"""
    wide = pd.DataFrame({"A": [1.0]}, index=[0])
    with pytest.raises(ValueError, match="dropna"):
        wide.stack(dropna=False, **_STACK_OPTIONS)  # type: ignore[call-arg]  # noqa: PD013


def test_series_reindex_with_columns_still_raises():
    """`Series.reindex(columns=)` 是硬 TypeError——不是"多传个参数被忽略"。"""
    s = pd.Series([1, 2], index=["x", "y"])
    with pytest.raises(TypeError, match="columns"):
        s.reindex(columns=["x"])  # type: ignore[call-arg]


def test_to_multiindex_survives_nan(tmp_path):
    """`cross_section_ops.to_multiindex` 的实际崩溃点（已修）。

    修复前在 pandas 3.0 上 100% ValueError；这个函数是把 date×symbol 宽表转成
    Context 面板要用的 MultiIndex 形态，属于因子链路的公共入口。
    """
    from analysis_v2.factors.cross_section_ops import to_multiindex

    wide = pd.DataFrame(
        {"A": [1.0, np.nan], "B": [3.0, 4.0]},
        index=pd.to_datetime(["2026-01-01", "2026-01-02"]),
    )
    got = to_multiindex(wide, "x")

    assert list(got.index.names) == ["date", "symbol"]
    assert len(got) == 4, "NaN 行必须保留（原实现显式传的是 dropna=False）"
    assert got["x"].isna().sum() == 1


def test_expression_group_mean_computes_per_date_group_mean():
    """`group_mean` 算子长期静默返回全 NaN（已修）。

    `evaluate_panel_expression` 把 `safe_dict` 填成 MultiIndex **Series**，但
    `_panel_group_mean` 只写了宽表分支（`g.reindex(index=..., columns=...)`）。
    `Series.reindex(columns=)` 是 TypeError，又被函数末尾的
    `except Exception: return pd.Series(np.nan, ...)` 吞掉——于是这个**文档化
    算子**（docs/design/expression_grammar.md）每次调用都返回全 NaN，且没有
    任何日志。`scripts/research/factor_synthesis_scan.py` 里的
    `"{F} - group_mean({F}, industry)"` 一直算的是 NaN。

    语义：每个日期截面内、按 group 求均值。
    """
    from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

    dates = pd.to_datetime(["2026-01-01"] * 3 + ["2026-01-02"] * 3)
    panel = pd.DataFrame(
        {
            "val": [1.0, 3.0, 10.0, 2.0, 4.0, 20.0],
            "ind": [1.0, 1.0, 2.0, 1.0, 1.0, 2.0],
        },
        index=pd.MultiIndex.from_arrays(
            [dates, ["A", "B", "C"] * 2], names=["date", "symbol"]
        ),
    )

    out = evaluate_panel_expression("group_mean(val, ind)", panel)

    assert not out.isna().all(), "全 NaN —— 异常又被静默吞掉了"
    # 01-01: 组1(A,B)=(1+3)/2=2, 组2(C)=10 ; 01-02: 组1=(2+4)/2=3, 组2=20
    assert np.allclose(out.to_numpy(), [2.0, 2.0, 10.0, 3.0, 3.0, 20.0]), (
        f"按日期分组内均值算错了: {out.to_numpy()}"
    )


def test_panel_expression_failure_is_logged(caplog):
    """兜底返回 NaN 时必须留日志——静默是上面那个 bug 藏了这么久的原因。"""
    import logging

    from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

    panel = pd.DataFrame(
        {"val": [1.0]},
        index=pd.MultiIndex.from_arrays(
            [pd.to_datetime(["2026-01-01"]), ["A"]], names=["date", "symbol"]
        ),
    )
    with caplog.at_level(logging.WARNING):
        out = evaluate_panel_expression("group_mean(val, val, val)", panel)

    assert out.isna().all(), "参数个数不对，应当走兜底"
    assert any("面板表达式求值失败" in r.message for r in caplog.records), (
        "兜底成 NaN 却一条日志都没有"
    )


def test_no_source_file_passes_dropna_to_stack():
    """门禁：全仓库禁止再出现 `stack(dropna=...)`。

    它在当前 pandas 上是必崩的写法，而且 4 处里没有一处有测试覆盖——
    靠跑测试发现不了，只能靠这条静态检查守住。
    """
    offenders: list[str] = []
    for path in _REPO_ROOT.rglob("*.py"):
        rel = path.relative_to(_REPO_ROOT)
        if rel.parts[0] not in {"analysis_v2", "scripts", "tests"}:
            continue
        if rel.name == pathlib.Path(__file__).name:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and func.attr == "stack"):
                continue
            offenders.extend(
                f"{rel}:{node.lineno}" for kw in node.keywords if kw.arg == "dropna"
            )

    assert not offenders, (
        "以下位置给 DataFrame.stack() 传了 dropna，pandas 3.0 上会直接 ValueError：\n  "
        + "\n  ".join(offenders)
        + "\n新实现默认保留 NaN，等价写法是直接去掉这个参数。"
    )

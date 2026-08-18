"""因子里 `ctx.<xxx>` 必须真的存在于 `PanelContext` 上。

实测（2026-08-14，清缓存后用真实行情重算因子时暴露）：

    ERROR factor 'np_good_priced' FAILED: 'PanelContext' object has no
          attribute 'daily_sorted'

`ctx.daily_sorted("close")` 在 `news_alpha_factors.py` / `news_structure_factors.py`
里被调用 **10 次，而全仓库没有任何地方定义过 `daily_sorted`**——这 15 个因子
在批算路径上从来没有产出过值，每次都是 AttributeError 被记一行日志然后跳过。

正确写法在同一个仓库里就有现成的（`equity_issuance.py`）：

    close_lag = _rshift(ctx.close, ctx.gl, 252).to_numpy(dtype=float)

即直接用 `ctx.close`（ndarray 属性），不存在 `daily_sorted` 这个中间层。

这类错误跑测试发现不了（没有覆盖），只有真跑批算才炸，而批算把它降级成
一行 ERROR 日志继续跑——所以用静态检查守住。

注意 `dir(PanelContext)` 只能看到类级属性，`__init__` 里 `self.x = ...` 赋的
实例属性看不到，所以这里额外从 `_panel_ctx.py` 的 AST 里把它们收集出来，
否则 `ctx.daily` / `ctx.count` / `ctx.start_date` 会被误报。
"""

from __future__ import annotations

import ast
import pathlib

from analysis_v2.factors._panel_ctx import PanelContext

_FACTORS_DIR = pathlib.Path(__file__).resolve().parents[2] / "analysis_v2" / "factors"
_PANEL_CTX = _FACTORS_DIR / "_panel_ctx.py"


def _known_attrs() -> set[str]:
    """类级属性 + `__init__` 里赋的实例属性。"""
    inst: set[str] = set()
    tree = ast.parse(_PANEL_CTX.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and isinstance(node.ctx, ast.Store)
        ):
            inst.add(node.attr)
    return set(dir(PanelContext)) | inst


def test_no_factor_calls_a_nonexistent_ctx_attribute():
    known = _known_attrs()
    assert "close" in known and "gl" in known, "已知属性收集失败，门禁本身失效了"

    offenders: dict[str, list[str]] = {}
    for path in sorted(_FACTORS_DIR.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "ctx"
                and node.attr not in known
                and not node.attr.startswith("_")
            ):
                offenders.setdefault(node.attr, []).append(
                    f"{path.relative_to(_FACTORS_DIR)}:{node.lineno}"
                )

    assert not offenders, (
        "以下 ctx.<attr> 在 PanelContext 上不存在，对应因子在批算里会直接 "
        "AttributeError 跳过（只留一行 ERROR 日志）：\n  "
        + "\n  ".join(
            f"ctx.{a} — {len(locs)} 处，例 {locs[0]}"
            for a, locs in sorted(offenders.items())
        )
    )


def test_daily_sorted_stays_gone():
    """`daily_sorted` 是这次的具体病例，单独钉一下防止回潮。"""
    hits = [
        f"{p.relative_to(_FACTORS_DIR)}"
        for p in _FACTORS_DIR.rglob("*.py")
        if "daily_sorted" in p.read_text(encoding="utf-8")
    ]
    assert not hits, (
        f"`daily_sorted` 又出现了，但 PanelContext 上从来没有这个方法：{hits}。"
        "取收盘价用 `ctx.close`。"
    )

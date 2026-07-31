"""
因子可达性测试（subprocess 隔离）

对应方案 §3.1:验证 _LAZY_FACTOR_MODULES 中挂载的所有文件 @register 名字
都能在干净解释器里通过 FactorRegistry.get(name) 取到。

**为什么必须 subprocess 隔离**:
本进程如果预先 import 过 analysis_v2.factors.__init__,内部 _LAZY_FACTOR_MODULES
已被遍历过;链式 import 触发的未挂载文件也已"误打误撞"导入。
进程内再烟测,会让"漏挂载"文件假阳绿。subprocess 起新解释器,
让 lazy load 完全由 _LAZY_FACTOR_MODULES 控制,才能反映真实可达性。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
LAZY_MAP_PATH = REPO / "analysis_v2" / "factors" / "__init__.py"

# 已知"预期不可达"或"由其他文件覆盖实现"的因子。
# 修复完成后这些名字仍可能不可达/被覆盖,本测试不在其列。
EXPECTED_UNREACHABLE: frozenset[str] = frozenset(
    {
        # defense_p10p11.py 已不挂载(经审计其 5 个 @register 全部被
        #   f_score/tata ← style_quality.py, cfp/gs_ret_std_20 ← guosheng.py,
        #   fifty_two_week_close_rank ← momentum.py 覆盖)。
        # 这些 canonical 名字仍可达,无需保留在 unreachable 列表。
    }
)


def _probe_in_clean_interpreter(register_name: str) -> dict:
    """子进程: 只 import factors/__init__, 让 lazy load 走完, 然后 FactorRegistry.get(name)."""
    code = (
        "import json\n"
        "from analysis_v2.factors import FactorRegistry\n"
        f"try:\n"
        f"    f = FactorRegistry.get({register_name!r})\n"
        f"    print(json.dumps({{'ok': True, 'module': type(f).__module__}}))\n"
        f"except Exception as e:\n"
        f"    print(json.dumps({{'ok': False, 'err': type(e).__name__ + ': ' + str(e)}}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO,
    )
    if proc.returncode != 0:
        return {"ok": False, "err": f"subprocess crashed: {proc.stderr.strip()}"}
    last_line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    try:
        return json.loads(last_line)
    except json.JSONDecodeError:
        return {"ok": False, "err": f"invalid subprocess output: {proc.stdout!r}"}


def _all_register_names_in_lazy_map() -> list[str]:
    """AST 扫描 _LAZY_FACTOR_MODULES 指向的所有文件,收集 @register 名。"""
    import ast

    src = LAZY_MAP_PATH.read_text()
    tree = ast.parse(src)

    lazy_map: dict[str, str] = {}
    for node in ast.walk(tree):
        # 兼容 AnnAssign(_LAZY_FACTOR_MODULES: dict[...] = {...}) 和 Assign
        target_node = None
        value_node = None
        if isinstance(node, ast.AnnAssign):
            if (
                isinstance(node.target, ast.Name)
                and node.target.id == "_LAZY_FACTOR_MODULES"
            ):
                target_node = node.target
                value_node = node.value
        elif isinstance(node, ast.Assign):
            if (
                len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "_LAZY_FACTOR_MODULES"
            ):
                target_node = node.targets[0]
                value_node = node.value
        if target_node is None or value_node is None:
            continue
        if not isinstance(value_node, ast.Dict):
            continue
        for k, v in zip(value_node.keys, value_node.values, strict=False):
            if (
                isinstance(k, ast.Constant)
                and isinstance(k.value, str)
                and isinstance(v, ast.Constant)
                and isinstance(v.value, str)
            ):
                lazy_map[k.value] = v.value

    # 收集所有 lazy_map 指向的文件（包括子包 __init__ 自动导入的子文件）
    factor_root = REPO / "analysis_v2" / "factors"
    all_modules: set[str] = set()
    for entry_key, target in lazy_map.items():
        # target 形如 ".llm_factors" → module path "analysis_v2.factors.llm_factors"
        if target.startswith("."):
            mod_path = "analysis_v2.factors" + target
        else:
            mod_path = target
        # 尝试解析模块文件
        parts = mod_path.split(".")
        for i in range(len(parts), 0, -1):
            candidate = "/".join(parts[:i]) + ".py"
            full = REPO / candidate
            if full.exists():
                all_modules.add(candidate)
                break
        else:
            # 没找到 .py, 可能是 __init__.py 或子包
            all_modules.add("/".join(parts) + "/__init__.py")

    # 扫描这些文件的 @register 名
    reg_names: list[str] = []
    seen: set[str] = set()
    for rel in sorted(all_modules):
        full = REPO / rel
        if not full.exists():
            continue
        try:
            tree = ast.parse(full.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for dec in node.decorator_list:
                call = (
                    dec
                    if isinstance(dec, ast.Call)
                    else (
                        dec.value
                        if isinstance(dec, ast.Attribute)
                        and isinstance(dec.value, ast.Call)
                        else None
                    )
                )
                if (
                    call
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "register"
                    and call.args
                    and isinstance(call.args[0], ast.Constant)
                    and isinstance(call.args[0].value, str)
                ):
                    name = call.args[0].value
                    if name not in seen:
                        seen.add(name)
                        reg_names.append(name)
    return reg_names


import random

# 全量 1148 个 subprocess 太慢(每个 ~1.5s,共 ~30 min,CI 不可接受)。
# 改为:随机抽样 80 个 + 已知 P0 样本 14 个,共 ~94 个 case,3-5 分钟可完成。
_SAMPLE_SIZE = 80
_RANDOM_SEED = 20260730
_P0_SAMPLES = [
    "llm_qa_sentiment",
    "llm_qa_evasion",
    "llm_announcement_impact",
    "llm_forecast_impact",
    "llm_news_sentiment_v2",
    "smallcap_value_score",
    "smallcap_value_universe",
    "smallcap_value_selected",
    "evt_earnings_signal",
    "evt_restructuring_signal",
    "evt_dividend_signal",
    "evt_contract_signal",
    "evt_rating_signal",
    "evt_insider_signal",
]


def _sample_register_names() -> list[str]:
    """从挂载文件中收集所有 @register 名,然后随机抽样 80 + 14 个 P0 样本。"""
    all_names = _all_register_names_in_lazy_map()
    rng = random.Random(_RANDOM_SEED)
    eligible = [n for n in all_names if n not in _P0_SAMPLES]
    sample = rng.sample(eligible, min(_SAMPLE_SIZE, len(eligible)))
    return sorted(set(sample + _P0_SAMPLES))


# ---- pytest fixtures ----


@pytest.fixture(scope="module")
def all_register_names() -> list[str]:
    return _sample_register_names()


# ---- tests ----


def test_lazy_map_files_exist():
    """_LAZY_FACTOR_MODULES 中每个 target 都能解析到真实文件。"""
    import ast

    src = LAZY_MAP_PATH.read_text()
    tree = ast.parse(src)
    lazy_map: dict[str, str] = {}
    for node in ast.walk(tree):
        target_node = None
        value_node = None
        if isinstance(node, ast.AnnAssign):
            if (
                isinstance(node.target, ast.Name)
                and node.target.id == "_LAZY_FACTOR_MODULES"
            ):
                target_node = node.target
                value_node = node.value
        elif isinstance(node, ast.Assign):
            if (
                len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "_LAZY_FACTOR_MODULES"
            ):
                target_node = node.targets[0]
                value_node = node.value
        if target_node is None or value_node is None:
            continue
        if not isinstance(value_node, ast.Dict):
            continue
        for k, v in zip(value_node.keys, value_node.values, strict=False):
            if (
                isinstance(k, ast.Constant)
                and isinstance(k.value, str)
                and isinstance(v, ast.Constant)
                and isinstance(v.value, str)
            ):
                lazy_map[k.value] = v.value

    assert lazy_map, "_LAZY_FACTOR_MODULES AST 提取失败 — 0 个条目说明解析出问题"
    for key, target in lazy_map.items():
        # target 形如 ".llm_factors" / ".financials" / ".commercial.sub"
        # 单段(.foo): 可能是 factors/foo.py 或 factors/foo/ 子包
        # 多段(.foo.bar): 必是 factors/foo/bar.py
        parts = target.lstrip(".").split(".")
        candidate_file = (REPO / "analysis_v2" / "factors" / Path(*parts)).with_suffix(
            ".py"
        )
        candidate_pkg = (
            REPO / "analysis_v2" / "factors" / Path(*parts)
        ) / "__init__.py"
        assert candidate_file.exists() or candidate_pkg.exists(), (
            f"_LAZY_FACTOR_MODULES[{key!r}] -> {target!r} 既不是 .py 也非子包: "
            f"{candidate_file} / {candidate_pkg}"
        )


@pytest.mark.parametrize("name", _sample_register_names())
def test_factor_reachable(name):
    """每个挂载文件中的 @register 名都必须在干净解释器里可达。"""
    if name in EXPECTED_UNREACHABLE:
        pytest.skip(f"{name} 是 §3.5 duplicate 列表中的被覆盖项,非 P0 修复目标")
    result = _probe_in_clean_interpreter(name)
    assert result["ok"], f"FactorRegistry.get({name!r}) 不可达: {result.get('err')}"


def test_specific_p0_factors_now_reachable():
    """具体回归:3 个 P0 文件的样本因子,修复后必须可达。"""
    unreachable = []
    for n in _P0_SAMPLES:
        r = _probe_in_clean_interpreter(n)
        if not r["ok"]:
            unreachable.append((n, r["err"]))
    assert not unreachable, "P0 漏挂载文件修复后,以下因子仍不可达:\n" + "\n".join(
        f"  {n}: {err}" for n, err in unreachable
    )

"""data_download 写入路径业务逻辑泄漏 — 增量防扩散看守 (Bug 31)。

背景：docs/data_download_business_leak_audit_20260730.md 审计出 1,260 行业务计算/聚合/
运维代码混在 Layer 0 下载层。本次**只修增量、不搬迁存量**——通过"函数清单 + 大小快照"
把以下写入路径锁住，防止任何后续 PR 往里新增业务逻辑：

  1. ``data_writer.py`` — 写入网关
  2. ``downloader.py`` — 调度下载
  3. ``fetcher._upsert_write`` / ``_upsert_write_meta`` — 写存储入口

策略：
  - 已存在的业务函数显式登记在 ``_KNOWN_EXISTING_BUSINESS_FUNCS``，并锁定它们
    的当前行数。任何新增的同名业务函数都会因为"未在清单里"被检出。
  - 任何在写入路径里**新出现**的业务符号（含调用、定义、装饰器）都会被检出。
  - 现存业务函数体膨胀会被"快照大小上限"挡住。

若新增业务逻辑不可避免（典型场景：fix 已有代码 bug），请在 PR 描述中说明
原因，并同步更新 audit 文档的"剩余迁移工作量"行。
"""
from __future__ import annotations

import ast
import pathlib
import re

import pytest

_DATA_DOWNLOAD = pathlib.Path("analysis_v2/data_download")

_WRITE_PATH_FILES = (
    _DATA_DOWNLOAD / "data_writer.py",
    _DATA_DOWNLOAD / "downloader.py",
)

_FETCHER_FILE = _DATA_DOWNLOAD / "fetcher.py"

# 审计报告 §2 已识别的存量业务符号（限 data_writer.py）。
# 任何**不在这个清单里**的业务函数/方法一旦出现在写入路径文件，会被立刻报错。
_KNOWN_EXISTING_BUSINESS_FUNCS: dict[str, dict[str, int]] = {
    "analysis_v2/data_download/data_writer.py": {
        "detect_schema_drift": 56,
        "fix_partition_schema": 60,
        "fix_all_schema_drift": 56,
        "repair_partition_date_types": 41,
    },
}

# 业务逻辑关键字：审计报告 §2 总结的高频违规类型。**新出现**的调用/定义被锁。
_BUSINESS_LOGIC_PATTERNS: tuple[str, ...] = (
    # 业务派生（valuation_derived 等价类）
    r"\b(peg_ratio|pcf_ratio|ps_ratio|dv_ratio|dv_ttm|turnover_ratio)\s*=",
    # 指数估值聚合
    r"\b(harmonic_mean|harmonic)\s*\(",
    # 涨跌停自算 + ST 识别（A股交易规则硬编码）
    r"_limit_ratio\s*\(",
    r"_is_st\s*\(",
    # schema 修复（运维入口）
    r"\bdetect_schema_drift\s*\(",
    r"\bfix_partition_schema\s*\(",
    r"\bfix_all_schema_drift\s*\(",
    r"\brepair_partition_date_types\s*\(",
    # 业务字段映射
    r"stock_count\s*=\s*up\s*\+\s*down",
    r"report_type\s*=.*?map\s*\(",
)


def _load_text(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


class TestWritePathsHaveNoNewBusinessLogic:
    """写入路径文件不允许新增审计 §2 列出的任何业务关键字。"""

    @pytest.mark.parametrize("path", _WRITE_PATH_FILES, ids=lambda p: p.name)
    def test_no_new_business_patterns(self, path: pathlib.Path) -> None:
        assert path.exists(), f"{path} missing — write-path source has moved"
        text = _load_text(path)
        rel = path.as_posix()
        allowed_size = _KNOWN_EXISTING_BUSINESS_FUNCS.get(rel, {})

        # 1. 任何业务函数定义都必须在快照清单里
        tree = ast.parse(text)
        new_funcs: list[str] = []
        size_violations: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fname = node.name
                if any(re.search(pat, f"def {fname}(") for pat in _BUSINESS_LOGIC_PATTERNS):
                    if fname not in allowed_size:
                        new_funcs.append(fname)
                    else:
                        cur = node.end_lineno - node.lineno + 1
                        if cur > allowed_size[fname]:
                            size_violations.append(
                                f"{fname}: {cur} 行 > 快照 {allowed_size[fname]} 行"
                            )
        assert not new_funcs, (
            f"{path} 新增了审计未登记的业务函数（应在 _KNOWN_EXISTING_BUSINESS_FUNCS 登记）:\n"
            + "\n".join(f"  {n}" for n in new_funcs)
        )
        assert not size_violations, (
            f"{path} 存量业务函数体膨胀:\n"
            + "\n".join(f"  {v}" for v in size_violations)
        )

        # 2. 写入路径文件里出现的"业务调用行"只能指向已知存量函数
        violations: list[tuple[str, int, str]] = []
        for pat in _BUSINESS_LOGIC_PATTERNS:
            regex = re.compile(pat)
            for i, line in enumerate(text.splitlines(), 1):
                m = regex.search(line)
                if not m:
                    continue
                # 提取目标函数名
                fn_match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", line)
                if not fn_match:
                    continue
                target = fn_match.group(1)
                # 跳过 def / def 子句命中（已在第 1 步覆盖）
                stripped = line.lstrip()
                if stripped.startswith("def ") or stripped.startswith("class "):
                    continue
                if "docstring" in line.lower() or line.strip().startswith("#"):
                    continue
                if target not in allowed_size:
                    violations.append((pat, i, line))
        assert not violations, (
            f"{path} 写入路径新增业务调用（目标函数不在审计快照里）:\n"
            + "\n".join(f"  L{ln} [{pat}]: {line.strip()}" for pat, ln, line in violations)
        )


class TestFetcherUpsertWriteIsPureIO:
    """fetcher._upsert_write / _upsert_write_meta 函数体只能调用存储接口。"""

    def test_fetcher_upsert_write_does_not_compute_business_logic(self) -> None:
        assert _FETCHER_FILE.exists()
        tree = ast.parse(_load_text(_FETCHER_FILE))

        target_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in {"_upsert_write", "_upsert_write_meta"}:
                    target_funcs[node.name] = node

        assert set(target_funcs) == {"_upsert_write", "_upsert_write_meta"}, (
            "_upsert_write / _upsert_write_meta must remain in fetcher.py"
        )

        forbidden_call_names = (
            "compute_derived",
            "compute_index_valuation",
            "detect_schema_drift",
            "fix_partition_schema",
            "fix_all_schema_drift",
            "repair_partition_date_types",
        )

        for fname, fnode in target_funcs.items():
            for sub in ast.walk(fnode):
                if isinstance(sub, ast.Call):
                    func = sub.func
                    if isinstance(func, ast.Attribute):
                        callee = func.attr
                    elif isinstance(func, ast.Name):
                        callee = func.id
                    else:
                        continue
                    if callee.startswith(forbidden_call_names):
                        raise AssertionError(
                            f"fetcher.{fname} 调用了业务函数 {callee!r}——"
                            "写入路径不能混入业务计算。请把派生挪到 factors 层。"
                        )


class TestNoNewBusinessModuleUnderDataDownload:
    """data_download/ 不应新增整文件业务模块（参考 audit §2）。"""

    def test_no_new_compute_module(self) -> None:
        known_existing = {"compute_derived_columns.py", "compute_index_valuation.py"}
        new_business: list[str] = []
        for py in sorted(_DATA_DOWNLOAD.glob("*.py")):
            if py.name in known_existing:
                continue
            if py.name.startswith(("compute_", "derive_", "aggregate_")):
                new_business.append(py.name)
        assert not new_business, (
            "新增了业务整文件模块，请改用 factor_batch/ 或 factors/ 内的派生入口："
            + ", ".join(new_business)
        )

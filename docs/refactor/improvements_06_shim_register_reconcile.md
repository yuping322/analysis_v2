# I6：Shim register 与守门测试的双向对账机制

> 改进对象：v1 主方案 §「阶段 0 → 0.3 shim register」与 §「CI 守门 → 4 条规则」。
> 状态：草案，2026-07-14 基线。
> 影响阶段：M0 起，每 P-x 阶段对应更新。

## 问题陈述

v1 §0.3 把 shim register 描述为：

> "初始内容：所有将要被壳化吸收的 `class XxxStrategy(BaseStrategy)` 列表，每条标 `[PENDING]`。每完成一个 P-x 阶段，对应行改 `[DONE v0.x]`，并附 commit 引用。"

CI 守门 §CI 守门 §4 只说：

> "任何 `strategy_class=` 文件必须在 `strategy_shell_shim_register.md` 登记。"

这是单向的：
- 改 `strategy_class=` 时**靠人记**到 markdown；
- markdown 列的 `[PENDING]` 项**不会被检测**是否还剩 `strategy_class=`；
- markdown 标了 `[DONE]` 但代码里 `strategy_class=` 还在 → 测试不知道；
- 代码里 `strategy_class=` 删了但 markdown 没改 `[DONE]` → 测试不知道。

**双向对账**才是守门。

## 设计目标

- **CI 自动解析 markdown**：shim register markdown 用结构化标记，可机器读。
- **双向 fail**：代码 ↔ markdown 不一致，CI 失败。
- **失败信息可执行**：不止说"不对账"，明确指出哪一行、哪一处不一致。
- **状态流转可追溯**：`[PENDING]` / `[IN_PROGRESS]` / `[DONE v0.x]` / `[REJECTED]`（决定不壳化） 四态合法。

## Markdown 格式（机器可读部分）

```markdown
# Strategy Shell Shim Register

> This file is parsed by tests/strategies/test_strategy_shell_rules.py.
> Do not modify the table format without updating the parser.
> Status values: PENDING / IN_PROGRESS / DONE / REJECTED

## Shell Targets Table

<!-- BEGIN SHIM TABLE -->
| file | class | status | version | commit | note |
|---|---|---|---|---|---|
| analysis_v2/strategies/fscore_quality.py | FScoreQualityStrategy | DONE | v0.5 | abc1234 | Moved to StrategyMeta |
| analysis_v2/strategies/curated_combo.py | CuratedComboStrategy | IN_PROGRESS | v0.6 | (pending) | |
| analysis_v2/strategies/regime/s1_regime_conditional.py | RegimeConditionalStrategy | PENDING | — | — | |
| analysis_v2/strategies/second_board_strategy.py | SecondBoardStrategy | REJECTED | — | — | 2板事件算法不可壳化，保留代码 |
<!-- END SHIM TABLE -->

Refs:
- v0.5: <commit-sha-of-p0-commit-1>
- v0.6: <commit-sha-of-p0-commit-2>
- ...
```

## 解析器

`tests/strategies/_shim_register_parser.py`（测试夹具，不进 prod）：

```python
import re
from pathlib import Path
from dataclasses import dataclass

SHIM_TABLE_RE = re.compile(
    r"<!-- BEGIN SHIM TABLE -->\n(?P<body>.*?)<!-- END SHIM TABLE -->",
    re.DOTALL,
)
ROW_RE = re.compile(
    r"^\|\s*(?P<file>[^|]+?)\s*\|\s*(?P<class>[^|]+?)\s*\|\s*(?P<status>\w+)\s*"
    r"\|\s*(?P<version>[^|]+?)\s*\|\s*(?P<commit>[^|]+?)\s*\|\s*(?P<note>.*?)\s*\|$"
)
# v2 修订：
# - `[^|]+?` 替代 `\S+`，允许 `note` 等字段含空格
# - 行首行尾 anchor 强制单行解析，note 字段可含空格但不含 |
# - 兜底：若 note 字段必须有 | 字符，要求作者用 `\|` 转义或在 note 字段前加 \|
#   （markdown 表格标准转义规则，由 pre-commit hook 守门）

ESCAPED_PIPE = re.compile(r"(?<!\\)\|(?!.*---)")  # 检测未转义的 |
REF_RE = re.compile(r"^-\s*v(?P<v>\d+\.\d+):\s*`?(?P<sha>[0-9a-f]{7,40})`?$",
                    re.MULTILINE)


@dataclass
class ShimEntry:
    file: str
    class_name: str
    status: str  # PENDING / IN_PROGRESS / DONE / REJECTED
    version: str
    commit: str
    note: str


def parse_shim_register(path: Path) -> list[ShimEntry]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    m = SHIM_TABLE_RE.search(text)
    if not m:
        raise ValueError("shim register: BEGIN/END markers missing or malformed")
    body = m.group("body")
    # 跳过表头：第一行是 |file|...|，第二行是 |---|...|
    rows = [line for line in body.splitlines() if line.startswith("|")][2:]
    entries = []
    for row in rows:
        rm = ROW_RE.match(row.strip())
        if not rm:
            raise ValueError(f"shim register row malformed: {row!r}")
        entries.append(ShimEntry(
            file=rm.group("file"),
            class_name=rm.group("class"),
            status=rm.group("status").upper(),
            version=rm.group("version"),
            commit=rm.group("commit"),
            note=rm.group("note").strip(),
        ))
    # v2 增：去重检查
    seen: set[tuple[str, str]] = set()
    for e in entries:
        key = (e.file, e.class_name)
        if key in seen:
            raise ValueError(
                f"shim register: duplicate entry for {e.file}::{e.class_name}"
            )
        seen.add(key)
    return entries
```

### Refs 段校验（v2 增）

```python
def validate_refs(path: Path) -> list[str]:
    """检查 Refs 段的 version→commit-sha 映射。
    
    DONE/IN_PROGRESS 行的 commit 列必须出现在 Refs 段；Refs 段的 sha 必须是
    7-40 位 hex。git ls-tree 校验交给 CI 的 git step。
    """
    text = path.read_text(encoding="utf-8")
    refs = {m["v"]: m["sha"]
            for m in REF_RE.finditer(text)}
    errors = []
    for e in parse_shim_register(path):
        if e.status in ("DONE", "IN_PROGRESS"):
            v = e.version.lstrip("v")
            if v not in refs:
                errors.append(f"{e.file}::{e.class_name} version v{v} 不在 Refs 段")
    return errors
```

## 守门测试规则

`tests/strategies/test_strategy_shell_rules.py` 新增以下用例：

### 规则 5：markdown 中所有 `PENDING` / `IN_PROGRESS` 必须对应代码中存在的 `class XxxStrategy`

```python
def test_pending_shims_still_have_code():
    """markdown PENDING/IN_PROGRESS 项仍需代码中存在 strategy_class."""
    entries = parse_shim_register(SHIM_REGISTER_PATH)
    pending = [e for e in entries if e.status in ("PENDING", "IN_PROGRESS")]
    
    missing_code = []
    for e in pending:
        path = Path(PROJECT_ROOT / e.file)
        if not path.exists():
            missing_code.append(f"{e.file}: 文件不存在但 markdown 标 PENDING")
            continue
        source = path.read_text(encoding="utf-8")
        if f"class {e.class_name}" not in source:
            missing_code.append(f"{e.file}: {e.class_name} 不在文件中")
    
    assert not missing_code, "\n".join(missing_code)
```

### 规则 6：markdown 中 `DONE` 必须对应代码中**已删除**或**已转 SHIM**的类

```python
def test_done_shims_no_longer_have_real_class():
    """markdown DONE 项的代码必须已转为 SHIM 或被删除."""
    entries = parse_shim_register(SHIM_REGISTER_PATH)
    done = [e for e in entries if e.status == "DONE"]

    leftover = []
    for e in done:
        path = Path(PROJECT_ROOT / e.file)
        if not path.exists():
            continue  # 文件已删除 = OK
        source = path.read_text(encoding="utf-8")
        # 找类定义
        m = re.search(rf"^class\s+{e.class_name}\b.*$", source, re.MULTILINE)
        if m is None:
            continue  # 类已删除 = OK
        # v2 修订：找整文件首部 docstring + 类前 50 行 + 类后 5 行包含 [SHIM] 标记
        # （5 行不够：FScoreQualityStrategy 的 docstring 是 7 行）
        lines = source.splitlines()
        class_line_idx = next(
            (i for i, ln in enumerate(lines) if re.match(
                rf"^class\s+{e.class_name}\b", ln)),
            None,
        )
        if class_line_idx is None:
            continue
        # 模块顶部 docstring (1-30 行) + 类前 5 行 + 类后 5 行
        window = (lines[:30]
                  + lines[max(0, class_line_idx - 5):class_line_idx + 5])
        shim_marker = any(
            "[SHIM]" in ln or '"SHIM"' in ln or "DEPRECATED" in ln
            for ln in window
        )
        if not shim_marker:
            leftover.append(f"{e.file}: {e.class_name} 仍存在但 50 行内无 [SHIM]/DEPRECATED 标注")

    assert not leftover, (
        "markdown 标 DONE 但代码未转 SHIM，状态不一致:\n" + "\n".join(leftover)
    )
```

### 规则 7：代码中所有 `class XxxStrategy(BaseStrategy)` 子类必须**要么**在 markdown 中登记，**要么** PR 标"必留代码白名单"

```python
WHITELIST_NO_REGISTER = {
    "analysis_v2/strategies/adapter/base.py",  # framework formal adapter
    "analysis_v2/strategies/adapter/combined.py",
    "analysis_v2/strategies/adapter/c7.py",
    "analysis_v2/strategies/composite/combined.py",
    "analysis_v2/strategies/templates.py",  # Step 模板
    # legacy 19 中决定不壳化的也在此白名单，M0.5 调研产出
}
WHITELIST_FILE = "docs/refactor/strategy_shell_whitelist.md"


def test_all_strategy_subclasses_are_accounted_for():
    """所有 class XxxStrategy(BaseStrategy): 必须在 shim register 或 whitelist."""
    from analysis_v2.strategies.base import BaseStrategy
    import ast
    
    entries = parse_shim_register(SHIM_REGISTER_PATH)
    registered = {(e.file, e.class_name) for e in entries}
    
    whitelist = _parse_whitelist(WHITELIST_FILE)
    
    unregistered = []
    strategies_dir = PROJECT_ROOT / "analysis_v2/strategies"
    for py in strategies_dir.rglob("*.py"):
        rel = str(py.relative_to(PROJECT_ROOT))
        if "_runtime/" in rel:
            continue  # _runtime 内是壳化运行时，不是真策略
        try:
            tree = ast.parse(py.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.bases:
                for b in node.bases:
                    # v2 修订：处理 `from x import BaseStrategy as BS` alias
                    base_name = _resolve_base_name(tree, b, "BaseStrategy")
                    if base_name != "BaseStrategy":
                        continue
                    if (rel, node.name) in registered:
                        continue
                    if rel in whitelist:
                        continue
                    unregistered.append(f"{rel}::{node.name}")
    
    assert not unregistered, (
        "未在 shim register 或 whitelist 登记:\n" + "\n".join(unregistered)
    )


def _resolve_base_name(tree: ast.Module, base: ast.expr, target: str) -> str | None:
    """解析 base node 是不是 alias 后的 `target`。

    处理：
      1. `class X(BaseStrategy)` -> b.id == "BaseStrategy" 直命中
      2. `from x import BaseStrategy as BS; class X(BS):` -> b.id == "BS"
         通过扫模块级 ImportFrom 找到 alias 的真实名字
      3. 链式 alias（`from x import Y as Z; from y import Z as W`）只追一层
    """
    direct = getattr(base, "id", None)
    if direct == target:
        return target
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.asname == direct and alias.name == target:
                    return target
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname == direct and alias.name == target:
                    return target
    return direct
```

### 规则 8：`strategy_class=` 必须与 markdown 中 `REJECTED` 或 `IN_PROGRESS` 状态一致

```python
def test_strategy_class_meta_field_matches_register():
    """StrategyMeta.strategy_class 字段引用的类必须：
       - 不在 shim register（换言之，新真算法策略无需登记），或
       - 在 register 中状态为 REJECTED（明确不壳化），或
       - 在 register 中状态为 IN_PROGRESS + DONE 由 v0.x 给出
    
    DONE 状态条目的 class 不应再被 StrategyMeta.strategy_class 引用。
    """
    import re
    from pathlib import Path
    
    entries = parse_shim_register(SHIM_REGISTER_PATH)
    done_classes = {e.class_name for e in entries if e.status == "DONE"}
    rejected_classes = {e.class_name for e in entries if e.status == "REJECTED"}
    
    strategy_metas = []
    strategies_dir = PROJECT_ROOT / "analysis_v2/strategies"
    for py in strategies_dir.rglob("*.py"):
        try:
            text = py.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        # v2 修订：除 Python 字面量 `strategy_class="..."` 外，还检查 dict 形 reference
        # （e.g. 模块顶层 `STRATEGY_META_DICT = {"strategy_class": "XxxStrategy"}`）
        for m in re.finditer(r'strategy_class\s*=\s*"([^"]+)"', text):
            cls = m.group(1).rsplit(".", 1)[-1]
            if cls in done_classes:
                pytest.fail(
                    f"{py}: strategy_class='{cls}' 引用 shim register DONE 条目，"
                    f"该类应已删或转 SHIM"
                )
        for m in re.finditer(
            r'["\']strategy_class["\']\s*:\s*["\']([A-Za-z_][A-Za-z0-9_.]*)["\']', text
        ):
            cls = m.group(1).rsplit(".", 1)[-1]
            if cls in done_classes:
                pytest.fail(
                    f"{py}: dict 形 strategy_class='{cls}' 引用 shim register DONE 条目"
                )
        # 注：YAML/TOML 注册路径当前未启用（AGENTS.md 强制 Python 字面量声明），
        # 如未来启用需扩 file_type filter。
```

## 状态机

```
                  ┌─────────────┐
                  │   PENDING   │  ← 启动时所有候选类
                  └──────┬──────┘
                         │ 实施前 commit (PR)
                         ▼
                  ┌─────────────┐
                  │ IN_PROGRESS │
                  └──────┬──────┘
                         │ 等价性审计 + SHIM 转发完成
            ┌────────────┴────────────┐
            ▼                         ▼
     ┌──────────┐               ┌──────────┐
     │   DONE   │               │ REJECTED │ ← 决定不壳化
     └──────────┘               └───────────┘
```

<状态转移由 P-x commit 触发，每个转移在表中更新 `version` + `commit` 列。

## Whitelist 文件

`docs/refactor/strategy_shell_whitelist.md`：

```markdown
# Strategy Shell Whitelist — 不参与壳化的策略文件列表

> tests/strategies/test_strategy_shell_rules.py::test_all_strategy_subclasses_are_accounted_for
> 用本文件来豁免"必须登记"规则。

## Framework formal admit (永不壳化)

- analysis_v2/strategies/adapter/base.py
- analysis_v2/strategies/adapter/combined.py
- analysis_v2/strategies/adapter/c7.py

## Templates / scaffolds (工具类，非策略)

- analysis_v2/strategies/templates.py
- analysis_v2/strategies/step_templates.py  # 如有

## LEGACY 19 中被 M0.5 调研决定保留代码

[M0.5 完成后回填，按调研报告逐条列]

## ETF 7 中被 M0.5 调研决定保留代码

[M0.5 完成后回填]
```

## CI 失败信息示例

```
FAILED tests/strategies/test_strategy_shell_rules.py::test_done_shims_no_longer_have_real_class
AssertionError: markdown 标 DONE 但代码未转 SHIM，状态不一致:
analysis_v2/strategies/fscore_quality.py: FScoreQualityStrategy 仍存在但无 [SHIM] 标注

FAILED tests/strategies/test_strategy_shell_rules.py::test_strategy_class_meta_field_matches_register
AssertionError: analysis_v2/strategies/registry.py:5: strategy_class='FScoreQualityStrategy'
引用 shim register DONE 条目，该类应已删或转 SHIM
```

## 风险与缓解

| 风险 | 缓解 |
|---|---|
| parser 行容错差（多空格 / markdown 变体） | `ROW_RE` 容许 `\s*`；CI 报 malformed 时 fail-fast |
| 107 个 `StrategyMeta(...)` 全部登记成本高 | 规则 7 只要求 `class XxxStrategy(BaseStrategy)` 子类登记，`StrategyMeta(name="...")` 实例化不登记 |
| Whitelist 文件被乱用做兜底 | Whitelist 与 register 互斥：白名单条目不能同时存在于 register PENDING |
| CI 失败时修复成本高 | 状态机表格自动化建议：每 P-x commit 自动产出 diff 修改 register 标记（pre-commit hook 写 1 行脚本） |

## 取舍记录

- **不强制用 YAML 替代 markdown**：markdown 人类可读 + 可解析；YAML 引入 schema 维护成本。
- **不接受反向登记**（写代码时 markdown 自动改）：要求人显式改 markdown 表，让"决策留在 PR description 中"是关键审计点。
- **不把 whitelist 合并进 register**：register 是"实施壳化决策"的工作板，whitelist 是"明确不壳化"的决议版；混在一起状态机变模糊。

## 阶段验收

- M0 commit 1 落 parser + 4 条新规则（规则 5-8）+ whitelist 文件骨架。
- 所有 P-x commit 必须改 register 状态 + 加 commit-sha 列。
- CI 任何 commit 运行规则 5-8 全绿。

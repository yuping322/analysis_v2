"""Architecture tests — prevent regression of known structural patterns.

All cross-sectional IC computation must converge on core/ic_core.py.
Files allowed to use spearmanr directly are documented below by reason.
"""

from __future__ import annotations

import ast
import pathlib
import re as _re
import sys

import pytest

SCAN_ROOTS: list[pathlib.Path] = [
    pathlib.Path("analysis_v2/evaluation"),
    pathlib.Path("analysis_v2/ml"),
    pathlib.Path("analysis_v2/scoring"),
]

# Allowlist: paths are relative to analysis_v2/.
# Each entry documents WHY the file uses spearmanr for a purpose OTHER than
# cross-sectional IC (the single source of truth is core/ic_core.py).
#
# Domains:
#   evaluation/ — factor / signal statistical evaluation
#   ml/         — model training (pooled spearmanr), factor selection (per-date IC via flat DF)
#   scoring/    — asset scoring (no spearmanr usage yet)
ALLOWED_SPEARMANR_FILES: frozenset[str] = frozenset(
    {
        # ── evaluation/ ──────────────────────────────────────────────
        "evaluation/statistics/quality_gate.py",  # monotonicity check of group means (not IC)
        "evaluation/statistics/robustness/adversarial.py",  # permutation test inner loop (per-shuffle IC)
        "evaluation/statistics/robustness/anti_overfit.py",  # permutation test inner loop (per-shuffle IC)
        "evaluation/statistics/audit/pit_audit.py",  # pooled rolling window correlation (time × stocks)
        "evaluation/statistics/factor_quality/comprehensive.py",  # two-factor IC comparison (equiv test)
        "evaluation/statistics/regime_conditional.py",  # per-regime IC on filtered date subsets (pre-dates this guard)
        # ── ml/ (pooled spearmanr for model training / evaluation; NOT cross-sectional IC) ──
        "ml/train_commercial_factors.py",
        "ml/platform/ml/v3_ml/model_training.py",  # pooled spearmanr for model training (not CS IC)
        "ml/platform/components/rules/rule_diagnostics.py",  # per-date IC for rule diagnostics (flat DF, not panel-based)
        "ml/monitoring/decay_tracker.py",  # pooled prediction-vs-return correlation for model decay monitoring
        "ml/pipelines/evaluator.py",  # model y_pred vs y_true rank correlation (training eval, not CS IC)
        "ml/pipelines/walk_forward.py",  # per-fold model prediction rank correlation (training eval, not CS IC)
        # ── ml/platform/components/fusion/ — IC-weighted fusion internal helpers
        #    (own docstring notes production should use FactorEval.ic(); pre-dates this guard) ──
        "ml/platform/components/fusion/ic_weighted_synthesis.py",
        "ml/platform/components/fusion/weighted_combiners.py",
        # ── ml/platform/components/optimization/ (parameter optimization, uses rank correlation, not CS IC) ──
        "ml/platform/components/optimization/utils.py",
    }
)

IC_CORE_SPEARMANR = pathlib.Path("analysis_v2/core/ic_core.py")
IC_KERNELS_NUMBA = pathlib.Path("analysis_v2/core/_ic_kernels.py")


def _find_spearmanr_users(root: pathlib.Path) -> list[str]:
    """Scan root/ for files that import and call spearmanr.

    Returns paths relative to *root* (not analysis_v2/).
    """
    users: list[str] = []
    for pyfile in sorted(root.rglob("*.py")):
        if pyfile.name == "__init__.py":
            continue
        # Exclude the single-source-of-truth and its Numba-accelerated extension
        if pyfile.resolve() in (
            IC_CORE_SPEARMANR.resolve(),
            IC_KERNELS_NUMBA.resolve(),
        ):
            continue
        try:
            tree = ast.parse(pyfile.read_text())
        except SyntaxError:
            continue

        # Check if scipy/spearmanr is imported AND used
        imports_scipy_stats = False
        imports_spearmanr = False

        for node in ast.walk(tree):
            # from scipy import stats
            if (
                isinstance(node, ast.ImportFrom)
                and node.module == "scipy"
                and any(a.name == "stats" for a in node.names)
            ):
                imports_scipy_stats = True
            # from scipy.stats import spearmanr
            if (
                isinstance(node, ast.ImportFrom)
                and node.module == "scipy.stats"
                and any(a.name == "spearmanr" for a in node.names)
            ):
                imports_spearmanr = True

        if not imports_scipy_stats and not imports_spearmanr:
            continue

        # Check if spearmanr is actually called
        spearmanr_called = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                # stats.spearmanr(...)
                if isinstance(func, ast.Attribute) and func.attr == "spearmanr":
                    if isinstance(func.value, ast.Name) and func.value.id == "stats":
                        spearmanr_called = True
                        break
                # spearmanr(...) — direct call after `from scipy.stats import spearmanr`
                if isinstance(func, ast.Name) and func.id == "spearmanr":
                    spearmanr_called = True
                    break

        if spearmanr_called:
            users.append(pyfile.relative_to(root).as_posix())

    return users


def test_no_new_spearmanr_ic():
    """No NEW file should re-implement spearmanr-based IC.

    Scans evaluation/, ml/, and scoring/ for any spearmanr call not in the
    allowlist.  The single source of truth for cross-sectional IC is
    core/ic_core.py — all new IC code must go through that module.
    """
    violators: list[str] = []
    for root in SCAN_ROOTS:
        prefix = f"{root.name}/"
        for relpath in _find_spearmanr_users(root):
            fullpath = prefix + relpath
            if fullpath not in ALLOWED_SPEARMANR_FILES:
                violators.append(fullpath)

    assert not violators, (
        f"Found NEW file(s) re-implementing spearmanr IC:\n"
        f"  {chr(10).join('  ' + v for v in violators)}\n\n"
        f"All cross-sectional IC must go through core/ic_core.cross_sectional_ic().\n\n"
        f"To allowlist a file, add it to ALLOWED_SPEARMANR_FILES with a comment\n"
        f"explaining why its spearmanr usage is structurally different from IC."
    )


SCORING_ROOT = pathlib.Path("analysis_v2/scoring")


def _has_evaluation_internal_import(pyfile: pathlib.Path) -> bool:
    """Check if scoring file imports from evaluation internal submodules."""
    try:
        tree = ast.parse(pyfile.read_text())
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod.startswith("analysis_v2.evaluation."):
                return True
    return False


def test_scoring_no_evaluation_internals():
    """scoring/ must not import from evaluation internal submodules.

    Only the public API (from analysis_v2.evaluation import X) is permitted.
    Internal submodules like evaluation.statistics.*, evaluation.reporting.*
    are off-limits.
    """
    violators: list[str] = []
    for pyfile in sorted(SCORING_ROOT.rglob("*.py")):
        if pyfile.name == "__init__.py":
            continue
        if _has_evaluation_internal_import(pyfile):
            violators.append(pyfile.relative_to(SCORING_ROOT.parent).as_posix())
    assert not violators, (
        f"scoring/ imports from evaluation internal submodules:\n"
        f"  {chr(10).join(chr(32) * 4 + v for v in violators)}\n\n"
        f"Use the public API: from analysis_v2.evaluation import X"
    )


# ═══════════════════════════════════════════════════════════════════════════
# ADR-0004 — unified strategy comparability guardrails
# ═══════════════════════════════════════════════════════════════════════════

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_IMPORT_RE = _re.compile(r"^\s*(?:from|import)\s+analysis_v2\.(strategies|ml)\b")


def test_no_root_strategies_package():
    """The repo-root strategies/ package (self-contained registry + engine,
    parallel to analysis_v2/strategies/) must not come back (ADR-0004)."""
    assert not (_REPO_ROOT / "strategies").exists(), (
        "Root-level strategies/ package reappeared — strategies belong in "
        "analysis_v2/strategies/ (see analysis_v2/strategies/regime/ for S1-S4)."
    )


def test_no_mining_module():
    """analysis_v2/mining/ was retired 2026-07-17 — GA-based factor mining
    now happens in the separate qsearch project (file-protocol boundary,
    no Python import). See docs/design/foundation_consolidation_plan_20260717.md
    and git tag pre-mining-retirement for history.

    The champion registry/certificate/ingest pipeline that used to live here
    was migrated to analysis_v2/factors/champions/ (2026-07-21) — it's a
    legitimate qsearch-consumption flow, just parked under the wrong,
    ADR-0006-forbidden path name. A less strict variant of this test
    (test_mining_reimport_guard, only checking mining/ doesn't cross-import
    evaluation/strategies) briefly existed on main from a parallel cleanup
    pass; it's superseded by this stricter one, since mining/ not existing at
    all is what ADR-0006 actually mandates, and this repo currently satisfies
    that unconditionally."""
    assert not (_REPO_ROOT / "analysis_v2" / "mining").exists(), (
        "analysis_v2/mining/ reappeared — factor mining belongs in the "
        "separate qsearch project; analysis_v2 only consumes its output "
        "via the api facade / file protocol, never via Python import."
    )
    assert not (_REPO_ROOT / "analysis_v2" / "ml" / "platform" / "mining").exists(), (
        "analysis_v2/ml/platform/mining/ reappeared (retired alongside "
        "analysis_v2/mining/)."
    )
    assert not (
        _REPO_ROOT / "analysis_v2" / "ml" / "platform" / "pipeline" / "alpha_lab"
    ).exists(), (
        "analysis_v2/ml/platform/pipeline/alpha_lab/ reappeared (retired 2026-07-17)."
    )


def test_no_qsearch_import():
    """analysis_v2 must never import qsearch — the two projects communicate
    only through analysis_v2.api / the file protocol (qsearch reads analysis_v2
    data_cache files directly; qsearch never becomes a Python dependency of
    analysis_v2)."""
    qsearch_import_re = _re.compile(r"^\s*(?:from|import)\s+qsearch\b")
    offenders = []
    for path in sorted((_REPO_ROOT / "analysis_v2").rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if qsearch_import_re.match(line):
                offenders.append(
                    f"{path.relative_to(_REPO_ROOT)}:{lineno}: {line.strip()}"
                )
    assert not offenders, "analysis_v2/ must not import qsearch:\n" + "\n".join(
        offenders
    )


def _except_handler_exception_names(node: ast.expr | None) -> set[str]:
    """Return the exception type name(s) an `except` clause catches."""
    if node is None:
        return set()
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Tuple):
        names: set[str] = set()
        for elt in node.elts:
            names |= _except_handler_exception_names(elt)
        return names
    return set()


def test_no_silent_optimizer_fallback():
    """T1 (docs/plans/backend_tasks/T1_solver_dependency.md): a solver-backed
    optimizer must never quietly swap itself for a simpler algorithm (e.g.
    TopNEqualWeightOptimizer) inside an `except ImportError:` handler — that
    hides a missing/broken dependency behind results that look normal. Solver
    unavailability must raise (SolverUnavailable/SolverFailed), not degrade."""
    scan_dirs = [
        _REPO_ROOT / "analysis_v2" / "backtesting",
        _REPO_ROOT / "analysis_v2" / "ml" / "platform",
    ]
    fallback_name_re = _re.compile(r"(EqualWeight|TopN)", _re.IGNORECASE)
    offenders = []
    for scan_dir in scan_dirs:
        if not scan_dir.exists():
            continue
        for path in sorted(scan_dir.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ExceptHandler):
                    continue
                if "ImportError" not in _except_handler_exception_names(node.type):
                    continue
                offenders.extend(
                    f"{path.relative_to(_REPO_ROOT)}:{sub.lineno}: "
                    f"except ImportError constructs {sub.func.id}(...) — "
                    "silent solver fallback is forbidden, raise instead"
                    for sub in ast.walk(node)
                    if isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and fallback_name_re.search(sub.func.id)
                )
    assert not offenders, (
        "except ImportError must not silently construct a fallback optimizer "
        "(see docs/plans/backend_tasks/T1_solver_dependency.md):\n"
        + "\n".join(offenders)
    )


def test_backtesting_does_not_import_strategies_or_ml():
    backtesting_dir = _REPO_ROOT / "analysis_v2" / "backtesting"
    offenders = []
    for path in sorted(backtesting_dir.rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = _IMPORT_RE.match(line)
            if m and m.group(1) in ("strategies", "ml"):
                offenders.append(
                    f"{path.relative_to(_REPO_ROOT)}:{lineno}: {line.strip()}"
                )
    assert not offenders, "backtesting/ must not import strategies/ml:\n" + "\n".join(
        offenders
    )


def test_strategies_does_not_import_ml():
    strategies_dir = _REPO_ROOT / "analysis_v2" / "strategies"
    offenders = []
    for path in sorted(strategies_dir.rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = _IMPORT_RE.match(line)
            if m and m.group(1) == "ml":
                offenders.append(
                    f"{path.relative_to(_REPO_ROOT)}:{lineno}: {line.strip()}"
                )
    assert not offenders, "strategies/ must not import ml:\n" + "\n".join(offenders)


# T5（2026-08-21）：PIT Provider "缺失即失败" 规则的静态守卫——见
# docs/plans/backend_tasks/T5_pit_providers.md §3.2/§6。Provider 的 as-of
# 查询命中不到快照必须直接抛 ProviderDataMissing，不允许用 ffill/
# fillna(method=...)/取最近一条兜底把"没有这天的数据"悄悄变成"用别的
# 日期顶替"——那正是幸存者偏差的主要来源。
_PIT_PROVIDERS_DIR = pathlib.Path("analysis_v2/data/providers")
_PIT_FALLBACK_PATTERNS: tuple[tuple[str, _re.Pattern[str]], ...] = (
    ("ffill", _re.compile(r"\bffill\s*\(")),
    ("fillna(method=", _re.compile(r"fillna\s*\(\s*method\s*=")),
    ("取最近一条 (latest_partition_value)", _re.compile(r"\blatest_partition_value\s*\(")),
    ("取最近一条 (nearest/asof merge)", _re.compile(r"\b(?:merge_asof|reindex\s*\([^)]*method\s*=)")),
)


def test_pit_providers_have_no_fallback_patterns():
    """`data/providers/` 下禁止出现 ffill/fillna(method=)/取最近一条模式。"""
    root = _REPO_ROOT / _PIT_PROVIDERS_DIR
    offenders = []
    for path in sorted(root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for label, pattern in _PIT_FALLBACK_PATTERNS:
            for m in pattern.finditer(text):
                lineno = text.count("\n", 0, m.start()) + 1
                offenders.append(
                    f"{path.relative_to(_REPO_ROOT)}:{lineno}: forbidden pattern "
                    f"[{label}]"
                )
    assert not offenders, (
        "data/providers/ must not silently fall back to nearest/latest "
        "values (see T5_pit_providers.md §3.2 rule 2):\n" + "\n".join(offenders)
    )


# P6-B3（2026-08-07）：test_data_v2_does_not_eagerly_import_legacy_data_
# packages / test_legacy_data_reference_confined_to_production_bridge（及其
# 专用的 _LEGACY_DATA_IMPORT_RE / _LEGACY_DATA_IMPORT_ANY_INDENT_RE /
# ALLOWED_LEGACY_DATA_REFERENCE_FILES）已随 `data_v2`→`data`、
# `data_download_v2`→`data_download` 改名合并而移除——这两条测试的前提是
# "新栈 data_v2/ 是跟旧栈 analysis_v2/data/ 分离的独立目录，要检查前者不
# 悄悄依赖后者"，改名后两者是同一个包（`analysis_v2.data` 下 domains/
# sources/mixin.py/production.py 跟 abstract_data_source.py/15 个 Mixin/
# 10 个未迁移 adapter 平级共存），不再有"新栈目录 import 旧栈目录"这件事
# 可测——`domains/`/`sources/`/`mixin.py`/`production.py` 本身模块顶层
# 的导入清单（无 tushare/akshare SDK）在合并时已核实未变化，原测试关心的
# "避免 eager import 拖累启动"这条约束的真实来源（`data/__init__.py` 的
# `_ADAPTER_CLASSES` 懒加载机制）完全不受这次合并影响。见
# docs/plans/data_v2_migration_plan_20260803.md P6-B3 执行记录。

_REPO_WIDE_LEGACY_DATA_IMPORT_RE = _re.compile(
    r"^\s*(?:from|import)\s+(?:\.\.?)?(?:analysis_v2\.)?(data|data_download)\b"
)

# 排除在扫描范围之外的目录：analysis_v2/data、analysis_v2/data_download
# （P6-B3 后是同一个包，新旧两条链路平级共存，不再有独立的 data_v2/
# data_download_v2 目录）、tests/scripts/examples/research_old_backup
# （P6 用户决定：这些不做迁移，只在最终删除阶段直接删掉引用旧栈的部分，见
# docs/plans/data_v2_migration_plan_20260803.md P6 执行记录）。
_REPO_WIDE_SCAN_EXCLUDE_DIRS: tuple[str, ...] = (
    "analysis_v2/data",
    "analysis_v2/data_download",
    "tests",
    "scripts",
    "examples",
    "research_old_backup",
)

# P6 步骤 B0：门禁的起点，不是终点。初始值 = 2026-08-07 用脚本精确扫描出的
# 真实引用集（88 个文件），不是估计值。P6-A1~A5 每完成一项迁移，就应该能
# 从这里划掉对应文件——allowlist 清空时，四个旧栈文件
# （storage.py/router.py/_registry.py/data_download/fetcher.py）才真正进入
# "可以删除"的状态。CI 意义：新代码不能再悄悄新增对旧栈的依赖，把依赖面
# 锁定在当前水位，只许减不许增。
#
# P6-B1（2026-08-07）第一轮机械修复：88 个文件里 41 个只是"引用路径不对"
# ——真正的实现早已搬到别处（`DataSourceContext`/`RealTimeMixin` 在
# `data/context.py`，`get_stock_pool` 在 `data/stock_pools.py`），
# 这些文件只需要把 `from ..data.abstract_data_source import
# DataSourceContext`/`from ..data import get_stock_daily` 等换成指向新位置
# 的等价调用（`DataSourceContext.get_data_source().get_stock_daily(...)`，
# 和 `analysis_v2.data.__getattr__` 分发逻辑完全等价，非行为变更），已逐个
# 验证（py_compile + ruff F401/F821/F811 对比 + pytest 安全基线 + 相关
# 领域测试子集，如 `tests/backtesting/`、`tests/factors/`）后划掉。
# `factors/base.py`/`factors/graduation.py` 里各有一处命中是 docstring/
# 代码生成模板里的文字，不是真正的 import，顺手一并改成新路径（不影响
# 生成的代码行为，只是让模板产出也遵循新路径）。
#
# 剩下 48 个文件（含本列表新增的 `factor_batch/__init__.py`——只匹配到
# `from .data import ...`，这个 `.data` 指 `factor_batch/data.py` 这个同级
# 模块，不是旧栈 `analysis_v2/data/`，纯正则误判，之前漏标了）分成几类
# 真正的剩余依赖，不是"没做完"，是"这轮明确不做"：
#
# 1. ~~`AbstractDataSource` 类型标注~~ —— 2026-08-13 已清零。旧栈 adapter
#    全部退役后，`abstract_data_source.py`（2822 行）随之删除，这 9 个文件
#    （`factors/{_data_loaders,risk}.py`/`signals/{base,
#    market_event_density}.py`/`timing_engine/{accumulating_data_source,
#    runner,signal_runner}.py`/`data/context.py`；`data/_registry.py`
#    当天稍后整个文件也删掉了）
#    的标注改指 `core/types.py::DataSourceLike`。当时预期的"收窄成纯
#    `View`"没有采用：这些位置实际接受的是 View / MockDataSource /
#    timing_engine 的包装类等多种鸭子类型，写成 `View` 是假契约，
#    `DataSourceLike` 如实标记为"数据源句柄"（详见 types.py 处的说明）。
# 2. `SessionDataSource`（`data.session_cache`，`factor_batch/*`/
#    `factors/{_data_loaders,base,batch_compute/raw_formatter}.py`）、
#    `event_live.py`（`api/__init__.py`/`factors/{defense_event,
#    defense_panel_base,etf_timing/_data_loader}.py`/`signals/smart_money.py`/
#    `timing_engine/{market_drawback,sentiment_gate}.py`）、`data.news.*`
#    （`cli_commands/news.py`/`factors/{llm_factors,news_factors,
#    news_sentiment_factor,sector_news_factors}.py`/`signals/{decision_rules,
#    llm_signals,realtime_news_signals}.py`）、以及 `_error.py`/
#    `panel_loader.py`/`provider_registry.py`/`theme_provider.py`——P6-A2/
#    A4 已核实这些小模块对 storage.py/router.py/_registry.py/fetcher.py
#    **零依赖**，物理搬家成本（改一堆跨文件 import 路径）换不回删除四个
#    目标文件的进度，按 P6-A2/A4 的决定原地保留在 `data/` 下。
# 3. `router.py::set_default_timeout`（`cli_commands/{data,signal,
#    factor/_meta_cmds}.py`）、`data_download`/`data_download.fetcher`
#    （`cli_commands/data.py` 的 legacy `data download`/`data sync`
#    **默认**引擎实现——`--engine v2` 已经在 P6-B1 深化（2026-08-07）改成
#    写正式 `market_data/` 目录，但 `data sync` 不带 `--engine` 时仍然默认
#    走这条 legacy 路径，用户明确要求"CLI 能兼容旧接口就兼容"，全表多日
#    连续运行验证之前不改默认值）、`_ensure_initialized`
#    （`cli_commands/{_shared,data,factor/_compute_cmds,factor/
#    api_audit}.py`）——`_ensure_initialized` 里构造 `StorageDataSource`/
#    `SessionDataSource`（以 `StorageDataSource` 为 base）/`AutoDataSource`
#    的 "storage"/"session"/"auto" 三个分支已在 P6-B1 深化删除，
#    `DEFAULT_DATA_SOURCE` 默认值同步从 `"storage"` 改成 `"view"`（见
#    `core/config.py`）——`_ensure_initialized` 现在默认情况下不再构造任何
#    旧栈 adapter，只有显式设置 `DEFAULT_DATA_SOURCE=akshare` 等具名值时
#    才会（这是保留的合法配置能力，不是待清理的依赖）。剩下真正没解决的
#    只有 `data_download.fetcher`——CLI 默认引擎本身没有切换（见上），
#    是唯一还需要"架构/产品决策 vs 本轮不做"的阻塞点，留给全表多日验证
#    完成后单独排期。
# 4. `data.tushare_adapter`/`data.akshare_adapter`/`data.eastmoney_adapter`/
#    `data.mock_adapter` 直接引用（`cli_commands/signal_routine.py`/
#    `data_quality/{sources,verify}.py`/`scoring/etf/{_achievement_io,
#    scorer}.py`/`factors/run_validation.py`）——直接使用具体 adapter 类
#    （而非通过 router 分发），需要逐个核实新栈 `data/sources/
#    {tushare,akshare}.py` 是否已覆盖对应方法才能安全切换，未逐一核实前
#    不改，留给后续单独处理。
ALLOWED_REPO_WIDE_LEGACY_DATA_REFERENCE_FILES: frozenset[str] = frozenset(
    {
        # ── 2026-08-15：`DataSourceContext` 从 `core/data_context.py` 搬回
        # `data/context.py`（P6-A3 把它迁进 core 才是 core → data 那 4 条
        # tach 违规的源头，本次是有据可依的回退，见 tach 分诊文档 C-3）。
        #
        # 下列文件**不是新增了对 data 的依赖**——它们一直在用同一个
        # DataSourceContext，只是 import 路径从 `analysis_v2.core.data_context`
        # 变成了 `analysis_v2.data.context`，于是开始命中本测试的正则。
        # 依赖面没有变大，变的是这条门禁能看见它了。
        "analysis_v2/backtesting/risk_drawdown.py",
        "analysis_v2/backtesting/risk_volatility.py",
        "analysis_v2/cli_commands/backtest.py",
        "analysis_v2/cli_commands/factor/_report_cmds.py",
        "analysis_v2/cli_commands/factor/eval_by_index.py",
        "analysis_v2/cli_commands/factor/stock_cluster.py",
        "analysis_v2/cli_commands/timing.py",
        "analysis_v2/data_quality/scoring_core.py",
        "analysis_v2/data_quality/scoring_rules.py",
        "analysis_v2/data_quality/spot_check.py",
        "analysis_v2/data_quality/symbols.py",
        "analysis_v2/data_quality/validation.py",
        "analysis_v2/evaluation/gates/cross_pool_gate.py",
        "analysis_v2/factor_batch/data_normalize.py",
        "analysis_v2/factors/api/cached.py",
        "analysis_v2/factors/api/core.py",
        "analysis_v2/factors/champions/graduation.py",
        "analysis_v2/factors/chip_distribution.py",
        "analysis_v2/factors/defense_fund_flow.py",
        "analysis_v2/factors/defense_sentiment.py",
        "analysis_v2/factors/external/panel_factor.py",
        "analysis_v2/factors/industry.py",
        "analysis_v2/factors/investor_attention.py",
        "analysis_v2/factors/pipeline.py",
        "analysis_v2/factors/portfolio_composite.py",
        "analysis_v2/factors/portfolio_industry_momentum.py",
        "analysis_v2/factors/portfolio_info_asymmetry.py",
        "analysis_v2/factors/portfolio_theme.py",
        "analysis_v2/factors/risk.py",
        "analysis_v2/factors/strategy_a.py",
        "analysis_v2/factors/synergy_factor.py",
        "analysis_v2/ml/platform/data/ohlcv_loader.py",
        "analysis_v2/ml/platform/data/universe.py",
        "analysis_v2/signals/base.py",
        "analysis_v2/signals/batch.py",
        "analysis_v2/timing_engine/demo.py",
        "analysis_v2/timing_engine/out_of_sample.py",
        "analysis_v2/timing_engine/runner.py",
        "analysis_v2/timing_engine/signal_runner.py",
        "analysis_v2/timing_engine/stock_filter.py",
        "analysis_v2/api/__init__.py",
        "analysis_v2/cli_commands/_shared.py",
        "analysis_v2/cli_commands/data.py",
        "analysis_v2/cli_commands/factor/_compute_cmds.py",
        "analysis_v2/cli_commands/factor/_meta_cmds.py",
        "analysis_v2/cli_commands/factor/api_audit.py",
        "analysis_v2/cli_commands/news.py",
        "analysis_v2/cli_commands/signal_routine.py",
        "analysis_v2/cli_commands/theme.py",
        "analysis_v2/data_quality/sources.py",
        "analysis_v2/evaluation/statistics/cap_stratification.py",
        "analysis_v2/evaluation/statistics/enhanced_metrics.py",
        "analysis_v2/evaluation/statistics/ic/ic_stability.py",
        "analysis_v2/factor_batch/__init__.py",
        "analysis_v2/factor_batch/_phase_compute.py",
        "analysis_v2/factor_batch/_pipeline_helpers.py",
        "analysis_v2/factor_batch/cli.py",
        "analysis_v2/factor_batch/duckdb_parquet.py",
        "analysis_v2/factor_batch/pipeline.py",
        "analysis_v2/factors/_data_loaders.py",
        "analysis_v2/factors/base.py",
        "analysis_v2/factors/batch_compute/panel_compute.py",
        "analysis_v2/factors/batch_compute/raw_formatter.py",
        "analysis_v2/factors/defense_event.py",
        "analysis_v2/factors/defense_panel_base.py",
        "analysis_v2/factors/etf_timing/_data_loader.py",
        "analysis_v2/factors/llm_factors.py",
        "analysis_v2/factors/news_factors.py",
        "analysis_v2/factors/news_sentiment_factor.py",
        "analysis_v2/factors/run_validation.py",
        "analysis_v2/factors/sector_news_factors.py",
        "analysis_v2/scoring/etf/_achievement_io.py",
        "analysis_v2/scoring/etf/scorer.py",
        "analysis_v2/signals/decision_rules.py",
        "analysis_v2/signals/llm_signals.py",
        "analysis_v2/signals/realtime_news_signals.py",
        "analysis_v2/signals/smart_money.py",
        "analysis_v2/timing_engine/market_drawback.py",
        "analysis_v2/timing_engine/sentiment_gate.py",
        # 2026-08-13：`factors/risk.py`/`signals/{base,market_event_density}.py`/
        # `timing_engine/{accumulating_data_source,runner,signal_runner}.py`
        # 六个文件从本清单划掉——它们对旧栈的唯一引用是
        # `from ..data.abstract_data_source import AbstractDataSource[,
        # DataSourceContext]`，随该文件删除已改指 `core.types::DataSourceLike`
        # 和 `data.context::DataSourceContext`，不再触碰 `analysis_v2.data`。
        # P6-B3（2026-08-07）：以下 8 个文件在 data_v2 改名合并前只引用
        # `analysis_v2.data_v2`（`build_production_view`/`View` 等，不匹配
        # 旧栈引用正则），改名后同样的 import 变成 `from ..data import
        # build_production_view`，字面匹配上了"引用 analysis_v2.data"——但
        # 引用的符号本身还是原 data_v2 的新栈内容（`domains/`/`sources/`/
        # `mixin.py`/`production.py`），不是旧栈 15 个 Mixin/10 个未迁移
        # adapter，这条白名单收录的是"改名前后 import 语句的字面变化"，不是
        # 新增了对旧栈的真实依赖。
        "analysis_v2/attribution/signal_ledger.py",
        "analysis_v2/factor_batch/data.py",
        "analysis_v2/factors/esg.py",
        "analysis_v2/factors/smallcap_value.py",
        "analysis_v2/timing_engine/cli.py",
        "analysis_v2/timing_engine/multi_day_verifier.py",
        "analysis_v2/timing_engine/parameter_calibrator.py",
        "analysis_v2/timing_engine/replay_verifier.py",
        # 2026-08-10：calibrate_pipeline.py::_ensure_ds() 原来构造
        # `data.eastmoney_adapter.EastMoneyDataSource()`（旧 adapter，按
        # 用户指示直接删除），改用 `from ..data import
        # build_production_view`——跟上面 P6-B3 那批文件同一种情况：字面
        # 匹配上了"引用 analysis_v2.data"，但引用的是新栈内容，不是新增
        # 了对旧栈的真实依赖。
        "analysis_v2/timing_engine/calibrate_pipeline.py",
        # 2026-08-13：`data_quality/_new_stack_shim.py` 引用
        # `analysis_v2.data.sources.{akshare,tushare}`——同样是"字面匹配上
        # analysis_v2.data、实际引用的是新栈"。这个文件存在的全部目的就是把
        # 新栈 `sources/` 的 `fetch(table, ...)` 接到 data_quality 的多源交叉
        # 对拍上（旧栈 adapter 退役后该功能一度只剩 1 个源、整体失效）。
        # 正则 `(?:analysis_v2\.)?(data|data_download)\b` 区分不了
        # `data/sources/`（新栈）和已删除的 `data/*_adapter.py`（旧栈）。
        "analysis_v2/data_quality/_new_stack_shim.py",
    }
)


def test_no_new_repo_wide_legacy_data_references():
    """除 `ALLOWED_REPO_WIDE_LEGACY_DATA_REFERENCE_FILES` 白名单外，仓库其余
    生产代码（不含 analysis_v2/data、analysis_v2/data_download 自身/
    tests/scripts/examples，见 `_REPO_WIDE_SCAN_EXCLUDE_DIRS`）不得新增对
    `analysis_v2.data`/`analysis_v2.data_download` 的引用。

    这不是"现在就要求全部迁移完"——白名单本身就是当前真实依赖面的快照，
    这条测试只保证依赖面不再悄悄变大，同时给 P6 的每一步迁移提供一个
    机械可验证的"完成信号"（从白名单里划掉对应文件）。见
    docs/plans/data_v2_migration_plan_20260803.md P6 执行记录。
    """
    offenders = []
    for path in sorted(_REPO_ROOT.glob("analysis_v2/**/*.py")):
        rel = path.relative_to(_REPO_ROOT).as_posix()
        if "__pycache__" in rel:
            continue
        if any(
            rel == d or rel.startswith(d + "/") for d in _REPO_WIDE_SCAN_EXCLUDE_DIRS
        ):
            continue
        has_ref = False
        for line in path.read_text(encoding="utf-8").splitlines():
            if _REPO_WIDE_LEGACY_DATA_IMPORT_RE.match(line):
                has_ref = True
                break
        if has_ref and rel not in ALLOWED_REPO_WIDE_LEGACY_DATA_REFERENCE_FILES:
            offenders.append(rel)
        elif not has_ref and rel in ALLOWED_REPO_WIDE_LEGACY_DATA_REFERENCE_FILES:
            offenders.append(f"{rel} (白名单里但已经没有引用了，应该从白名单移除)")
    assert not offenders, (
        "以下文件对旧栈 analysis_v2.data/analysis_v2.data_download 的引用状态"
        "跟 ALLOWED_REPO_WIDE_LEGACY_DATA_REFERENCE_FILES 白名单不一致:\n"
        + "\n".join(offenders)
    )


def test_strategies_has_no_ml_score_channel():
    """strategies/ has zero ML coupling (ADR-0009): no ml_score_panel field,
    parameter, or reference anywhere in the layer. ML weights reach the main
    chain only as files, moved by hand.
    """
    strategies_dir = _REPO_ROOT / "analysis_v2" / "strategies"
    offenders = []
    for path in sorted(strategies_dir.rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "ml_score_panel" in line:
                offenders.append(
                    f"{path.relative_to(_REPO_ROOT)}:{lineno}: {line.strip()}"
                )
    assert not offenders, (
        "strategies/ must not reference ml_score_panel (ADR-0009):\n"
        + "\n".join(offenders)
    )


def test_ml_root_exports_contract():
    """ml root exposes the file-contract producers (ADR-0009)."""
    from analysis_v2 import ml

    for name in (
        "train_and_score",
        "save_score_panel",
        "load_score_panel",
        "export_weights",
        "load_weights",
        "to_score_panel",
        "build_weights",
        "build_weights_from_file",
    ):
        assert hasattr(ml, name), f"ml.{name} missing from contract surface"


def test_shared_cost_defaults_are_consistent():
    """All backtest entry points default to the same TradingCosts (ADR-0004)."""
    import inspect

    from analysis_v2.backtesting.cost_model import DEFAULT_COSTS
    from analysis_v2.backtesting.engine import single_factor_backtest
    from analysis_v2.backtesting.factor_strategy import FactorStrategyConfig
    from analysis_v2.backtesting.types import BacktestConfig
    from analysis_v2.backtesting.unified_bt import run_backtest

    engine_sig = inspect.signature(single_factor_backtest)
    unified_sig = inspect.signature(run_backtest)

    assert engine_sig.parameters["commission"].default == DEFAULT_COSTS.commission
    assert engine_sig.parameters["slippage"].default == DEFAULT_COSTS.slippage
    assert engine_sig.parameters["stamp_tax"].default == DEFAULT_COSTS.stamp_tax
    assert FactorStrategyConfig().commission == DEFAULT_COSTS.commission
    assert FactorStrategyConfig().slippage == DEFAULT_COSTS.slippage
    assert BacktestConfig().commission == DEFAULT_COSTS.commission
    assert BacktestConfig().risk_free_rate == DEFAULT_COSTS.risk_free_rate
    assert unified_sig.parameters["cost_bp"].default == pytest.approx(
        DEFAULT_COSTS.cost_bp
    )


def test_run_strategy_backtest_is_exported():
    from analysis_v2.backtesting import (
        DEFAULT_COSTS,
        TradingCosts,
        run_strategy_backtest,
    )

    assert callable(run_strategy_backtest)
    assert isinstance(DEFAULT_COSTS, TradingCosts)


@pytest.mark.parametrize(
    "name",
    [
        "S1_RegimeConditional",
        "S2_DynamicWeights",
        "S3_FscoreQuality",
        "S4_LowVolDefensive",
    ],
)
def test_regime_strategy_registered_and_conformant(name):
    from analysis_v2.strategies.protocol import Strategy
    from analysis_v2.strategies.registry import ALL_STRATEGIES, strategy_registry

    assert name in ALL_STRATEGIES
    instance = strategy_registry.get(name)
    assert isinstance(instance, Strategy)
    assert instance.name


# ═══════════════════════════════════════════════════════════════════════════
# ADR-0005 — backtest execution-core consolidation guardrails
# ═══════════════════════════════════════════════════════════════════════════

_ML_BACKTEST_DIR = (
    _REPO_ROOT / "analysis_v2" / "ml" / "platform" / "components" / "backtest"
)
_MODULES_REQUIRING_DELEGATION = ("daily_engine.py", "long_only.py")
_DELEGATION_IMPORT_RE = _re.compile(
    r"from analysis_v2\.backtesting\.(strategy_runner|cost_model) import"
)


def _delegates_to_strategy_runner(path: pathlib.Path) -> bool:
    return bool(_DELEGATION_IMPORT_RE.search(path.read_text(encoding="utf-8")))


def test_ml_backtest_components_delegate_execution_core():
    """ml/platform/components/backtest/ must delegate return/cost math to
    analysis_v2.backtesting.strategy_runner / cost_model, per ADR-0005,
    instead of re-implementing the execution core locally."""
    offenders = []
    for name in _MODULES_REQUIRING_DELEGATION:
        path = _ML_BACKTEST_DIR / name
        if not path.exists():
            continue
        if not _delegates_to_strategy_runner(path):
            offenders.append(str(path.relative_to(_REPO_ROOT)))
    assert not offenders, (
        "ml backtest components must import from "
        "analysis_v2.backtesting.strategy_runner/cost_model instead of "
        f"re-implementing execution math locally: {offenders}"
    )


# ═══════════════════════════════════════════════════════════════════════════
# CLI ↔ package interface alignment guardrails
# See docs/design/cli_capability_alignment_20260715.md §6-7.
# ═══════════════════════════════════════════════════════════════════════════

_CLI_COMMANDS_DIR = _REPO_ROOT / "analysis_v2" / "cli_commands"
_ANALYSIS_V2_PKGS = frozenset(
    {
        "core",
        "data",
        "data_download",
        "data_quality",
        "indicators",
        "factors",
        "signals",
        "timing_engine",
        "backtesting",
        "strategies",
        "evaluation",
        "factor_batch",
        "mining",
        "ml",
        "scoring",
        "attribution",
        "visualization",
        "api",
    }
)

# Snapshot taken 2026-07-16 (docs/design/cli_capability_alignment_20260715.md §1).
# This is a "frozen baseline, only shrinks" list, same pattern as
# ALLOWED_SPEARMANR_FILES above: cli_commands/ currently reaches these
# internal submodules directly instead of each package's public root (or a
# declared public sub-API). As each package's facade is completed (§3 of the
# design doc) and cli_commands/ is switched to the public entry point, remove
# the corresponding line here — do NOT add new entries without a matching
# public-API decision recorded in the design doc.
_CLI_DEEP_IMPORT_BASELINE: frozenset[str] = frozenset(
    {
        # attribution.* fully migrated to root imports 2026-07-16 (§3.15) — do
        # not re-add; cli_commands/attribution.py and cli_commands/theme.py both
        # use `from analysis_v2.attribution import X` now.
        "backtesting.chart_utils",
        "backtesting.data_prep",
        "backtesting.engine",
        "backtesting.etf_backtest",
        "backtesting.factor_strategy",
        "backtesting.metrics",
        "backtesting.risk_benchmark",
        "backtesting.risk_drawdown",
        "backtesting.risk_volatility",
        "backtesting.runner",
        "backtesting.trace",
        "backtesting.types",
        "backtesting.walk_forward",
        "core.cache",
        "core.cli_output",
        "core.cli_utils",
        "core.config",
        "core.console",
        "core.dim_score_cache",
        "core.eval_config",
        "core.factor_cache",
        "core.field_mapping",
        "core.ic_core",
        "core.logging_config",
        "core.panel",
        "core.run_context",
        "schemas",
        "schemas.base",
        "schemas.factor_schemas",
        "core.store.manager",
        "core.store.normalize",
        "core.store.parquet",
        "core.symbols",
        "core.theme_cache",
        "core.theme_config",
        "core.transform",
        "core.types",
        # core.md2html: 通用 Markdown→HTML 报告工具（write_md_and_html），被多个
        # cli 报告命令共用；core.sync_lock: 跨进程同步锁工具。均为 core 公共小工具。
        "core.md2html",
        "core.sync_lock",
        # data.context: DataSourceContext 定义处（P6-A3 从 data/abstract_
        # data_source.py 迁入，2026-08-06）。core/__init__.py 故意不在包级 eager
        # re-export（模块顶部注释："避免 core/__init__.py 导入时触发循环导入"），
        # deep import 是唯一正确用法，不是待修复的债务。
        "data.context",
        # data.stock_pools: get_stock_pool 等 6 个函数，P6（2026-08-07）从
        # data/ 搬回 core/（内部改走 data.context.DataSourceContext 取指数
        # 成份股，不再需要绕道 data 包）。core/__init__.py 尚未把它纳入包级
        # re-export 清单，deep import 是当前状态下的正确用法。
        "data.stock_pools",
        # data.abstract_data_source 已随 2026-08-13 旧栈退役物理删除，移出本清单。
        "data._error",
        "data.event_live",
        "data.provider_registry",
        "data.theme_provider",
        # data.router 已随 router.py 物理删除移出本清单（P6-B1，2026-08-07）。
        # data_download.* fully migrated to root imports 2026-07-16 (§3.3) — do
        # not re-add; cli_commands/data.py uses `from analysis_v2.data_download
        # import X` now.
        # P6-B3（2026-08-07）：data_v2→data 改名后，cli_commands/data.py 原本
        # 对 `analysis_v2.data_v2.{domains.market,sources.{akshare,tushare}}`
        # 的深层引用字面上变成了 `analysis_v2.data.*`——不是新增依赖，是改名的
        # 字面结果，同 ALLOWED_REPO_WIDE_LEGACY_DATA_REFERENCE_FILES 的处理
        # 思路一致（见该清单里同一批文件的注释）。data.tushare_adapter 是
        # `_v2_supported_tables()` 判断 lixinger 未迁移时的存在性检查
        # （已有，非新增）。data_download.production、data.news.{concept_
        # extractor,sector_aggregator} 三个是本轮真正新增——`_run_local_
        # aggregate()` 补回 P6-B1 误删的 concept_sentiment/industry_news_
        # sentiment 本地聚合表下载路径，见迁移计划文档"事后全面复查"章节。
        "data.domains.market",
        "data.sources.akshare",
        "data.sources.tushare",
        "data.tushare_adapter",
        "data_download.production",
        "data.news.concept_extractor",
        "data.news.sector_aggregator",
        "evaluation.pipeline.cmd_evaluate",
        "evaluation.pipeline.config",
        "evaluation.pipeline.discovery",
        "evaluation.pipeline.loader",
        "evaluation.pipeline.market_assessment",
        "evaluation.pipeline.market_assessment._presets",
        "evaluation.reporting.eight_dimensions",
        "evaluation.reporting.evaluate_defense_alpha_theme",
        "evaluation.reporting.factor_report",
        "evaluation.reporting.market_assessment",
        "evaluation.reporting.market_assessment.analyst_supplement",
        "evaluation.reporting.market_assessment.blind_spot",
        "evaluation.reporting.market_assessment.charts",
        "evaluation.reporting.market_assessment.dim_framework",
        "evaluation.reporting.market_assessment.dim_significance",
        "evaluation.reporting.market_assessment.factor_audit",
        "evaluation.reporting.market_assessment.four_dim_report",
        "evaluation.reporting.market_assessment.run_all",
        "evaluation.reporting.oos_certificate",
        "evaluation.reporting.unified",
        # evaluation.protocol.package: canonical home of CandidatePackage/
        # CertificatePackage/PackageIO after the reporting.package_protocol
        # shim was removed 2026-07-20 (compatibility_cleanup_plan.md PR1).
        "evaluation.protocol.package",
        "evaluation.statistics",
        "evaluation.statistics.audit",
        "evaluation.statistics.candidate",
        "evaluation.statistics.composite",
        # data_quality.* — moved out of evaluation/statistics/ to the top-level
        # analysis_v2.data_quality package (data QA has zero coupling to the
        # evaluation protocol/ledger; see data quality location discussion).
        "data_quality.adapter_audit",
        "data_quality.audit",
        "data_quality.compare",
        # data_quality.coverage: PR-7（data_quality_refactor_plan_20260805.md）
        # 新增 `analysis-v2 data qa coverage` 子命令，接的是 check_table/
        # ALL_TABLES，同一批 data_quality.* deep import 里的新成员。
        "data_quality.coverage",
        "data_quality.doctor",
        "data_quality.inventory",
        "data_quality.scan",
        "data_quality.scoring_core",
        "data_quality.source_check",
        "data_quality.spot_check",
        "data_quality.validation",
        # evaluation.statistics.scoring.dimension_mapping: canonical home after
        # the evaluation.statistics.dimension_mapping SHIM was removed
        # 2026-08-16（evaluation 分层重构第 3 步）。
        "evaluation.statistics.scoring.dimension_mapping",
        "evaluation.statistics.facade",
        # evaluation.statistics.audit.eval_directory: canonical home after the
        # evaluation.statistics.eval_directory SHIM was removed 2026-08-16
        # (evaluation 分层重构第 3 步)。
        "evaluation.statistics.audit.eval_directory",
        "evaluation.statistics.factor_comparison.full_compare",
        "evaluation.statistics.factor_quality",
        # evaluation.statistics.ic.factor_correlation / .factor_returns: canonical
        # homes after the evaluation.statistics.factor_correlation /
        # factor_returns shims were removed 2026-07-20 (compatibility_cleanup_plan.md PR1).
        "evaluation.statistics.ic.factor_correlation",
        "evaluation.statistics.ic.factor_returns",
        # evaluation.statistics.ic.conditional_ic: 条件 IC 子 API（cond_ic 管道），
        # 与上面 factor_correlation/factor_returns 同属 ic 子包公共入口。
        "evaluation.statistics.ic.conditional_ic",
        "evaluation.statistics.fast_batch_evaluator",
        # evaluation.statistics.ic.ic_stability: canonical home after the
        # evaluation.statistics.ic_stability SHIM was removed 2026-08-16
        # (evaluation 分层重构第 3 步)。
        "evaluation.statistics.ic.ic_stability",
        # evaluation.statistics.audit.ledger: canonical home after the
        # evaluation.statistics.ledger SHIM was removed 2026-08-16
        # (evaluation 分层重构第 3 步)。
        "evaluation.statistics.audit.ledger",
        "evaluation.statistics.quality_gate",
        # evaluation.statistics.scoring.temporal_scoring: compute_temporal_score
        # 单函数工具，未纳入 evaluation/statistics/__init__.py 的 re-export 清单，
        # deep import 是当前状态下的正确用法。canonical home 更新于 2026-08-16
        # （evaluation.statistics.temporal_scoring SHIM 删除，见 evaluation
        # 分层重构第 3 步）。
        "evaluation.statistics.scoring.temporal_scoring",
        "evaluation.statistics.regime.market_state",
        "evaluation.statistics.scoring",
        "evaluation.unified_types",
        "factor_batch.cli",
        "factor_batch.config",
        # factor_batch.publisher: publish_ml_score 单函数，写 ADR-0009 文件契约
        # 产物（ml_data/predictions/），唯一调用方 cli_commands/ml_cmds.py 目前
        # 是 _KNOWN_DEAD_PENDING_TRIAGE 里待裁决的未接线模块，deep import 随该
        # 文件的裁决结果一起处理，不是独立债务。
        "factor_batch.publisher",
        # factors.api.core/api.result/champion_factors/compound/
        # expression.evaluator/expression.safe_eval/external.panel_factor/
        # external.stored_factor fully migrated to root imports 2026-07-16
        # (§3.5) — do not re-add. factors.base stays only because of one
        # pre-existing dead-code path (cli_commands/factor/_meta_cmds.py
        # imports a `Factor` name that doesn't exist in factors.base, caught
        # by a bare except ImportError — a latent bug predating this cleanup,
        # left as-is). factors.expression and factors.external are declared
        # public sub-APIs (design doc §3.5) — importing from them directly is
        # fine and expected, not a violation.
        "factors.base",
        "factors.expression",
        "factors.expression.compiler",
        "factors.external",
        "factors.champions.graduation",
        "factors.external",
        # factors.orthogonalize: 因子正交化工具（pca/gram_schmidt/cholesky），
        # 独立单函数模块，不在 factors/__init__.py 精选的公开面里，deep import
        # 是当前正确用法（2026-08-08 复查确认，非新增违规）。
        "factors.orthogonalize",
        # mining.* / ml.platform alpha-lab entries removed 2026-07-18 —
        # those modules were retired (see ADR-0006 / pre-mining-retirement tag)
        # and no CLI import reaches them anymore; baseline shrinks accordingly.
        # evaluation.reporting.weekly_pipeline: weekly research orchestrator
        # relocated out of retired mining/ — lazily imported by research.py
        # (heavy module: pulls fast_batch_evaluator + composite at import time,
        # so it is deliberately NOT eagerly re-exported from reporting's root).
        "evaluation.reporting.weekly_pipeline",
        # evaluation.link_health: 三层链路健康度诊断（data_health/factor_health/
        # strategy_health/diagnose_pipeline），只在 eval_cmds.py::register() 内部
        # 惰性 import（P0#5），跟 weekly_pipeline 同样的"重模块不做包级 eager
        # re-export"考量，deep import 是当前状态下的正确用法。
        "evaluation.link_health",
        "ml.build_weights",
        "ml.contract",
        "ml.platform.data",
        "ml.platform.ml.train_lightgbm",
        "ml.platform.protocols.context",
        # ml.promotion: PromotionSpec/validate_promotion，唯一调用方
        # cli_commands/ml_cmds.py 目前是 _KNOWN_DEAD_PENDING_TRIAGE 里待裁决的
        # 未接线模块（跟已注册的 cli_commands/ml.py 域名字冲突，见该清单注释），
        # deep import 随该文件的裁决结果一起处理，不是独立债务。
        "ml.promotion",
        "signals.base",
        "signals.entry_overlay",
        "signals.regime",
        # signals.batch: BatchSignalScanner 等批量信号扫描服务，跟
        # signals/__init__.py 精选导出的 SignalBase 子类清单概念不同层
        # （编排服务 vs. 信号检测器），未纳入包级 re-export，deep import 是当前
        # 状态下的正确用法。
        "signals.batch",
        "strategies.comparison",
        "strategies.etf_alpha_two_layer",
        "strategies.legacy.loader",
        "strategies.registry",
        "strategies.strategy_a",
        "timing_engine.calibrate_pipeline",
        "timing_engine.config",
        "timing_engine.engine",
        "timing_engine.formatter",
        "timing_engine.golden_config",
        "timing_engine.market_regime",
        "timing_engine.output",
        "timing_engine.position_monitor",
        "timing_engine.replay_verifier",
        "timing_engine.runner",
        "visualization.charts",
        "visualization.markdown_report",
    }
)


def _scan_cli_deep_imports() -> set[str]:
    """Collect `from analysis_v2.<pkg>.<sub...> import X` module paths used
    anywhere under cli_commands/ (dotted path relative to analysis_v2, e.g.
    "evaluation.pipeline.loader")."""
    deep: set[str] = set()
    for pyfile in sorted(_CLI_COMMANDS_DIR.rglob("*.py")):
        try:
            tree = ast.parse(pyfile.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
                continue
            parts = node.module.split(".")
            if (
                len(parts) < 3
                or parts[0] != "analysis_v2"
                or parts[1] not in _ANALYSIS_V2_PKGS
            ):
                continue
            deep.add(".".join(parts[1:]))
    return deep


def test_cli_deep_imports_frozen():
    """cli_commands/ must not grow NEW deep imports into package internals.

    Each package should expose a stable public root (or a declared public
    sub-API — see docs/design/cli_capability_alignment_20260715.md §3) for
    cli_commands/ to consume. The baseline above is the current (2026-07-16)
    set of internal paths CLI already reaches into; it is expected to shrink
    as each package's facade is completed, never grow.
    """
    current = _scan_cli_deep_imports()
    new_violations = current - _CLI_DEEP_IMPORT_BASELINE
    assert not new_violations, (
        f"cli_commands/ imports NEW internal package paths not in the frozen "
        f"baseline:\n  {chr(10).join('  ' + v for v in sorted(new_violations))}\n\n"
        f"Either import from the package's public root/sub-API instead, or "
        f"if this is an intentional new public sub-API, add it to "
        f"_CLI_DEEP_IMPORT_BASELINE with a note in the design doc."
    )


_KNOWN_BAK_FILES: frozenset[str] = frozenset(
    {
        "analysis_v2/core/theme_cache.py.bak",
        "analysis_v2/core/__init__.py.bak",
        "analysis_v2/strategies/industry_rotation.py.bak",
        "analysis_v2/ml/platform/components/strategy/production_strategies.py.bak",
        "analysis_v2/ml/platform/components/strategy/strategy.py.bak",
    }
)


def test_no_theme_backup_files():
    """Editor/backup artifacts (*.bak, *.bak2, *.orig, ...) must not be
    committed under analysis_v2/ — they are dead weight, not documentation."""
    offenders = [
        str(p.relative_to(_REPO_ROOT))
        for p in (_REPO_ROOT / "analysis_v2").rglob("*")
        if p.is_file()
        and p.suffix in (".bak", ".bak2", ".orig", ".swp")
        and str(p.relative_to(_REPO_ROOT)) not in _KNOWN_BAK_FILES
    ]
    assert not offenders, f"Backup/editor artifacts committed: {offenders}"


def test_no_parallel_cli_entrypoints():
    """analysis_v2/<pkg>/cli.py and __main__.py are parallel entry points to
    the single analysis-v2 CLI (analysis_v2/cli_commands/) and must not
    proliferate further while migration is in progress (§4, §7 P3 of the
    design doc). analysis_v2/attribution/cli.py was merged into
    cli_commands/attribution.py and removed 2026-07-16 — do not re-add it.
    This baseline records the remaining known five; new packages must not
    add their own cli.py/__main__.py."""
    known = {
        "analysis_v2/data_download/cli.py",
        "analysis_v2/factor_batch/cli.py",
        "analysis_v2/factor_batch/__main__.py",
        "analysis_v2/timing_engine/cli.py",
        "analysis_v2/timing_engine/__main__.py",
    }
    found = {
        str(p.relative_to(_REPO_ROOT))
        for p in (_REPO_ROOT / "analysis_v2").rglob("*.py")
        if p.name in ("cli.py", "__main__.py")
        and p != _REPO_ROOT / "analysis_v2" / "cli.py"  # the real entry point
        and "cli_commands" not in p.parts
        and "evaluation"
        not in p.parts  # evaluation/cli/ is a subpackage, tracked separately
    }
    new_entrypoints = found - known
    assert not new_entrypoints, (
        f"New parallel CLI entry point(s) outside cli_commands/: "
        f"{sorted(new_entrypoints)}. All CLI surface must go through "
        f"analysis_v2/cli_commands/ (see design doc §4, §P3)."
    )


def test_scoring_root_exports_public_facade():
    """analysis_v2.scoring must export its consumer-facing symbols at the
    package root (fixed 2026-07-16 — previously __init__.py had zero exports
    and every caller reached into scoring.etf/.fund/.portfolio/.crowding)."""
    from analysis_v2 import scoring

    for name in (
        "ETFEvaluator",
        "FundScorer",
        "evaluate_portfolio",
        "render_portfolio_report",
        "CrowdingConfig",
        "compute_crowding_score",
        "render_dashboard_ascii",
    ):
        assert hasattr(scoring, name), (
            f"analysis_v2.scoring missing root export: {name}"
        )
        assert name in scoring.__all__


# ─────────────────────────────────────────────────────────────────────────
# Guard: no NEW pd.read_parquet() bypass of core.FactorCache
# ─────────────────────────────────────────────────────────────────────────
#
# core/data 的 parquet 缓存读写单一入口是 core.FactorCache（见
# core/storage.py）。core/, data/, data_download/ 是存储/适配器实现层，直连
# parquet 是其职责，不在扫描范围内。以下包中已有的直连点通过
# ALLOWED_READ_PARQUET_FILES 冻结为历史基线（见项目审查 2026-07-20 /
# BUGS.md E1），只应缩小，不应增长。

READ_PARQUET_SCAN_ROOTS: list[pathlib.Path] = [
    pathlib.Path("analysis_v2/api"),
    pathlib.Path("analysis_v2/backtesting"),
    pathlib.Path("analysis_v2/cli_commands"),
    pathlib.Path("analysis_v2/data_quality"),
    pathlib.Path("analysis_v2/evaluation"),
    pathlib.Path("analysis_v2/factor_batch"),
    pathlib.Path("analysis_v2/factors"),
    pathlib.Path("analysis_v2/ml"),
    pathlib.Path("analysis_v2/scoring"),
    pathlib.Path("analysis_v2/strategies"),
]

# Paths relative to analysis_v2/.
ALLOWED_READ_PARQUET_FILES: frozenset[str] = frozenset(
    {
        "api/__init__.py",
        "backtesting/regime_timing.py",
        "cli_commands/backtest.py",
        "cli_commands/beta.py",
        "cli_commands/data.py",
        "cli_commands/evaluation.py",
        "data_quality/audit.py",
        "data_quality/coverage.py",
        "data_quality/inventory.py",
        "data_quality/scoring_rules.py",
        "data_quality/spot_check.py",
        "data_quality/symbols.py",
        # CLI 直读 concept_member 板块成分元数据（meta/concept_member/），
        # 属 FactorCache.load_market_panel()（仅索引 stock_daily）不覆盖的数据，
        # 与 cb_factors/cta_factors 同类合理例外。
        "cli_commands/etf.py",
        "cli_commands/factor/eval_by_index.py",
        "cli_commands/market/index_analysis.py",
        "cli_commands/market/sentiment.py",
        "cli_commands/market_report.py",
        "cli_commands/market_state.py",
        "cli_commands/ml.py",
        "cli_commands/research.py",
        "cli_commands/viz.py",
        # 2026-08-16: consensus_revision_real_eval.py / etf_beta_real_eval.py /
        # monitor_industry_reversal.py / monitor_prp_sign.py 迁到 scripts/research_eval/
        # 后不再落在 READ_PARQUET_SCAN_ROOTS 扫描范围内，四条记录随迁移一起移除
        # （evaluation 分层重构第 1 步，见
        # docs/design/evaluation_layering_design_20260807.md）。
        "evaluation/gates/cross_pool_gate.py",
        "evaluation/protocol/package.py",
        "evaluation/reporting/market_assessment/factor_loader.py",
        "evaluation/reporting/unified.py",
        "evaluation/statistics/composite/builder.py",
        "evaluation/statistics/composite/core.py",
        "evaluation/statistics/factor_quality/cleaning.py",
        "evaluation/statistics/fast_batch_evaluator.py",
        "evaluation/statistics/regime/market_state.py",
        "factor_batch/_phase_compute.py",
        "factor_batch/_phase_write.py",
        "factor_batch/backfill.py",
        "factor_batch/consolidation/merge.py",
        # 排查结论（非待收口债务）：可转债（data/cb/）、CTA 期货（data_cache/futures_cta/）
        # 是 FactorCache.load_market_panel() 完全不覆盖的资产类别（该方法只索引股票的
        # market_data/daily/stock_daily/）——没有可迁移的统一入口，直连是合理例外。
        "factors/cb_factors.py",
        "factors/consensus_revision.py",
        "factors/cta_factors.py",
        "factors/dragon_tiger.py",
        "factors/exclusion/st_filter.py",
        "factors/external/stored_factor.py",
        "factors/factor_momentum.py",
        "ml/contract.py",
        "ml/platform/adapters/parquet.py",
        "ml/platform/data/data_adapter.py",
        "ml/platform/data/panel_loader.py",
        "ml/platform/data/pit_panel.py",
        "ml/platform/ml/v3_ml/feature_store.py",
        "scoring/etf/_achievement_io.py",
        "scoring/etf/scorer.py",
        "scoring/fund/scorer.py",
        "scoring/portfolio/evaluate.py",
        "strategies/legacy/loader.py",
        "strategies/legacy/strat_01_etf_premium.py",
    }
)


def _find_read_parquet_users(root: pathlib.Path) -> list[str]:
    """Scan root/ for files calling pd.read_parquet(...) / pandas.read_parquet(...).

    Returns paths relative to *root* (not analysis_v2/). Unlike the spearmanr
    scan, ``__init__.py`` is NOT skipped — api/__init__.py itself has real
    read_parquet call sites.
    """
    users: list[str] = []
    for pyfile in sorted(root.rglob("*.py")):
        try:
            tree = ast.parse(pyfile.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "read_parquet"
                and isinstance(func.value, ast.Name)
                and func.value.id in ("pd", "pandas")
            ):
                users.append(pyfile.relative_to(root).as_posix())
                break
    return users


def test_no_new_read_parquet_bypass():
    """No NEW file should call pd.read_parquet()/pandas.read_parquet() directly.

    core.FactorCache is the single entry point for parquet-backed factor/market
    data. New code should go through it instead of reading parquet files
    directly; existing direct call sites are grandfathered in
    ALLOWED_READ_PARQUET_FILES pending migration.
    """
    violators: list[str] = []
    for root in READ_PARQUET_SCAN_ROOTS:
        prefix = f"{root.name}/"
        for relpath in _find_read_parquet_users(root):
            fullpath = prefix + relpath
            if fullpath not in ALLOWED_READ_PARQUET_FILES:
                violators.append(fullpath)

    assert not violators, (
        f"Found NEW file(s) calling pd.read_parquet()/pandas.read_parquet() "
        f"directly, bypassing core.FactorCache:\n"
        f"  {chr(10).join('  ' + v for v in violators)}\n\n"
        f"Route parquet reads through core.FactorCache instead.\n\n"
        f"To allowlist a file (only for genuinely low-level storage/adapter "
        f"code that can't reasonably use FactorCache), add it to "
        f"ALLOWED_READ_PARQUET_FILES with a comment explaining why."
    )


# ══════════════════════════════════════════════════════════════════
# Zero dead code (C4) — cli_commands/ register() must be reachable
# ══════════════════════════════════════════════════════════════════
#
# 2026-07-28 P0.5 死代码清理实测（见
# docs/research/code_config_doc_boundary_20260728.md §6）：写了
# register()/register_into() 但从未接进 _DOMAIN_SPECS、全库零引用的模块
# 会长期潜伏没人发现——pipeline_cli.py 就是手册里"后台任务查询不了"的
# 根因（功能写好了，没接线）。本测试冻结当前已知的两类例外，禁止再
# 静默新增第三类"没人管的死代码"。

# 已知：不在顶层 _DOMAIN_SPECS，但被某个已注册域内部用别名 import 接线
# （如 `from ...market_state import register as _register_state`），真实可达。
_KNOWN_SUBWIRED_CLI_MODULES: frozenset[str] = frozenset(
    {
        "evaluation",  # eval_cmds.py -> _register_evaluation
        "external",  # factor/__init__.py -> _register_external
        "market_4d",  # market/__init__.py -> _register_dims
        "market_assessment",  # market/__init__.py -> _register_assess
        "market_state",  # market/__init__.py -> _register_state
        "data_audit",  # data.py -> _register_audit
    }
)

# 已知：确认未接线，且与已注册命令有实质性概念重叠（至少 3 套"weekly"、
# 2 套"市场报告"），需要先逐一对比实际输出才能判断该留哪个/怎么合并——
# 不是"先放着"，是"需要调研才能下判断"，跟踪见 boundary 文档 §6/§7。
# 新增到本清单必须同时更新该文档，不允许静默豁免。
_KNOWN_DEAD_PENDING_TRIAGE: frozenset[str] = frozenset(
    {
        "_weekly_cmds",  # 因子维度深度周报；与 research_cmds.py 的 `eval weekly` 撞名
        "market_report",  # 每日市场报告；与 `market state`/`market assess` 疑似重叠
        # report_commands 已于 2026-07-30 接进 _DOMAIN_SPECS（见
        # cli_commands/__init__.py "report" 域），此处旧条目已移除。
        # ml_cmds（2026-08-08 复查新发现）：train/predict/promote/list/inspect，
        # 跟已注册的 cli_commands/ml.py（build-weights/list-scores/list-weights）
        # 在 register() 里注册的是**同一个顶层子命令名 "ml"**——直接接进
        # _DOMAIN_SPECS 会造成 argparse 子命令冲突，需要先决定是合并成一个 ml
        # 域（train/predict/promote + build-weights/list-scores/list-weights）
        # 还是改名/取舍其中一个，不是排期问题，是需要人工拍板的产品决策，见
        # docs/research/code_config_doc_boundary_20260728.md §6/§7。
        "ml_cmds",
    }
)


def _cli_command_register_functions() -> dict[str, set[str]]:
    """顶层 cli_commands/*.py（不含子包）里定义的 register/register_into 函数。"""
    root = _REPO_ROOT / "analysis_v2" / "cli_commands"
    result: dict[str, set[str]] = {}
    for f in sorted(root.glob("*.py")):
        if f.name == "__init__.py":
            continue
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        fns = {
            n.name
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef)
            and n.name in ("register", "register_into")
        }
        if fns:
            result[f.stem] = fns
    return result


def _is_wired_elsewhere(mod_name: str, fn_names: set[str]) -> bool:
    """精确判断：cli_commands/ 下是否有 `from ...<mod_name> import <fn>` 这类引用。

    用 AST 而非字符串 grep，避免 `import register` 这种宽泛 pattern 把任意
    模块自己的 `from .x import register` 语句误判成"引用了 mod_name"。
    """
    root = _REPO_ROOT / "analysis_v2" / "cli_commands"
    for f in root.rglob("*.py"):
        if f.stem == mod_name:
            continue
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module == mod_name or node.module.endswith(f".{mod_name}"):
                    if any(alias.name in fn_names for alias in node.names):
                        return True
    return False


def test_no_new_dead_cli_modules():
    """cli_commands/ 顶层模块的 register()/register_into() 必须可达。

    新模块出现在这里意味着：要么接线（加进 _DOMAIN_SPECS，或被某个已注册
    域内部 import），要么确认是重复实现直接删除，要么明确加入
    _KNOWN_DEAD_PENDING_TRIAGE 并同步更新
    docs/research/code_config_doc_boundary_20260728.md §6/§7——
    不允许静默出现第三种"写了没人管"的状态。
    """
    from analysis_v2.cli_commands import _DOMAIN_SPECS

    domain_modules = {path.rsplit(".", 1)[1] for _, path in _DOMAIN_SPECS}
    module_fns = _cli_command_register_functions()

    unreachable = []
    for mod, fns in module_fns.items():
        if mod in domain_modules:
            continue
        if mod in _KNOWN_SUBWIRED_CLI_MODULES:
            continue
        if mod in _KNOWN_DEAD_PENDING_TRIAGE:
            continue
        if _is_wired_elsewhere(mod, fns):
            continue
        unreachable.append(mod)

    assert not unreachable, (
        f"cli_commands/ 发现新的不可达 register() 模块：{sorted(unreachable)}。\n"
        f"处置方式：接线（_DOMAIN_SPECS 或某已注册域内部 import）／确认重复"
        f"后删除／加入 _KNOWN_DEAD_PENDING_TRIAGE 并同步更新 boundary 文档。"
    )


def test_known_dead_pending_triage_entries_still_exist_and_unwired():
    """_KNOWN_DEAD_PENDING_TRIAGE 白名单不能变成一份没人清理的死名单。

    条目一旦被接线或删除，必须同时从这里移除——否则白名单本身也会
    腐化成"记录了但没人看"的东西，违背零死代码约束的初衷。
    """
    from analysis_v2.cli_commands import _DOMAIN_SPECS

    domain_modules = {path.rsplit(".", 1)[1] for _, path in _DOMAIN_SPECS}
    root = _REPO_ROOT / "analysis_v2" / "cli_commands"

    stale = []
    for mod in _KNOWN_DEAD_PENDING_TRIAGE:
        py_path = root / f"{mod}.py"
        if not py_path.exists():
            stale.append(f"{mod}: 文件已不存在，应从 _KNOWN_DEAD_PENDING_TRIAGE 移除")
        elif mod in domain_modules:
            stale.append(
                f"{mod}: 已接进 _DOMAIN_SPECS，应从 _KNOWN_DEAD_PENDING_TRIAGE 移除"
            )

    assert not stale, "\n".join(stale)


# ═══════════════════════════════════════════════════════════════════════════
# 2026-08-13：test_no_abstractmethod_in_data_source_mixins /
# test_router_abstractmethods_erasure_hack_not_reintroduced 两条门禁随
# `analysis_v2/data/abstract_data_source.py` 物理删除而移除。
#
# 它们守护的失效模式是："给数据源基类加 @abstractmethod → 全部 16 个 adapter
# 被迫补 stub → router/storage 只能手工擦除 __abstractmethods__ 才能实例化"。
# 旧栈 adapter 已全部退役（`data/sources/` 用 FETCHERS 字典分发，不存在需要
# 满足 ABC 契约的子类），这条失效链没有可复活的载体，门禁失去对象。
# 历史实现见 git tag 之前的版本 / docs/plans/data_layer_workplan_20260729.md。
# ═══════════════════════════════════════════════════════════════════════════


# ─────────────────────────────────────────────────────────────────────────
# Guard: no NEW parquet write bypass of core.store.StoreManager
# ─────────────────────────────────────────────────────────────────────────
#
# core.store.manager.StoreManager (core/store/manager.py) is the single write
# entry point that runs schema validation + quality_gate before persisting.
# Direct ``df.to_parquet(...)`` or ``write_atomic_parquet(...)`` calls bypass
# both checks. core/, data/, data_download/ are the storage/adapter layer and
# are excluded from this scan (same rationale as READ_PARQUET_SCAN_ROOTS).
# The 23 existing direct-write call sites below are frozen as a historical
# baseline (found 2026-07-28 via AST scan) pending migration to
# StoreManager.upsert_write — see docs/design/core_pipeline_convergence_plan_20260728.md
# §6 P4. This baseline should only shrink, never grow.

WRITE_PARQUET_SCAN_ROOTS: list[pathlib.Path] = [
    pathlib.Path("analysis_v2/api"),
    pathlib.Path("analysis_v2/backtesting"),
    pathlib.Path("analysis_v2/cli_commands"),
    pathlib.Path("analysis_v2/data_quality"),
    pathlib.Path("analysis_v2/evaluation"),
    pathlib.Path("analysis_v2/factor_batch"),
    pathlib.Path("analysis_v2/factors"),
    pathlib.Path("analysis_v2/ml"),
    pathlib.Path("analysis_v2/scoring"),
    pathlib.Path("analysis_v2/strategies"),
]

# Paths relative to analysis_v2/.
ALLOWED_WRITE_PARQUET_FILES: frozenset[str] = frozenset(
    {
        "cli_commands/data.py",
        "cli_commands/etf.py",
        "cli_commands/factor/_cache_cmds.py",
        "cli_commands/factor/_eval_cmds.py",
        # cli_commands/factor/_compute_cmds.py: `factor orthogonalize` 子命令把
        # 正交化结果写到 TEMP_FACTOR_DIR/orthogonalize/ 一次性诊断输出目录，
        # 不是 schemas/contracts 里登记的 107 张表之一，不适用 StoreManager 的
        # schema 校验（2026-08-08 复查新纳入）。
        "cli_commands/factor/_compute_cmds.py",
        # cli_commands/ml_cmds.py: `ml predict --output` 写用户指定的任意路径
        # （诊断/一次性导出用途）。该文件本身目前是 _KNOWN_DEAD_PENDING_TRIAGE
        # 里待裁决的未接线模块（跟 cli_commands/ml.py 的 "ml" 命名冲突），随其
        # 裁决结果一起处理（2026-08-08 复查新纳入）。
        "cli_commands/ml_cmds.py",
        "cli_commands/fusion.py",
        "cli_commands/market/sentiment.py",
        "cli_commands/market_state.py",
        "data_quality/audit.py",
        "evaluation/protocol/package.py",
        "evaluation/statistics/regime/market_state.py",
        "factor_batch/_phase_compute.py",
        "factor_batch/_phase_write.py",
        "factor_batch/backfill.py",
        "factor_batch/consolidation/merge.py",
        # factor_batch/publisher.py: publish_ml_score() 写 ADR-0009 文件契约
        # 产物到 ml_data/predictions/<name>/<version>/scores.parquet——ML
        # ScorePanel 不在 107 张表 schema 注册表里，按设计就应该是文件落盘，
        # 不走 StoreManager（2026-08-08 复查新纳入）。
        "factor_batch/publisher.py",
        "factors/champions/ingest.py",
        "ml/artifacts.py",  # 训练产物（oof_predictions.parquet），非登记表，同上（2026-08-08 复查新纳入）
        "ml/contract.py",
        "ml/platform/data/panel_loader.py",
        "ml/platform/ml/train_lightgbm.py",
        "ml/platform/ml/v3_ml/feature_store.py",
        "scoring/etf/_achievement_io.py",
        "scoring/etf/scorer.py",
    }
)


def _find_write_parquet_users(root: pathlib.Path) -> list[str]:
    """Scan root/ for files calling ``X.to_parquet(...)`` or
    ``write_atomic_parquet(...)`` (imported bare or as ``module.write_atomic_parquet``).

    Returns paths relative to *root* (not analysis_v2/).
    """
    users: list[str] = []
    for pyfile in sorted(root.rglob("*.py")):
        try:
            tree = ast.parse(pyfile.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in (
                "to_parquet",
                "write_atomic_parquet",
            ):
                users.append(pyfile.relative_to(root).as_posix())
                break
            if isinstance(func, ast.Name) and func.id == "write_atomic_parquet":
                users.append(pyfile.relative_to(root).as_posix())
                break
    return users


def test_no_new_write_parquet_bypass():
    """No NEW file should call ``.to_parquet()``/``write_atomic_parquet()`` directly.

    core.store.manager.StoreManager is the single write entry point that runs
    schema validation + quality_gate before persisting. New code should go
    through it (``StoreManager.upsert_write``) instead of writing parquet
    files directly; existing direct call sites are grandfathered in
    ALLOWED_WRITE_PARQUET_FILES pending migration.
    """
    violators: list[str] = []
    for root in WRITE_PARQUET_SCAN_ROOTS:
        prefix = f"{root.name}/"
        for relpath in _find_write_parquet_users(root):
            fullpath = prefix + relpath
            if fullpath not in ALLOWED_WRITE_PARQUET_FILES:
                violators.append(fullpath)

    assert not violators, (
        f"Found NEW file(s) calling .to_parquet()/write_atomic_parquet() "
        f"directly, bypassing core.store.manager.StoreManager (and its "
        f"schema validation + quality_gate):\n"
        f"  {chr(10).join('  ' + v for v in violators)}\n\n"
        f"Route parquet writes through StoreManager.upsert_write instead.\n\n"
        f"To allowlist a file (only for genuinely low-level storage/adapter "
        f"code that can't reasonably use StoreManager), add it to "
        f"ALLOWED_WRITE_PARQUET_FILES with a comment explaining why."
    )


# 数据量太大、故意不进全市场批量下载计划的表——`TableDef.access` 必须是
# "live"/"live_cached"，不能是默认的 "local"。这是个显式白名单而不是从
# `sync=()` 反推：`sync=()` 目前大多数情况下只是表示"还没接 data_v2 的新
# 下载引擎、仍在走 legacy data_download/fetcher.py"，不代表"不该有本地
# 数据"——用 `sync=()` 反推 access 会把几十张正常表也误判进来。真正的
# 判据只有"这张表的数据量级/接口限频决定了不能整表预下载"这一条，人工
# 判断，跟着 access 的字段注释一起维护。
KNOWN_NOT_LOCAL_ONLY_TABLES: frozenset[str] = frozenset(
    {
        "stock_minute",  # 全市场分钟线，量太大不能预下载；Tushare stk_mins 还有 1 次/小时限频
        "index_minute",  # 同上，指数分钟线
    }
)


def test_intraday_scale_tables_are_not_local_only_access():
    """`KNOWN_NOT_LOCAL_ONLY_TABLES` 里的表必须声明 `access != "local"`。

    这条锁定的是一个真实犯过的错误：`stock_minute`/`index_minute` 数据量
    太大不能整表预下载，`TableDef.access` 字段引入之前，`data.View` 一
    度把它们当成普通本地表接了一个读本地 parquet 分区的 reader——那个分区
    目录从来没有任何管道写过，调用方（日内因子）因此静默拿到空结果、算出
    全 NaN，不报错也不警告。见
    docs/plans/data_v2_migration_plan_20260803.md P5 "日内数据" 讨论。

    双向校验：清单里的表 access 不能是默认的 "local"；反过来，不在清单里
    的表如果被人改成非 "local" access，这条测试不管——那是应该发生的事，
    只是提醒改动的人把表名加进清单，保持这份"为什么"的记录跟代码同步。
    """
    from analysis_v2.schemas import _load_all_table_defs

    tds = {td.name: td for td in _load_all_table_defs()}
    missing = sorted(KNOWN_NOT_LOCAL_ONLY_TABLES - tds.keys())
    assert not missing, (
        f"KNOWN_NOT_LOCAL_ONLY_TABLES 里的表在 schemas/contracts/ 里已经不存在，"
        f"清理一下这份清单：{missing}"
    )
    offenders = [
        name for name in KNOWN_NOT_LOCAL_ONLY_TABLES if tds[name].access == "local"
    ]
    assert not offenders, (
        "以下表在 KNOWN_NOT_LOCAL_ONLY_TABLES 里（数据量太大不能整表预下载），"
        '但 TableDef.access 仍是默认的 "local"——本地 parquet 分区大概率从未'
        "被任何管道写过，读到的会是永远的空结果而不报错。请在对应 "
        'schemas/contracts/*.py 里显式声明 access="live" 或 '
        '"live_cached"：\n  ' + "\n  ".join(sorted(offenders))
    )


# 2026-08-11：akshare_adapter.py/tushare_adapter.py/eastmoney_adapter.py
# 直接删除（按用户指示，不迁移）时，`_REPO_WIDE_SCAN_EXCLUDE_DIRS` 里
# `scripts/` 本来就是有意排除项（见该常量上方注释：P6 阶段用户已决定
# scripts/ 不做迁移，只在最终删除阶段直接删引用），所以那条门禁没报警是
# 设计使然。但 `scripts/` 下有 964 个 .py 文件（历代研究脚本堆积，多数
# 无测试覆盖、状态不明），把"新旧栈引用"门禁整个扩到这里会立刻炸出大量
# 与本次改动无关的历史债务，不是这次要解决的问题——那是单独一项治理工作。
#
# 这里只锁定这次真正修复过的 3 个"仍在用、仍有测试覆盖"的 scripts/
# 文件（auction_minute_data/pipeline.py 有 tests/test_auction_minute_
# pipeline.py 覆盖；announcement_pit/collector.py、d0_probe.py 是 D0/D1
# 研究管线组件），确保它们的 import 不会因为 analysis_v2/data/ 下的
# 文件被后续改动悄悄删除而崩溃——这正是这次删三个 adapter 时真实发生过
# 的问题（19 个 scripts/ 文件里 11 个顶层 import 直接崩，事后才发现，
# 因为没有任何测试覆盖 scripts/ 的可导入性）。
_MAINTAINED_SCRIPTS_MUST_IMPORT: tuple[str, ...] = (
    "scripts.auction_minute_data.pipeline",
    "scripts.research.announcement_pit.collector",
    "scripts.research.announcement_pit.d0_probe",
)


def test_maintained_scripts_stay_importable():
    """有测试覆盖/仍在用的 scripts/ 模块必须能正常 import。

    不是"scripts/ 全量健康检查"（964 个文件里大量是无人维护的历史研究
    脚本，那是另一个量级的治理问题）——只覆盖已知仍在用、且这次 adapter
    删除事故里真实崩过的那几个模块，防止同类回归。
    """
    import importlib

    failures: list[str] = []
    for mod_name in _MAINTAINED_SCRIPTS_MUST_IMPORT:
        try:
            importlib.import_module(mod_name)
        except Exception as exc:
            failures.append(f"{mod_name}: {type(exc).__name__}: {exc}")
    assert not failures, (
        "以下 scripts/ 模块 import 失败（可能是 analysis_v2/ 下某个模块被"
        "删除/改名，但没有同步更新这个调用点）：\n  " + "\n  ".join(failures)
    )


def test_no_portfolio_lab_import():
    """ADR-0014 硬规则 1：analysis_v2 不得依赖 portfolio_lab。

    ``portfolio_lab/`` 是组合构建层的暂存包，等待迁出到独立项目。
    依赖方向是单向的——``portfolio_lab`` 可以 import ``analysis_v2``
    （它是因子平台的消费方，与 ADR-0006 的 qsearch 同构），反向禁止。
    一旦主链开始依赖它，"整体迁出"就变成了考古。
    """
    root = pathlib.Path(__file__).resolve().parents[1] / "analysis_v2"
    pattern = _re.compile(r"^\s*(from\s+portfolio_lab|import\s+portfolio_lab)")
    offenders = []
    for path in root.rglob("*.py"):
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if pattern.match(line):
                offenders.append(f"{path.relative_to(root.parent)}:{lineno}: {line.strip()}")
    assert not offenders, (
        "analysis_v2 不得 import portfolio_lab（ADR-0014 硬规则 1）:\n"
        + "\n".join(offenders)
    )


def test_combine_is_layer1_pure():
    """ADR-0014 硬规则 2：`factors/combine/` 不得依赖任何上层。

    这是因子合成能待在 Layer 1 的前提，也是当年它下不来的原因——原算子协议
    第四个参数要求 ``StrategyMeta``（Layer 2.5），于是别处要用只能重抄一份，
    仓库因此长出 6 份合成实现。协议改成结构化的 ``spec`` 之后这条才立得住。
    """
    combine_dir = pathlib.Path(__file__).resolve().parents[1] / "analysis_v2" / "factors" / "combine"
    forbidden = {"strategies", "backtesting", "ml", "evaluation", "cli_commands"}
    offenders = []
    for path in sorted(combine_dir.rglob("*.py")):
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            m = _IMPORT_RE.match(line)
            if m and m.group(1) in forbidden:
                offenders.append(f"{path.name}:{lineno}: {line.strip()}")
    assert not offenders, (
        "factors/combine/ 必须保持 Layer 1 纯净（ADR-0014 硬规则 2）:\n"
        + "\n".join(offenders)
    )


def test_no_second_factor_combine_implementation():
    """ADR-0014 硬规则 2：因子合成只有 `factors/combine/` 一家。

    机械判据：`strategies/` / `backtesting/` / `ml/` 下不得再出现
    ``@register_compose`` / ``@register_combine`` 的算子定义——新算子一律
    注册进 Layer 1 的注册表。转发壳（只 import 不定义）不受影响。
    """
    root = pathlib.Path(__file__).resolve().parents[1] / "analysis_v2"
    decorator = _re.compile(r"^\s*@register_(?:compose|combine)\(")
    # 具名豁免：decay_gated 不是纯粹的合成算法，而是包在合成算子外面的
    # 策略层闸门（要构造 StrategyMeta 喂 DecayMonitor，依赖两个 Layer 2.5
    # 类型），所以它留在策略层并从那里注册进共享注册表。被它包装的算子仍然
    # 全部来自 factors/combine——"一种算法一份实现"没有破。
    allowed = {root / "strategies" / "_runtime" / "weight" / "decay_gate.py"}
    offenders = []
    for pkg in ("strategies", "backtesting", "ml"):
        for path in sorted((root / pkg).rglob("*.py")):
            if path in allowed:
                continue
            for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if decorator.match(line):
                    offenders.append(
                        f"{path.relative_to(root.parent)}:{lineno}: {line.strip()}"
                    )
    assert not offenders, (
        "因子合成算子只能注册在 factors/combine/（ADR-0014 硬规则 2）:\n"
        + "\n".join(offenders)
    )

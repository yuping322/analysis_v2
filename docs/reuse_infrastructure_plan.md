# 复用基础设施方案

> 目标：让 Agent 和脚本自然复用 FactorCache/FactorEval/API/CLI，不再从零实现。
>
> 现状：520 个脚本中 348 个（93.3%）不复用任何设施，评估脚本从 v1 复制到 v7。

## 核心问题

| # | 问题 | 数据 | 根因 |
|---|------|------|------|
| 1 | 不知道有设施 | 203 个脚本 import analysis_v2 但只用 config 路径 | 文档有但 Agent 不读 |
| 2 | 脚本惯性复制 | v1→v7 共 17 个版本 ~12,000 行 | 复制比思考快 |
| 3 | Agent 模仿旧代码 | 82 个脚本照搬 akshare | 旧脚本是最容易获取的"文档" |
| 4 | CLI 冷启动慢 | 首次 5-15s import 延迟 | Agent 误认为命令本身慢 |
| 5 | API 无人知 | analysis_v2.api 只有 1 个脚本用 | 文档里有但自然语言难索引 |
| 6 | 无强制机制 | 用不用设施没人管 | 纯设计驱动，无自动化检查 |

## 方案结构

```
复用基础设施方案
├── 1. 强制检测层（自动化，写就跑不掉）
│   ├── 1a. Pre-commit lint: 检测反模式
│   ├── 1b. Ruff 插件: 自定义规则
│   └── 1c. CI 门禁: 新脚本必须通过
├── 2. Agent 触发层（进入就引导）
│   ├── 2a. AGENTS.md 强化版路由器
│   ├── 2b. 必查命令包装为脚本
│   └── 2c. .claude.md / .cursorrules 同步
├── 3. 基础设施改进层（降低摩擦）
│   ├── 3a. 简化 API 入口
│   ├── 3b. CLI 加速（lazy import + warmup）
│   ├── 3c. FactorCache 模糊匹配
│   └── 3d. 数据源哨兵（import 拦截警告）
├── 4. 脚本迁移层（清理存量）
│   ├── 4a. 评估类脚本统一
│   ├── 4b. 数据下载类脚本统一
│   └── 4c. 因子计算类脚本统一
└── 5. 长期治理
    ├── 5a. API 调用计数 + 仪表盘
    ├── 5b. 废弃路径标记
    └── 5c. 定期 review
```

---

## 1. 强制检测层

让"用不用设施"不再靠自觉，而是自动化阻断。

### 1a. Pre-commit Lint：脚本反模式检测

添加 `tools/audit/lint_script_reuse.py`，扫描新提交/修改的 `.py` 文件，对以下模式报错：

| 反模式 | 检测规则 | 建议替代 |
|--------|---------|---------|
| `import akshare` | 源码 contain `import akshare` | `analysis-v2 data sync` |
| `import tushare` | 源码 contain `import tushare` | `AutoDataSource` |
| `import baostock` | 源码 contain `import baostock` | `AutoDataSource` |
| `pd.read_parquet` + 遍历目录 | `read_parquet` + `os.listdir` / `glob` / `iterdir` | `FactorCache.get()` |
| `scipy.stats.spearmanr` | `spearmanr` 出现在非测试文件 | `FactorEval.ic()` |
| `df.corr(method='spearman')` | `corr.*spearman` | `FactorEval.ic()` |
| 自己算 returns | `shift\s*\(` 或 `pct_change\s*\(` 用于收益率 | `FactorCache.with_returns()` |
| 自己分组收益 | `qcut` 或 `cut` 在非工具库 | `FactorEval.group_returns()` |

```bash
# Pre-commit 配置示例 (.pre-commit-config.yaml)
repos:
  - repo: local
    hooks:
      - id: script-reuse-lint
        name: Script reuse lint
        entry: python3 tools/audit/lint_script_reuse.py
        language: system
        types: [python]
```

检测到违规时输出：

```
scripts/eval_my_factor.py:12:  import akshare → 请用 analysis-v2 data sync
scripts/eval_my_factor.py:45:  scipy.stats.spearmanr → 请用 FactorEval.ic()
scripts/eval_my_factor.py:67:  pd.qcut → 请用 FactorEval.group_returns()
✗ 拒绝提交: 3 个反模式违反了复用规范
```

### 1b. Ruff 插件规则（可选深度集成）

如果项目用 ruff，可注册自定义规则：

```toml
# pyproject.toml（未来规划）
[tool.ruff.lint]
select = ["R100", "R101", "R102"]  # Reuse rules

[tool.ruff.lint.per-file-ignores]
"scripts/debug/*" = ["R100", "R101", "R102"]  # debug 目录豁免
```

规则：
- **R100** — 直接数据源 import（akshare/tushare/baostock）
- **R101** — 手动 IC 计算（spearmanr/corr）
- **R102** — 手动分组收益（qcut/cut）

### 1c. CI 门禁

```yaml
# .github/workflows/script-reuse.yml
on: pull_request
jobs:
  check-reuse:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Check new/modified scripts for reuse
        run: |
          git diff --name-only HEAD~1 | grep '\.py$' | xargs python3 tools/audit/lint_script_reuse.py
```

策略：
- **新脚本**（在 `scripts/` 下新增）：必须通过 lint
- **调试脚本**（在 `scripts/debug/` 下）：豁免
- **已有脚本修改**：只检查新增的行，不回溯整文件

---

## 2. Agent 触发层

### 2a. AGENTS.md 路由器（强化版）

AGENTS.md 已有"任务模式"表和"反模式"章节。问题是 Agent 常不读后半部分。

**改进**：在最上方 200 行内放核心路由表，让 Agent 第一屏就看到：

```markdown
## ⚡ 写代码前，先问自己 3 个问题

1. `analysis-v2 --help` 有现成命令吗？
2. `analysis-v2 factor list --json` 有预计算因子吗？
3. `python3 -c "from analysis_v2.api import *"` 有 API 吗？

如果任一回答是 "有" → 用现成的，不要自己写。

## 🚫 绝对不要做的事
- import akshare/tushare/baostock
- pd.read_parquet 遍历分区
- scipy.stats.spearmanr 算 IC
- pd.qcut 分组收益
```

### 2b. 必查命令包装为脚本

创建 `tools/agent_prompt.sh`，Agent 启动时自动运行：

```bash
#!/bin/bash
# tools/agent_prompt.sh — Agent 工作前必读

echo "=== 设施检查 ==="
echo "CLI 命令域数: $(analysis-v2 --help 2>&1 | grep -cE '^\s{2}\w+')"
echo "预计算因子: $(analysis-v2 factor list --json 2>&1 | python3 -c 'import sys,json; print(len(json.load(sys.stdin)))' 2>/dev/null || echo 'N/A')"
echo "行情缓存: $(ls data_cache/market_data/daily/stock_daily/ 2>/dev/null | wc -l) 天"
echo "============="
```

Agent 初始化时调一次，强制其了解可用设施。

### 2c. 多平台规则文件同步

| 平台 | 规则文件 | 内容 |
|------|---------|------|
| Claude Code | `CLAUDE.md` | 项目级约束，引用 AGENTS.md |
| Cursor | `.cursorrules` | 同上 |
| Codex | `.codex/skills/` | 技能定义 |
| GitHub Copilot | `.github/copilot-instructions.md` | 同上 |

创建 `tools/sync_agent_rules.py`，统一管理规则内容，同步到各平台文件。

**核心规则（所有平台共享）**：

```
1. 优先使用 analysis-v2 CLI，不要从零写脚本
2. 数据下载用 analysis-v2 data sync，别 import akshare/tushare
3. 因子面板用 FactorCache.get()，别 pd.read_parquet()
4. IC 评估用 FactorEval.ic()，别 scipy.stats.spearmanr
5. 分组收益用 FactorEval.group_returns()，别 pd.qcut/pd.cut
6. 写脚本前先跑 tools/agent_prompt.sh 检查设施
```

---

## 3. 基础设施改进层

### 3a. API 入口简化

当前 `analysis_v2.api` 有 8 个函数。目标是让 Agent 不需要思考用哪个：

```python
# analysis_v2/api.py — 增加统一入口

def do(what: str, **kwargs) -> Any:
    """统一执行入口 — 一句话完成常见任务。

    Examples:
        do("factor_availability", start="2026-06-01")
        do("assess_market", preset="4d")
        do("eval_ic", factors=["pe_ratio"])
        do("list_factors")
        do("download_data", scope="daily")
    """
    dispatcher = {
        "factor_availability": lambda: factor_availability(**kwargs),
        "assess_market": lambda: run_assessment(**kwargs),
        "eval_ic": lambda: quick_eval(**kwargs),
        "list_factors": lambda: list_factors(),
        "download_data": lambda: sync_data(**kwargs),
    }
    fn = dispatcher.get(what)
    if fn is None:
        raise ValueError(f"Unknown task: {what}. Available: {list(dispatcher.keys())}")
    return fn()
```

这样 Agent 只需记住 `analysis_v2.api.do("task_name")` 一个入口。

### 3b. CLI 加速

**问题**：CLI 冷启动 5-15s，Agent 和用户不愿等。

**改进措施**：

| 措施 | 效果 | 难度 |
|------|------|------|
| `FactorCache` 独立 import（解耦 analysis_v2.core 导入链） | cold import 从 15s → 3s | 中 |
| CLI 子命令按需加载（当前已部分实现） | 独立子命令 ~2s | 已部分完成 |
| shell 补全脚本 `_ANALYSIS_V2_COMPLETE=zsh_source` | 减少输入成本 | 已完成 |

**快速启动 hack（当前可用）**：

```bash
analysis-v2 data meta         # ~2s（只加载 data 模块，很快）
analysis-v2 assess-run --avail # ~14s cold + 0.2s run
```

### 3c. FactorCache 模糊匹配

```python
# 当前：需要知道完整因子名
cache.get("qlib_alpha158_MA5", start, end)

# 增加（低优先级）：
cache.search("MA5")   # → ["qlib_alpha158_MA5", "alpha158_MA5", ...]
cache.auto("pe")      # → 找到最近的 pe_ratio 数据
```

### 3d. 数据源哨兵

在 `analysis_v2/data/__init__.py` 中添加 import 拦截器，在 import akshare/tushare/baostock 时发出警告：

```python
import sys
import warnings

_BLOCKED_MODULES = {"akshare", "tushare", "baostock"}

class _ImportGuard:
    def find_spec(self, name, path, target=None):
        if name in _BLOCKED_MODULES and os.environ.get("ANALYSIS_STRICT_MODE"):
            raise ImportError(
                f"禁止直接 import {name}！请使用 analysis_v2.data.AutoDataSource\n"
                f"设置 ANALYSIS_STRICT_MODE=0 可绕过此限制"
            )
        return None

sys.meta_path.insert(0, _ImportGuard())
```

- 默认：只发 `ImportWarning`，不阻断
- `ANALYSIS_STRICT_MODE=1`：抛出 `ImportError` 彻底阻断

---

## 4. 脚本迁移层

### 4a. 评估类脚本统一（P1，最高优先级）

当前 17 个重复评估脚本（comprehensive_factor_eval_v1~v7 + framework_evaluate_v2~v6，~12,000 行）。

**迁移方案**：

| 周 | 操作 | 验证 |
|----|------|------|
| W1 | 删除 `comprehensive_factor_eval_v1~v3` + `framework_evaluate_v2~v3`（6 个最旧版本） | CI 无回归 |
| W2 | 将 v4~v7 替换为 `FactorEval` API 调用（输出与原始版一致） | 输出 diff 验证 |
| W3 | 删除原版，更新引用 | `git grep` 无引用旧名 |

**替换模板**：

```python
# 旧：comprehensive_factor_eval_v4.py 的核心逻辑
factors = {"ma5": pd.read_parquet(...)}
ic_values = {}
for name, panel in factors.items():
    ic_values[name] = scipy.stats.spearmanr(panel, returns)[0]

# 新：
from analysis_v2.core import FactorCache
from analysis_v2.evaluation.unified import FactorEval

cache = FactorCache()
factors, returns = cache.with_returns(["pe_ratio", ...], start, end)

eval = FactorEval()
ic = eval.ic(factors, returns)
summary = eval.ic_summary(ic)
```

### 4b. 数据下载类脚本统一（P2）

82 个自己下载数据的脚本，49 个硬编码 tushare token。

**迁移策略**：

| 用途 | 方案 | 优先级 |
|------|------|--------|
| 批量下载（定时任务） | 用 `analysis-v2 data sync` + cron | P1 |
| 单次研究（探索性） | 用 `AutoDataSource.get_stock_daily()` | P2 |
| 专有数据源（不通用） | 保留，但注册到 `DataRouter` | P3 |

### 4c. 因子计算类脚本统一（P3）

188 个手写 MA/MACD/RSI 的脚本。

**策略**：

1. 研究性质 → 用 `analysis-v2 factor pool` 预计算因子，已有 1378 个
2. 自定义因子 → 注册到 `FactorRegistry`，然后用 `FactorBatchEngine`
3. 临时探索 → 先用 `FactorCache` 已有因子跑通流程，再做扩展决策

---

## 5. 长期治理

### 5a. API 调用计数仪表盘

```python
# tools/audit/count_api_usage.py — 扫描统计
# 每月扫描所有 .py 文件，统计各设施使用次数
```

**阶段目标**：

| 里程碑 | 非 debug 脚本复用率 | 时间 |
|--------|-------------------|------|
| M0（当前） | ~7%（~25/373 非 debug） | 基线 |
| M1 | 15% | 1 个月 |
| M2 | 30% | 3 个月 |
| M3 | 60% | 6 个月 |

### 5b. 废弃路径标记

在不推荐的旧路径上加 `DeprecationWarning`：

```python
import warnings
warnings.warn(
    "analysis_v2.evaluation.legacy 已废弃，请用 analysis_v2.evaluation.unified.FactorEval",
    DeprecationWarning,
    stacklevel=2,
)
```

### 5c. 定期 Review 节奏

| 频率 | 事件 | 执行人 |
|------|------|--------|
| 每月 | CI 门禁通过率检查 | CI Bot |
| 每季 | 脚本复用率扫描 + 报告 | AI Agent |
| 每半年 | 废弃模块清理 | 负责人 |

---

## 成本收益分析

| 措施 | 实施成本 | 预期收益 | ROI |
|------|---------|---------|-----|
| 1a. Pre-commit lint | 1 天 | 阻断 80% 新反模式 | 高 |
| 1c. CI 门禁 | 0.5 天 | 阻断 PR 级别引入 | 高 |
| 2a. AGENTS.md 路由器 | 0.5 天 | 提高 Agent 核心命中率 | 高 |
| 2b. Agent prompt 脚本 | 0.5 天 | 强制 Agent 检查设施 | 中 |
| 3a. API do() 入口 | 0.5 天 | 降低 API 使用门槛 | 中 |
| 3b. CLI 加速 | 2 天 | 减少等待，增加使用意愿 | 中 |
| 3d. 数据源哨兵 | 0.5 天 | 即时反馈，教育效果 | 中 |
| 4a. 评估脚本统一 | 3 天 | 消除最大冗余源 | 高 |
| 5a. 使用仪表盘 | 1 天 | 量化进展，激励改善 | 低 |

**总实施成本**：约 9.5 人天

**启动建议**：从 P1（1a+1c+4a）开始，2 周内见到明显改善。

---

## 附录：清理时间线

```
M0（当前）
├── 3 个 Bug 已修复（_scan_factor_columns, api params, flush）
├── Scripts 统计完成：520 个，348 不复用
├── AGENTS.md 已更新复用规范
└── 复用方案 v1 文档完成

M1（1 个月）
├── Pre-commit lint 上线（tools/audit/lint_script_reuse.py）
├── CI 门禁上线
├── comprehensive_factor_eval_v1~v3 + framework_evaluate_v2~v3 删除
├── API do() 统一入口上线
└── 复用率从 7% → 15%

M2（3 个月）
├── 30% 非 debug 脚本复用率
├── 全部评估类脚本迁移完毕
├── 数据源哨兵上线
├── 废弃路径标记完成
└── 月度复用率仪表盘自动生成

M3（6 个月）
├── 60% 复用率
├── 50% 数据下载脚本迁移
├── 50% 因子计算脚本迁移
└── 复用率趋势自动追踪
```

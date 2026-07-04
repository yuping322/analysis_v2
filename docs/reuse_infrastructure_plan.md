# 复用基础设施方案

> 目标：让 Agent 和脚本自然复用 FactorCache/FactorEval/API/CLI。
>
> 原则：不做强制阻断，不动历史代码。通过"容易找到正确的"替代"阻止错误的"。
>
> 聚焦两层：**Agent 引导层**（文档直觉） + **基础设施改进层**（降摩擦）。

---

## 现状

520 个脚本，93.3% 的 non-debug 脚本（348/373）不复用任何设施。

| 问题 | 数据 |
|------|------|
| 自己下载数据（akshare/tushare） | 82 个 |
| 自己算因子（手写 MA/MACD/RSI） | 188 个 |
| 自己算 IC（spearmanr/df.corr） | 169 个 |
| 直接遍历 Parquet（不用 FactorCache） | 282 个 |
| 自己算 returns | 216 个 |
| **复用设施** | **仅 25/373（~7%）** |

---

## 第 2 层：Agent 引导层（文档直觉）

让 Agent 在**写第一行代码前**就发现正确设施。

### 2a. AGENTS.md 路由表（写好就管用）

核心改动：路由表放在文档最前面 200 行内。内容：

```
## ⚡ 写代码前：先查 3 件事

1. analysis-v2 --help                    → 有现成 CLI 吗？
2. analysis-v2 factor list --json        → 有预计算因子吗？
3. from analysis_v2.api import do; ...   → API 能用吗？

如果任一答案是"有" → 用现成的，不要自己写。

## 🚫 别做的事（费时费力，已有设施）

别 import akshare/tushare/baostock            → analysis-v2 data sync
别 pd.read_parquet() 遍历分区                   → FactorCache.get()
别 scipy.stats.spearmanr / df.corr("spearman") → FactorEval.ic()
别 pd.qcut() 分组收益                          → FactorEval.group_returns()
别手写 MA/MACD/RSI                            → analysis-v2 factor pool 有 1392 个
```

### 2b. .claude.md / .cursorrules

三屏内说完，放在项目根目录：
- 第一屏：3 个 shell 命令（查 CLI / 查因子 / 查 API）
- 第二屏：`do()` 用法示例
- 第三屏：对照表（你想做 → 现成设施）

### 2c. tools/agent_prompt.sh

新 session 启动时自动跑一次。告诉 Agent：
- 有多少预计算因子（1392 个）
- 有多少 CLI 命令（13 个域）
- API 是否可用
- 三条铁律（别 akshare、别 spearmanr、别 read_parquet）

---

## 第 3 层：基础设施改进层（降摩擦）

让正确的方式比错误的方式更容易。

### 3a. api.do() 统一入口 ✅ 已实现

```python
from analysis_v2.api import do

# 只需记住这一个函数
avail = do("factor_availability", start="2026-06-01")
result = do("assess_market", preset="4d", start="2026-06-01")
ic = do("eval_ic", factors=["pe_ratio"], start="2026-06-01")
presets = do("list_presets")
```

好处：Agent 不需要记住 8 个函数名，只记一个 `do()`。

### 3b. 数据获取最短路径

```python
# 实验/脚本中使用，路径最短：
from analysis_v2.core import FactorCache
cache = FactorCache()
pb = cache.get("pb_ratio", start, end)           # 已有因子 → 秒级
ohlcv = cache.load_market_panel(start, end)       # 行情面板
factors, returns = cache.with_returns(["pb"], ...) # 因子+收益率已对齐
```

### 3c. CLI 快速启动

```bash
# 轻量命令（~2s，不触发全量 import）
analysis-v2 data meta
analysis-v2 cheatsheet all

# 重命令（~14s cold import + 执行）
analysis-v2 assess-run --avail
```

已知冷启动慢（~14s），但相比手写计算数十分钟微不足道。Agent 写代码应直接调 CLI，不自研。

### 3d. api.py 文档强化

`api.py` 的模块文档字符串和 `do()` 的 docstring 是 Agent 最容易读到的"文档"。必须包含：
- `do(task, **kwargs)` 用法示例
- 所有可用 task 名列表
- 失败时给反馈（Unknown task: X. Available: [...]）✅ 已实现

---

## 已产出的文件

```
文件	用途	状态
AGENTS.md §2 + §5	Agent 主文档（路由表 + API 对照表）	已更新
docs/reuse_infrastructure_plan.md	本文档（方案说明）	完成
.claude.md	Claude Code 项目规则（3 屏内）	已创建
analysis_v2/api.py → do()	统一执行入口	已添加
tools/agent_prompt.sh	Session 启动提示	已创建
```

## 不做的事（已确认）

| 层 | 内容 | 原因 |
|----|------|------|
| 第 1 层 | pre-commit lint / CI 门禁 / Ruff 插件 | 不做障碍 |
| 第 4 层 | 脚本迁移 | 历史代码不动 |
| 第 5 层 | 长期治理 / 仪表盘 | 暂不做 |

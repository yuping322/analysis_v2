# backtesting 包重构任务提示词

> 用途：交给一个全新会话执行。假设执行者**没有**任何前置对话上下文，
> 所有必要事实都写在这里，但仍要求执行者自己去代码里核实，不要只信这份文档。
> 生成于 2026-08-16，基于 commit `cf2d6f6` 的仓库状态。
> 前置分析：`docs/backtesting_audit_consolidated_20260807.md`（637 行完整审计）、
> `docs/refactor_backlog_review_20260816.md`（R1/R2）

---

## 0. 先做这件事：核实现状，不要信任这份文档的时效性

这份提示词里每个数字都是 2026-08-16 实测的。**开工前先重跑一遍**，
对不上以你测到的为准，并在文档里更正。这个项目已经出现过多次
"文档标 TODO、实际早就做完了"的情况。

```bash
# 1. stub 遮蔽是否仍在（核心证据：同一文件里 kelly_criterion 定义了两次）
grep -n "^def kelly_criterion" analysis_v2/backtesting/risk_position.py
grep -n "Stubs for" analysis_v2/backtesting/risk_position.py analysis_v2/backtesting/risk_volatility.py

# 2. 实证哪一个定义真正生效（Python last-definition-wins）
uv run python -c "
from analysis_v2.backtesting.risk_position import kelly_criterion
print('kelly_criterion 生效定义在第', kelly_criterion.__code__.co_firstlineno, '行')
import inspect; print(inspect.signature(kelly_criterion))"

# 3. 待删文件是否还在
ls -la analysis_v2/backtesting/{export.py,framework.py,walk_forward_v2.py}

# 4. 死名字复核（每个应该只有 1 次出现 = 它自己的定义）
for n in ST_PRICE_LIMIT_PCT PositionStopInfo StressTestEngine \
         volatility_target_position atr_position_size; do
  echo "$(grep -rn "\b$n\b" --include='*.py' analysis_v2/ tests/ scripts/ | wc -l)  $n"
done

# 5. 测试基线（先记下来，改完要逐条对比）
uv run pytest tests/backtesting/ tests/risk/ -q --no-cov -p no:randomly
uv run pytest tests/test_architecture.py -q --no-cov
```

**已知测试基线（2026-08-16 实测）**：

| 范围 | 结果 |
|---|---|
| `tests/backtesting/` + `tests/risk/` | **25 failed / 149 passed / 2 skipped** |
| `tests/test_architecture.py` | **27 passed / 0 failed** |

那 25 个失败的成分**必须先搞清楚，不要以为是自己弄坏的**：

- **24 个**是 `ImportError: vectorbt not installed`（缺可选依赖，非代码缺陷）。
  可以先试 `uv sync --all-extras` 把 vectorbt 装上让它们真正跑起来；
  装不上（沙箱网络受限）就如实按 25 failed 作为基线对拍。
- **1 个**是真实断言失败：
  `tests/backtesting/test_risk_benchmark.py::test_capture_ratios_negative_correlation`
  （`assert down > 0` 实际拿到 `-0.7999...`）。**跟本任务无关，不要顺手修**，
  但也不要让它消失得不明不白。

---

## 1. 当前状态

`analysis_v2/backtesting/` — 48 个 `.py` 文件，约 14,827 行。

ADR-0004/0005 规定这个包**只有一个执行核心**：
`strategy_runner.py::execute_weights(weights, returns, costs)`。
`run_strategy_backtest` 是它的薄壳，`factor_strategy.py::run_factor_strategy_backtest`
是单因子建仓层（委托给前者，不是第二条执行路径）。这条约定本身是对的，
问题出在它周围堆积的死代码和 stub。

---

## 2. 要做什么（5 个独立 PR，按顺序）

### PR #1 — 删 18 个死名字 + `export.py`（-720 行，风险 0，约 1 小时）

已核实每个名字在全仓库只出现 1 次（就是它自己的定义处）：

| 文件 | 要删的名字 |
|---|---|
| `export.py` | 整个文件（`_markdown_report:18` / `export_to_parquet:27` / `export_to_json:36` / `export_to_markdown:44` / `export_comparison_to_markdown:74`） |
| `attribution.py` | 9 个死名字（行 271 / 283 / 349 / 361 / 374 / 457 / 464 / 475 / 541） |
| `execution.py` | `ST_PRICE_LIMIT_PCT`（:14） |
| `risk_position.py` | `volatility_target_position`（:54）、`atr_position_size`（:70） |
| `risk_stop_loss.py` | `PositionStopInfo`（:18） |
| `risk_stress_test.py` | `StressTestEngine`（:61） |

**必须保留**（被 `__init__.py` 公开）：`BrinsonAttribution` / `FactorAttribution` /
`brinson_attribution` / `factor_attribution` / `compute_sector_weights_from_holdings`。

⚠️ **容易漏的一步**：`export.py` 唯一的引用点在
`tests/test_architecture.py:1225`，它在 `ALLOWED_WRITE_PARQUET_FILES` 这个
frozenset 白名单里。删文件时必须同步删掉那一行，否则
`test_no_new_write_parquet_bypass` 会红。那份白名单的注释写着
"This baseline should only shrink, never grow" —— 你这次是让它缩小，符合预期。

### PR #2 — 删 `walk_forward_v2.py` + `framework.py`（-600 行，风险低，约 2 小时）

- `walk_forward_v2.py`（156 行）：活跃版本是 `walk_forward.py`。
  唯一引用点同样是 `tests/test_architecture.py:1226` 的白名单，同步删。
- `framework.py`（461 行，自标 deprecated）：**有 3 个改动点，漏一个就炸**
  1. 删 `analysis_v2/backtesting/framework.py`
  2. 删 `analysis_v2/backtesting/__init__.py:81` 的 import 和 `:268` 的 `__all__` 条目
  3. 删 `analysis_v2/__init__.py:138` 的字符串懒导入表条目
     `"BacktestFramework": (".backtesting", True)` ←
     **这一条 AST 静态扫描看不到**，只能靠全名 grep 找到
- 验证：`grep -rn "\bBacktestFramework\b" --include="*.py" analysis_v2/ tests/ scripts/` 应为 0 行

### PR #3 — 给 9 个被遮蔽的函数补契约测试（+200 行，风险 0，约 0.5 天）

**这一步必须在 PR #4 之前做完，不能跳。** 目的是先用测试固定住"真实现"的
语义，再删 stub，否则删错了没人发现。

按**真实现**（不是 stub）的签名写测试：

| 文件 | 真实现（保留） | stub（要删的） |
|---|---|---|
| `risk_volatility.py` | `calculate_downside_deviation(returns, threshold=0.0, annual_trading_days=252)` | `(returns, target=0.0)` — 丢 annual_trading_days |
| | `calculate_tail_ratio(returns, lower_percentile=5.0, upper_percentile=95.0)` | `(returns, percentile=5)` — **完全不同算法** |
| | `compute_volatility_adjusted_position(symbol, target_volatility=0.15, end_date)` | `(weights, vol, target_vol=0.15)` — **不同函数**（单股 → 权重矩阵） |
| | `compute_volatility_from_prices(prices, high, low, window=20, annualize=True)` | `(prices, window=20)` — 丢 high/low/annualize |
| | `compute_volatility_summary(symbol, window=20, end_date)` | `(returns, window=60)` — **不同函数** |
| `risk_position.py` | `kelly_criterion(win_rate, win_loss_ratio, fraction=1.0)` | `(win_prob, win_loss_ratio)` — 丢 fraction |
| | `risk_parity_position(volatilities, target_volatility)` | `(vol_matrix, budget=None)` — **不同算法**（恒等权 fallback） |
| | `inverse_vol_weights(panels, returns, lookback, rebalance)` | `(vol_series)` — **不同函数** |
| | `rolling_risk_parity_weights(panels, returns, lookback, rebalance)` | `(returns, window=60)` — **返回 None** |

### PR #4 — 删 stub 段，恢复真实现（风险**高**，约 1 天）

- 删 `risk_position.py` 的 L274-295 段、`risk_volatility.py` 的 L222-258 段。
- 删完后 `kelly_criterion` 自动回到 3 参版本（`:13` 那个）。
- **连带修复**（stub 删掉后这些自然就好了，但要写测试确认）：
  - `risk_volatility.compute_volatility:52` 内部调 `compute_volatility_from_prices`
    原本解析到 stub（没有 high/low 关键字）→ `compute_volatility` 自身 TypeError
  - `risk_position.volatility_target_position:54` 同理（注意这个名字在 PR #1
    已被判定为死代码删除，若已删则此条自动消失 —— **两个 PR 有交集，
    PR #4 开工前先确认 PR #1 删了什么**）
  - `cli_commands/backtest.py:348` 和 `:1826` 调
    `kelly_criterion(win_rate=..., fraction=...)` → 原本运行时
    `TypeError: unexpected keyword 'win_rate'`，`_cmd_risk_size` 直接崩。
    修完要**实际跑一次这条 CLI** 确认不再崩，不要只看测试绿。

### PR #5 — `runner.py` 两个吞异常的 stub 分支（可选，风险中）

`backtesting/runner.py:226` 和 `:254` 各有一个
`except (ImportError, TypeError):` 把失败吞成**空 `UnifiedBacktestResult`**。
后果是引擎签名坏掉时表现为"跑完了，但没有信号"，不抛错，CI 只断言 config
不断言 equity，所以逃过了测试。

两个选择：修好参数让分支真正工作，或者让它抛出来。**不要保留"静默返回空"**。

---

## 3. 这个项目踩过的坑

**① 静默返回空是这个代码库最常见的失败模式，比抛异常危险得多。**
本任务处理的 stub 遮蔽、`runner.py` 吞异常，都是这个模式的实例。
改完之后自检：你有没有新引入任何一处"出错时返回空 DataFrame / None / 空结果"。

**② 同名函数覆盖靠 grep 看不出来，要靠运行时实证。**
判断哪个定义生效的唯一可靠方法是
`func.__code__.co_firstlineno` + `inspect.signature`，不要靠读代码顺序猜。

**③ 字符串懒导入表 AST 扫不到。** `analysis_v2/__init__.py:106-175` 是一张
字符串到模块的懒导入映射，静态分析工具完全看不见。删任何公开类之前
必须用全名 grep 兜一遍这个文件。

**④ 不要跑全量 `pytest`。** 这个沙箱环境里全量跑会稳定撞到
`py_mini_racer` + akshare `demjson` 的线程竞争崩溃（SIGILL/SIGSEGV），跑不完。
用覆盖改动面的子集 + 跟基线对拍。

**⑤ 仓库既有 lint convention 不要顺手"修"。** `TID252`（相对导入）在仓库里
有 900+ 处既存实例，`PLC0415`（函数内 import）也大量存在。判断标准是
**跟改动前基线逐文件对比不新增**，不是看绝对数量。

---

## 4. 验收要求

1. **测试数量不倒退**：`tests/backtesting/ tests/risk/` 的失败数不得超过基线
   （25，或装上 vectorbt 后的新基线）。新增测试可以，失败数增加不行。
2. `tests/test_architecture.py` **必须保持 27 passed / 0 failed**。
   删文件时特别注意 `ALLOWED_WRITE_PARQUET_FILES` 白名单要同步缩小。
3. `tests/strategies/` `tests/evaluation/` 也要跟基线对拍
   （`framework.py` / `attribution` 的潜在消费者在那边）。
4. `ruff check .` + `mypy analysis_v2/` 跟改动前基线逐文件对比，不新增错误。
5. **每个 PR 单独提交**，可独立 squash + revert。不要把 5 个 PR 混成一个 commit。
6. **如实记录**：把每个 PR 的实际删除行数、遇到的偏差，写回
   `docs/backtesting_audit_consolidated_20260807.md` 的对应小节。
   审计里估的行数（-720 / -600）是 2026-08-07 的数，实测对不上就更正它。

---

## 5. 明确不要做的事

1. **不要动 `execute_weights`**。它是 ADR-0005 规定的唯一执行原语，
   `tests/test_architecture.py::test_ml_backtest_components_delegate_execution_core`
   在强制这条。本任务是清理它周围的垃圾，不是改它。
2. **不要在 PR #3 之前删任何 stub。** 没有契约测试就删，等于用生产代码赌
   "我读对了语义"。
3. **不要顺手修 `test_capture_ratios_negative_correlation`**。它是基线里
   既有的真实失败，跟本任务无关，单独排期。
4. **不要做审计 §8.5（PR #5 P2 公开 API 收敛）**。把 `__init__.py` 从
   87~138 个符号收敛到 ~20 个是**另一个任务**，牵连面远大于本次清理，
   混进来会让前 4 个 PR 也没法独立 revert。
5. **不要为了让 24 个 vectorbt 测试变绿而去改代码。** 那是缺依赖，
   要么装依赖，要么保持基线。改代码绕过 ImportError 是错的方向。

---

## 6. 建议执行顺序

```
1. 核实现状（第 0 节的 5 组命令）→ 数字对不上先更正文档     [30 分钟]
2. 尝试 uv sync --all-extras 装 vectorbt，确定最终基线        [15 分钟]
3. PR #1：删 18 死名字 + export.py（含白名单同步）            [1 小时]
4. PR #2：删 walk_forward_v2.py + framework.py（3 个改动点）  [2 小时]
5. PR #3：9 个 stub 的契约测试 ← 关键前置，不可跳             [0.5 天]
6. PR #4：删 stub 段 + 实跑 CLI 确认 _cmd_risk_size 不再崩    [1 天]
7. PR #5：runner.py 吞异常分支（可选）                         [0.5 天]
```

第 5 步是唯一有技术判断成分的部分（要读懂 9 个函数各自该是什么语义），
第 6 步是唯一有真实风险的部分。第 5 步之前不要开始删任何 stub。

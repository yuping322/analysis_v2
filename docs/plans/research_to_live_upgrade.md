# Research → Live 升级方案

> **状态**：待执行 | **优先级**：P0（回测信噪比修复）
> **生成**：2026-07-07 | **来源**：AGENTS.md 总结 + 全量代码审查

---

## 核心理念

当前回测数字存在系统性高估——微盘股效应 + 无成本假设 + 全A全选。**不修复约束条件就讨论实盘是无意义的。**

---

## Phase 1：说实话的回测管道

**目标**：让每次回测在真实约束下跑，堵住微盘幻觉和零成本幻觉。

**改动清单：**

### 1a. CLI 新增 `--pool` / `--top-k` / `--cost-bp` 参数

文件：`analysis_v2/cli_commands/backtest.py`

```
--pool ZZ800         默认中证800（可选 ZZ1000/HS300/ZZ500）
--top-k 20           默认 20 只持仓
--cost-bp 3.0        默认 3bp 单边成本
--tax                开启印花税 0.05%（仅卖出）
--turnover-limit 0.4 换手率红线，超 40% 自动报警
--min-history 252    因子至少覆盖 1 年才可回测
```

### 1b. 回测前过滤股票池

文件：`analysis_v2/backtesting/unified_bt.py` 或上游调用处

```python
from analysis_v2.core.symbols import get_stock_pool

def filter_universe(close, factor, pool_name="ZZ800"):
    symbols = set()
    for d in close.index:
        pool = get_stock_pool(pool_name, str(d.date()))
        symbols.update(pool)
    common = list(symbols & set(close.columns) & set(factor.columns))
    return close[common], factor[common]
```

### 1c. 换手率红线检测

文件：`analysis_v2/backtesting/unified_bt.py`，`backtestRunResult`

回测结果自动附加字段：
- `turnover_too_high: bool` — `avg_turnover > 0.40`
- `turnover_warning: str` — 超过红线时的警告文案

### 1d. WalkForward 参数对齐

文件：`analysis_v2/backtesting/walk_forward.py`

使用与 Phase 1a 相同的约束参数，确保 WalkForward 验证的也是"说实话"版本。

---

## Phase 2：WalkForward 验证 P6 + P11

**目标**：确认 P6（第二工资V1）和 P11（分红低波）在时间序列上不是过拟合。

**不需要开发，只需要编排脚本（~100 行）：**

### 2a. WalkForward 配置

`scripts/walkforward_p6_p11.py`

```python
config = WalkForwardConfig(
    n_windows=6,          # 2018-2025 每~1.3 年一个窗口
    train_ratio=0.7,      # 每个窗口 70% IS / 30% OOS
    min_train_days=252,   # 最少 1 年训练
    expanding=True,       # 扩展窗口（非滑动）
)
```

### 2b. 稳定性门槛

- 通过条件：`OOS Sharpe > IS Sharpe × 0.7`
- 额外记录：Sharpe Drop、stability_score

### 2c. 输出

`data_cache/temp/research/p6_p11_walkforward_<timestamp>/report.md`

---

## Phase 3：补算因子缓存

**目标**：让全部 P1-P11 策略可回测，消除"因子缺失"的评估盲区。

### 3a. prod_* 因子

```bash
# scripts/compute_prod_factors.py 已存在，直接跑
uv run python3 scripts/compute_prod_factors.py
```

### 3b. 基本面因子（P11 需要）

P11 的 `f_score`、`cfp`、`beta_raw`、`gs_ret_std_20` 等季频因子需要回溯覆盖到 2018 年。

```python
# 在 data_download 中补充财务数据的 2018-2022 区间下载
# FactorCache forward-fill limit=90 天是足够的
# 但原始数据必须存在
```

---

## Phase 4：融合策略验证

**目标**：P6 + P11 的互补性在约束条件下是否仍然成立。

### 4a. 要验证的组合

| 方案 | 权重 | 假设 |
|---|---|---|
| P6 单独 | 100% | Baseline |
| P11 单独 | 100% | Baseline |
| P6 + P11 等权 | 50/50 | 低相关互补 |
| P6 + P11 + S1_YoyOnly | 各 1/3 | 三风格分散 |
| P6 + P11 + C7_Adaptive | 各 1/3 | 加入择时 |

### 4b. ML Stacking（可选）

用 LightGBM 学习 P6+P11 各因子权重的动态分配（vs 静态等权）。

```python
# 注意：scripts/strategy_fusion_backtest_v2.py 已实现此逻辑
# 只需要注入 Phase 1 的约束参数。
```

---

## Phase 5：实盘交易接口

**目标**：新增 `analysis_v2/trading/` 模块，对接 QMT/迅投。

### 5a. 目录结构

```
analysis_v2/trading/
├── __init__.py
├── interface.py           # TradingInterface 抽象基类
├── brokers/
│   ├── __init__.py
│   └── xtquant.py         # QMT 实盘对接
├── execution.py           # 权重 → 篮子单
├── accounting.py           # 持仓/资金/PnL
└── risk.py                # 实盘风控（盘中）
```

### 5b. `TradingInterface` 定义

```python
class TradingInterface(ABC):
    @abstractmethod
    def connect(self) -> bool
    @abstractmethod
    def disconnect(self)
    @abstractmethod
    def place_order(self, symbol, direction, quantity, order_type="limit", price=None) -> str
    @abstractmethod
    def cancel_order(self, order_id) -> bool
    @abstractmethod
    def get_positions(self) -> list[Position]
    @abstractmethod
    def get_balance(self) -> float
    @abstractmethod
    def query_history(self, symbol, days=30) -> list[Trade]
```

### 5c. xtquant 实现（优先）

xtquant 是 QMT 的 Python API，A 股个人量化最成熟的实盘入口。

```python
from xtquant import xtdata, xttrader

class XtQuantBroker(TradingInterface):
    def __init__(self, account_id, session_id):
        self.session = xttrader.XtQuantTrader(session_id)
        self.acc = account_id
```

### 5d. 最小可用（MVP）

- 只做 QMT 渠道
- 手动模式：回测出权重 -> 终端显示买入/卖出建议 -> 人工确认 -> API 下单
- 不做盘中监控、不做自动化止损

---

## Phase 6：全自动管道

**目标**：`analysis-v2 live run --strategy P6 --pool ZZ800 --capital 100000`

### 6a. CLI 新增 `live` 域

文件：`analysis_v2/cli_commands/`

```
analysis-v2 live run [--strategy] [--pool] [--capital] [--dry-run]
analysis-v2 live status     # 查看当前持仓/盈亏
analysis-v2 live cancel     # 撤销全部未成交
```

### 6b. 执行流程

```
1. analysis-v2 data sync daily        # 更新数据
2. analysis-v2 factor factor-batch    # 计算因子（或增量更新）
3. run_backtest(pool=ZZ800, top_k=20, cost_bp=3.0, ...)  # 出权重
4. 风控检查（换手率 < 40%, 单票 < 10%, 回撤 < 20%）
5. 与当前持仓对比，生成调仓单
6. 人工确认或自动提交到 QMT
7. 写审计日志 data_cache/temp/audit/live_<date>.json
```

### 6c. 风控分层

| 层 | 检查项 | 触发动作 |
|---|---|---|
| L1 | 换手率 > 40% | 报警，不自动执行 |
| L2 | 单票权重 > 10% | 自动截断到 10% |
| L3 | 组合回撤 > 15% | 减仓到 60% |
| L4 | 组合回撤 > 25% | 清仓，进入熔断 |
| L5 | 日内亏损 > 3% | 盘中暂停交易 |

---

## 人力资源估算

| Phase | 工作量 | 关键交付 |
|---|---|---|
| P1 说实话回测 | 2-3 天 | `analysis-v2 bt run --pool ZZ800` |
| P2 WalkForward | 2 天 | P6/P11 WF 报告 |
| P3 补因子缓存 | 1 天 | 全因子覆盖 |
| P4 融合验证 | 2-3 天 | P6+P11 组合确认 |
| P5 实盘接口 | 2-3 周 | `trading/xtquant.py` MVP |
| P6 全自动管道 | 1 周 | `analysis-v2 live run` |

**最快 5-6 周：约束回测 + P6/P11 验证 + 手动实盘**
**全自动管道再加 2-3 周。**

---

## 建议路线图

| 周次 | 工作 | 里程碑 |
|---|---|---|
| Week 1 | P1 + P3 | 回测数字可信，全策略可回测 |
| Week 2 | P2 + P4 | P6/P11 通过 WF，融合方案确认 |
| Week 3-5 | P5 | QMT 可手动下单 |
| Week 6-7 | P6 | `live run` 全自动到"人工确认" |

---

## 附录：现有设施复用表

| 你要做的事 | 现有设施 | 文件位置 |
|---|---|---|
| 股票池过滤 | `get_stock_pool()` | `core/symbols.py` |
| 约束回测 | `run_backtest(..., top_k, cost_bp, stamp_tax)` | `backtesting/unified_bt.py` |
| WalkForward | `walk_forward_backtest()` | `backtesting/walk_forward.py` |
| 交易成本明细 | `commission/slippage/stamp_tax/market_impact` | `backtesting/types.py`, `execution.py` |
| 止盈止损 | `StopLossConfig` / `take_profit_pct` | `backtesting/risk_stop_loss.py`, `unified_bt.py` |
| 组合回撤监控 | `portfolio_stop_loss_overlay()` | `backtesting/risk_drawdown.py` |
| jk2bt 因子桥接 | `plugin_factor()` | `integrations/jk2bt_bridge.py` |
| P6/P11 策略定义 | `PRODUCTION_STRATEGIES` | `strategies/production/__init__.py` |
| `prod_*` 因子计算 | `compute_prod_factors.py` | `scripts/compute_prod_factors.py` |
| ML Stacking 融合 | `strategy_fusion_backtest_v2.py` | `scripts/strategy_fusion_backtest_v2.py` |

# live_trading — 实时交易模块设计
> **状态**: 活跃 | **类别**: 架构 | **更新**: 2026-07-02

> 目标：将 analysis_v2 已有的因子计算、ML 选股、择时信号接入真实交易通道，实现从信号到下单的闭环。

---

## 1. 动机与现状

### 1.1 已有能力

| 层 | 模块 | 现状 |
|---|------|------|
| 因子计算 | `factors/` + `factor_batch/` | 300+ 因子，FactorAPI 统一查询，向量化批量计算 |
| ML 选股 | `ml/v2/` + `ml/v3/` + `ml/v4/` | V2 周频 family blend → V3 日频 Ridge/LightGBM → V4 双阈值组合 |
| 信号检测 | `signals/` | 26+ 信号类型，SignalRegistry 自动注册 |
| 择时引擎 | `timing_engine/` | 预扫描 + 日内扫描 + 分钟扫描，投票聚合，实盘 TDX 数据源 |
| 回测 | `backtesting/` | vectorbt 引擎，walk-forward，风险归因，交易分析 |
| 旧 live_trading | `stock-backtesting-system/` | PortfolioBuilder/RiskManager/DriftDetector/KillSwitch 完整但 broker 空壳 |

### 1.2 缺失能力

| 缺失 | 说明 |
|------|------|
| **Broker 通道** | 旧代码 `XueqiuAdapter` 是空壳，无真实下单能力 |
| **模拟撮合** | 无收盘价/TWAP 撮合、涨跌停无法成交、T+1 限制 |
| **持仓状态持久化** | 旧 `StateStore` 用 JSON+内存，生产需要 DB |
| **调度框架** | 无日频/周频定时触发器 |
| **信号→组合→风控→下单闭环** | 各组件独立，缺少编排 |
| **监控告警** | 无 SLA/漂移/风控触发的通知机制 |
| **实盘数据回填** | 因子管线的实时数据源 vs 离线 Parquet 的桥接 |

---

## 2. 架构总览

```
┌──────────────────────────── analysis_v2 已有能力 ─────────────────────────────┐
│                                                                                │
│  FactorAPI.get_factors()  ──→  ml/v4 CombinedStrategy  ──→  选股 + 权重        │
│                                                                                │
│  TimingEngine.scan()  ──→  ScanResult(direction, confidence)  ──→  择时信号    │
│                                                                                │
└───────────────────────────────┬────────────────────────────────────────────────┘
                                │
                    ┌───────────▼───────────┐
                    │    SignalAdapter        │  ← 新增：统一信号格式
                    └───────────┬───────────┘
                                │
          ┌─────────────────────▼──────────────────────┐
          │            live_trading (新增模块)            │
          │                                                │
          │  ┌──────────┐  ┌──────────┐  ┌───────────┐  │
          │  │Scheduler │  │Portfolio  │  │RiskEngine  │  │
          │  │ 调度器    │  │Builder    │  │ 风控规则链 │  │
          │  └─────┬────┘  └────┬─────┘  └─────┬─────┘  │
          │        │            │               │         │
          │  ┌─────▼────┐  ┌───▼──────┐  ┌────▼──────┐  │
          │  │StateStore│  │Execution │  │DriftDetect │  │
          │  │ 持仓/订单 │  │Engine    │  │ 模型监控   │  │
          │  └─────┬────┘  └───┬──────┘  └────┬─────┘  │
          │        │           │              │          │
          │        │    ┌──────▼──────┐       │          │
          │        │    │BrokerAdapter│       │          │
          │        │    │  交易通道   │       │          │
          │        │    └──┬───┬───┬──┘       │          │
          │        │       │   │   │          │          │
          │    ┌───▼───┐   │   │   │   ┌─────▼────┐    │
          │    │ SQLite│   │   │   │   │  Monitor   │   │
          │    │  DB   │   │   │   │   │  告警通知   │   │
          │    └───────┘   │   │   │   └───────────┘    │
          └────────────────┼───┼───┼────────────────────┘
                          │   │   │
              ┌───────────▼───▼───▼───────────┐
              │         Broker 实现           │
              │                               │
              │  ┌──────────┐ ┌──────────────┐ │
              │  │  QMT     │ │  PaperExchange│ │
              │  │  xtquant │ │  模拟撮合     │ │
              │  └──────────┘ └──────────────┘ │
              └───────────────────────────────┘
```

---

## 3. 模块设计

### 3.0 目录结构

```
analysis_v2/live_trading/
├── __init__.py              # 公开: LiveTradingEngine, run
├── types.py                 # 核心类型: Order, Position, Fill, TradeLog, ...
├── config.py                # LiveTradingConfig 全局配置
├── signal_adapter.py        # 信号适配: ML + Timing → TargetPortfolio
├── scheduler.py             # 调度器: APScheduler / cron
├── portfolio_builder.py     # 目标组合构建 + 约束优化 (复用旧代码)
├── risk_manager.py          # 风控规则链 (复用旧代码)
├── execution_engine.py      # 订单管理: 差分→拆单→提交→跟踪
├── paper_exchange.py        # 模拟交易所: 撮合/T+1/涨跌停
├── broker_adapter.py        # Broker 抽象接口 + QMT 实现
├── state_store.py           # 持仓/订单/净值持久化 (SQLite)
├── drift_detector.py        # 模型漂移检测 (复用旧代码)
├── monitor.py               # 健康检查 + 告警 (钉钉/飞书/邮件)
├── engine.py                 # LiveTradingEngine 主编排器
└── cli.py                    # CLI 命令: analysis-v2 live start/stop/status
```

### 3.1 核心类型 `types.py`

```python
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, date
from enum import Enum
from typing import Optional
import pandas as pd


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"


class OrderStatus(str, Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class TradingMode(str, Enum):
    PAPER = "paper"           # 模拟盘: PaperExchange 撮合
    SIMULATED = "simulated"   # 券商模拟盘 (QMT 模拟盘)
    LIVE = "live"             # 实盘


class SignalSource(str, Enum):
    ML_V4 = "ml_v4"           # CombinedStrategy 日频选股
    ML_V3 = "ml_v3"           # V3 日频选股
    ML_V2 = "ml_v2"           # V2 周频选股
    TIMING = "timing"          # TimingEngine 择时
    MANUAL = "manual"          # 手动干预


@dataclass
class Position:
    symbol: str                # "000001.sz"
    shares: int
    avg_price: float
    current_price: float = 0.0
    weight: float = 0.0
    pnl: float = 0.0
    pnl_pct: float = 0.0
    first_buy_date: str = ""   # YYYYMMDD


@dataclass
class Order:
    order_id: str
    symbol: str
    side: OrderSide
    quantity: int
    price: float               # 下单价格 (限价单为委托价, 市价单为期望价)
    order_type: OrderType = OrderType.MARKET
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: int = 0
    filled_price: float = 0.0
    slippage: float = 0.0
    commission: float = 0.0
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    tags: dict = field(default_factory=dict)


@dataclass
class Fill:
    fill_id: str
    order_id: str
    symbol: str
    side: OrderSide
    quantity: int
    price: float
    commission: float
    slippage: float
    timestamp: datetime


@dataclass
class TargetPortfolio:
    """SignalAdapter 输出, 传递给 PortfolioBuilder 的目标组合"""
    date: str                             # YYYYMMDD
    source: SignalSource
    holdings: pd.DataFrame                # columns: [symbol, score, weight]
    confidence: float = 0.0               # 信号置信度 (0-1)
    metadata: dict = field(default_factory=dict)


@dataclass
class PortfolioDiff:
    """目标组合 vs 当前持仓的差分"""
    buys: list[dict]                      # [{symbol, target_weight, current_weight, delta_weight, score}]
    sells: list[dict]                      # [{symbol, target_weight, current_weight, delta_weight}]
    holds: list[dict]                      # [{symbol, weight}]
    turnover: float                         # 换手率


@dataclass
class TradingSession:
    """一个完整交易日的状态快照"""
    date: str                              # YYYYMMDD
    mode: TradingMode
    pre_market_target: Optional[TargetPortfolio] = None
    intraday_adjustments: list[dict] = field(default_factory=list)
    orders: list[Order] = field(default_factory=list)
    fills: list[Fill] = field(default_factory=list)
    positions_before: list[Position] = field(default_factory=list)
    positions_after: list[Position] = field(default_factory=list)
    nav_before: float = 0.0
    nav_after: float = 0.0
    risk_checks_passed: bool = True
    kill_switch_triggered: bool = False


@dataclass
class HealthAlert:
    level: str            # "info" | "warning" | "critical"
    source: str           # "drift_detector" | "risk_manager" | "kill_switch" | "execution"
    message: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)
```

### 3.2 全局配置 `config.py`

```python
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from analysis_v2.core.config import CACHE_DIR, PROJECT_ROOT


@dataclass
class LiveTradingConfig:
    mode: str = "paper"                            # paper | simulated | live

    # 调度
    schedule_time: str = "15:05"                    # 日频调仓时间 (收盘后)
    weekly_rebalance_day: int = 5                   # 周频调仓日 (1=周一, 5=周五)
    pre_market_time: str = "09:00"                 # 盘前扫描
    intraday_check_interval_minutes: int = 30       # 盘中检查间隔

    # 信号源
    signal_source: str = "ml_v4"                   # ml_v4 | ml_v3 | ml_v2 | timing
    v4_config_path: str = ""                       # CombinedStrategy 配置路径

    # 组合
    max_positions: int = 30
    max_single_weight: float = 0.08
    min_single_weight: float = 0.01
    cash_buffer: float = 0.05                      # 现金缓冲
    turnover_limit: float = 0.50                   # 单次换手上限

    # 风控
    max_drawdown: float = 0.15                     # 最大回撤 → 暂停交易
    max_volatility: float = 0.25                   # 组合波动率上限
    max_var_95: float = 0.05                       # 95% VaR 上限
    max_beta: float = 1.3                           # Beta 上限
    market_crash_threshold: float = -0.05          # 单日市场跌幅 → 触发 kill switch

    # 执行
    max_order_size: int = 100000                    # 单笔最大股数
    slippage_bps: float = 10                        # 滑点 (basis points)
    commission_bps: float = 5                        # 佣金 (basis points)
    min_commission: float = 5.0                      # 最低佣金
    stamp_tax_rate: float = 0.001                     # 印花税 (卖出)
    execution_delay_seconds: int = 1                 # 开盘后延迟下单 (秒)
    t_plus_1: bool = True                             # T+1 限制

    # QMT 配置
    qmt_path: str = ""                               # xtquant 路径
    qmt_account: str = ""                            # 账号
    qmt_password: str = ""                            # 密码

    # 持久化
    db_path: str = str(CACHE_DIR / "live_trading" / "state.db")
    backup_dir: str = str(CACHE_DIR / "live_trading" / "backups")

    # 模型监控
    drift_ic_floor: float = 0.03
    drift_psi_threshold: float = 0.15
    drift_check_window: int = 20

    # 告警
    alert_channels: list[str] = field(default_factory=lambda: ["log"])
    dingtalk_webhook: str = ""
    feishu_webhook: str = ""
    email_recipients: list[str] = field(default_factory=list)

    # 择时引擎 (可选)
    timing_config_path: str = ""                     # GoldenConfig JSON 路径
    timing_watchlist: list[str] = field(default_factory=list)
```

### 3.3 信号适配器 `signal_adapter.py`

**核心职责**：将 analysis_v2 已有的 ML 选股和择时信号统一为 `TargetPortfolio`。

```python
class SignalAdapter:
    """统一信号源 → TargetPortfolio

    支持三种模式:
    1. ML 纯选股: V2/V3/V4 → 目标组合
    2. ML 选股 + Timing 过滤: V4 选股 → TimingEngine.scan() 过滤/调仓
    3. Timing 纯择时: 对 watchlist 内标的逐个扫描
    """

    def __init__(self, config: LiveTradingConfig):
        self.config = config
        self._v4_strategy: CombinedStrategy | None = None
        self._timing_engine: TimingEngine | None = None

    def generate_target(self, date: str) -> TargetPortfolio:
        """主入口: 根据配置选择信号源, 生成目标组合"""

    def _ml_v4_target(self, date: str) -> TargetPortfolio:
        """V4 CombinedStrategy → TargetPortfolio
        - 调用 CombinedStrategy.run(weekly_date=..., daily_date=date)
        - 输出 df[instrument, combined_score, weight] → TargetPortfolio
        """

    def _ml_v3_target(self, date: str) -> TargetPortfolio:
        """V3 日频选股 → TargetPortfolio"""

    def _ml_v2_target(self, date: str) -> TargetPortfolio:
        """V2 周频选股 → TargetPortfolio (只在调仓日更新)"""

    def _timing_filtered_target(self, target: TargetPortfolio, date: str) -> TargetPortfolio:
        """ML 选股 + TimingEngine 择时过滤
        - 对 target 中的每个 symbol 做 TimingEngine.scan()
        - bearish → 减仓或剔除
        - bullish → 保留或加仓 (如果候选池中有)
        """

    def _timing_only_target(self, date: str) -> TargetPortfolio:
        """纯择时: 仅用 TimingEngine 对 watchlist 扫描"""
```

**关键设计点**:

1. **ML 输出格式适配**: `CombinedStrategy.run()` 返回 `(df[instrument, combined_score, weight], date_str)`, `SignalAdapter` 直接包装为 `TargetPortfolio`
2. **Timing 与 ML 的交互**: 不是替换 ML 选股, 而是**过滤** — ML 选出 50 只, timing 看空 10 只则剔除, 置信度高的可加权重
3. **周频 vs 日频**: V2 是周频, 非调仓日沿用上周目标; V3/V4 是日频, 每日生成新目标; `SignalAdapter` 内部缓存周频结果

### 3.4 调度器 `scheduler.py`

**核心职责**：按交易日历驱动整个流程。

```python
class TradingScheduler:
    """交易日调度器

    两种模式:
    1. 日频模式: 每个交易日 15:05 运行 ML → 组合 → 风控 → 下次开盘执行
    2. 日频+盘中: 盘前09:00扫描, 盘中每30分钟检查, 盘后15:05调仓
    """

    def __init__(self, engine: LiveTradingEngine, config: LiveTradingConfig):
        self.engine = engine
        self.config = config

    def start(self) -> None:
        """启动调度循环 (阻塞)"""

    def stop(self) -> None:
        """优雅停止"""

    def run_once(self, date: str | None = None) -> TradingSession:
        """手动触发一次完整流程 (用于回测验证或手动调仓)"""

    # 内部方法
    def _is_trading_day(self, date: date) -> bool:
        """判断是否为交易日 (使用 analysis_v2 已有交易日历)"""

    def _daily_pipeline(self, date: str) -> TradingSession:
        """日频管线: 信号 → 组合 → 风控 → 执行 → 记录"""

    def _pre_market_scan(self, date: str) -> None:
        """盘前扫描: TimingEngine.scan_pre_market()"""

    def _intraday_check(self, date: str) -> None:
        """盘中检查: drift detection / kill switch / timing 信号"""
```

**调度流程**:

```
交易日 T:

  09:00  盘前扫描
          ├─ TimingEngine.scan_pre_market(T)
          ├─ 更新 kill switch 状态 (检查昨日漂移/回撤)
          └─ 如果 kill switch 触发 → 暂停交易, 发告警

  09:30   开盘执行昨天下单
          ├─ 提交昨日计算的订单 (市价单, 或拆分为 TWAP)
          └─ T+1 卖出限制: 昨日买入的今日才能卖

  (盘中)  每 30min 检查
          ├─ 漂移检测 (如有新收益数据)
          ├─ 对持仓股票做 TimingEngine.scan()
          ├─ 如检测到 bearish → 标记为下一交易日减仓
          └─ kill switch 状态检查

  15:00   收盘
          └─ 等待成交回报 (if live mode)

  15:05   日末管线 (核心)
          ├─ 1. SignalAdapter.generate_target(T)
          │     → ML 选股 (V4/V3) + Timing 过滤
          ├─ 2. PortfolioBuilder.build(target, current, market_data)
          │     → 差分计算, 约束优化
          ├─ 3. RiskManager.run(weights, market_data)
          │     → 风控规则链 (回撤/VaR/行业集中度)
          ├─ 4. 如果 PASS → ExecutionEngine.compute_diff + submit
          ├─ 5. 如果 FAIL → 降级或跳过, 发告警
          ├─ 6. DriftDetector.update_and_check(predictions, returns)
          │     → 模型健康评估
          └─ 7. StateStore.persist() + 监控报告
```

### 3.5 组合构建 `portfolio_builder.py`

**复用策略**：从旧 `stock-backtracking-system/src/live_trading/portfolio_builder.py` 迁移核心逻辑，做以下适配:

| 变更 | 说明 |
|------|------|
| 接口统一 | `picks: pd.DataFrame[code, score]` → `target: TargetPortfolio` |
| 数据源 | 从 akshare 直接调用 → 通过 `analysis_v2.data` 层获取 |
| 输出格式 | `pd.DataFrame[code, target_weight]` → `PortfolioDiff` |
| 新增约束 | A 股最低 100 股整手限制、科创板(688) 200 股最低 |
| 和回测对齐 | 确保和 `backtesting/engine.py` 的换手/成本计算一致 |

```python
class PortfolioBuilder:
    """目标组合构建

    输入: SignalAdapter 的 TargetPortfolio + 当前持仓
    输出: PortfolioDiff (买入/卖出/持有列表 + 换手率)
    """

    def __init__(self, config: LiveTradingConfig):
        self.config = config

    def build(
        self,
        target: TargetPortfolio,
        current_positions: list[Position],
        market_data: pd.DataFrame,    # 行情数据 (来自 data 层)
        nav: float,                     # 当前净值
    ) -> PortfolioDiff:
        """核心方法: 计算目标 → 当前持仓的差异"""

    def _apply_lot_size(self, weights: pd.DataFrame, prices: pd.Series) -> pd.DataFrame:
        """A 股整手约束:
        - 主板/创业板: 100 股整手
        - 科创板(688): 200 股整手
        - 北交所(8/4开头): 100 股整手
        """

    def _apply_t_plus_1_filter(
        self,
        diff: PortfolioDiff,
        positions: list[Position],
        current_date: str,
    ) -> PortfolioDiff:
        """T+1 过滤: 当日买入的标的, 不能在当日的卖出列表中"""

    def _apply_turnover_constraint(
        self,
        diff: PortfolioDiff,
        max_turnover: float,
    ) -> PortfolioDiff:
        """换手率约束: 如果单次换手 > 阈值, 按优先级裁剪"""

    def _apply_liquidity_filter(
        self,
        diff: PortfolioDiff,
        volume_data: pd.DataFrame,
    ) -> PortfolioDiff:
        """流动性过滤: 排除日均成交额 < 阈值的标的"""
```

### 3.6 风控规则链 `risk_manager.py`

**复用策略**：从旧代码迁移 `CompositeRiskEngine` + 10 条规则，做以下适配:

| 变更 | 说明 |
|------|------|
| 数据源适配 | `ctx` 中的 `panel`, `returns_data` 改从 `analysis_v2.data` 层获取 |
| 行业分类 | 使用 `analysis_v2.data` 已有的申万行业分类 |
| 输出格式 | `ctx` 统一为 `PortfolioDiff` + `list[Position]` |
| 新增规则 | `ConcentrationRule` (个股集中度) — 已有但简化版 |

```python
class RiskManager:
    """风控规则链

    和旧版 CompositeRiskEngine 的关键区别:
    - 输入从 ctx dict → 强类型 PortfolioDiff + Position
    - 数据获取从 akshare 直接调 → analysis_v2.data 层缓存
    - 结果从模糊的 dict → RiskCheckResult with pass/fail/action
    """

    def __init__(self, config: LiveTradingConfig):
        self.config = config
        self.rules: list[RiskRule] = self._build_rules()

    def check(
        self,
        diff: PortfolioDiff,
        positions: list[Position],
        market_data: pd.DataFrame,
        nav: float,
    ) -> RiskCheckResult:
        """运行所有规则, 返回汇总结果"""

    def _build_rules(self) -> list[RiskRule]:
        """根据 config 构建规则链, 从以下规则中选取:
        - ConcentrationRule (个股集中度)
        - IndustryConcentrationRule (行业集中度)
        - MarketCapRule (最低市值)
        - LiquidityRule (最低流动性)
        - VaRRule (组合 VaR)
        - CVaRRule (条件 VaR)
        - VolatilityRule (波动率上限)
        - MaximumDrawdownRule (最大回撤)
        - BetaRule (Beta 上限)
        - KillSwitchRule (熔断检查)
        """

@dataclass
class RiskCheckResult:
    passed: bool
    actions: list[str]           # 建议的动作: ["reduce_position_X", "skip_buy_Y"]
    adjusted_diff: PortfolioDiff  # 调整后的组合差异 (可能和原始不同)
    warnings: list[str]           # 非致命警告
    blocked: bool = False         # 是否被 kill switch 阻断
```

### 3.7 执行引擎 `execution_engine.py`

**复用策略**：从旧代码迁移 `ExecutionEngine` 核心，重点改进:

| 变更 | 说明 |
|------|------|
| 真实价格 | `_get_current_price` 从 mock → 行情数据 |
| T+1 限制 | 新增 A 股卖出限制 (买入 T+1 才可卖出) |
| 整手约束 | 和 `PortfolioBuilder._apply_lot_size` 对齐 |
| 拆单策略 | 大额订单拆分为 TWAP (旧版只拆 3 等份) |
| 成交跟踪 | 异步成交回报 → 状态同步到 `StateStore` |

```python
class ExecutionEngine:
    """订单管理: 差分→拆单→提交→跟踪

   三层执行策略:
    1. 模拟盘 (PaperExchange): 收盘价撮合, 无真实委托
    2. 券商模拟盘 (QMT simulated): 通过 QMT API 提交但用模拟资金
    3. 实盘 (QMT live): 真实委托
    """

    def __init__(
        self,
        broker: BrokerAdapter,
        state_store: StateStore,
        config: LiveTradingConfig,
    ):
        self.broker = broker
        self.state = state_store
        self.config = config

    def execute(
        self,
        diff: PortfolioDiff,
        market_data: pd.DataFrame,
        nav: float,
    ) -> list[Order]:
        """执行组合差异: 生成订单, 拆分大单, 提交到 broker"""

    def cancel_all_pending(self) -> list[str]:
        """撤销所有待成交订单"""

    def cancel_order(self, order_id: str) -> bool:
        """撤销指定订单"""

    def poll_fills(self) -> list[Fill]:
        """轮询成交回报, 同步到 StateStore"""

    def get_execution_report(self) -> dict:
        """执行报告: 滑点, 成交率, 市场冲击"""

    # 内部方法
    def _diff_to_orders(
        self,
        diff: PortfolioDiff,
        prices: pd.Series,
        nav: float,
    ) -> list[Order]:
        """将 PortfolioDiff 转换为 Order 列表"""

    def _apply_lot_size(
        self,
        symbol: str,
        target_shares: int,
    ) -> int:
        """整手约束: 主板100股, 科创板200股"""

    def _split_large_order(
        self,
        order: Order,
        avg_daily_volume: float,
        max_participation_rate: float = 0.05,
    ) -> list[Order]:
        """大单拆分: 基于日均成交量确定拆分数量"""

    def _estimate_slippage(
        self,
        symbol: str,
        quantity: int,
        avg_daily_volume: float,
    ) -> float:
        """估算滑点: 基于 participation rate 模型"""
```

### 3.8 模拟交易所 `paper_exchange.py`

**核心职责**：模拟盘模式下进行订单撮合，不需要任何外部 broker。

```python
class PaperExchange(BrokerAdapter):
    """模拟交易所

    撮合规则:
    - 盘前下单 → 以收盘价成交 (日频调仓的典型场景)
    - 限价单 → 以指定价格成交 (如果价格触及)
    - 涨跌停不成交 (涨停无法买入, 跌停无法卖出)
    - T+1 限制 (当日买入不可当日卖出)
    - 印花税: 卖出 0.1%
    - 佣金: 双边 0.05% (最低 5 元)
    - 滑点模型: participation rate × √(quantity/volume) × spread
    """

    def __init__(self, config: LiveTradingConfig):
        self.config = config
        self._fills: list[Fill] = []
        self._data_provider = None  # 延迟注入, 使用 analysis_v2.data

    def send_order(self, order: Order) -> str:
        """模拟下单, 根据撮合规则确定成交"""

    def cancel_order(self, order_id: str) -> bool:
        """撤销订单 (模拟盘中时有用, 盘后一次清则不需要)"""

    def poll_fills(self) -> list[Fill]:
        """获取成交结果"""

    def get_positions(self) -> list[Position]:
        """获取当前模拟持仓"""

    def get_cash(self) -> float:
        """获取模拟现金"""

    # 内部方法
    def _match_order(self, order: Order, market_data: pd.DataFrame) -> Fill | None:
        """撮合引擎: 根据市场数据判断是否成交"""

    def _is_limit_up(self, symbol: str, date: str) -> bool:
        """判断是否涨停 (买入限制)"""

    def _is_limit_down(self, symbol: str, date: str) -> bool:
        """判断是否跌停 (卖出限制)"""

    def _calculate_slippage(
        self, symbol: str, quantity: int, side: str, volume: float
    ) -> float:
        """市场冲击滑点模型"""

    def _calculate_commission(self, price: float, quantity: int, side: str) -> float:
        """佣金 + 印花税计算"""
```

### 3.9 Broker 抽象 `broker_adapter.py`

```python
from abc import ABC, abstractmethod


class BrokerAdapter(ABC):
    """交易通道抽象接口

    三种实现:
    1. PaperExchange: 模拟撮合 (本模块)
    2. QMTAdapter: 迅投 QMT (实盘/模拟盘)
    3. 未来可扩展: 通达信/同花顺 等
    """

    @abstractmethod
    def send_order(self, order: Order) -> str:
        """提交订单, 返回 broker order_id"""

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """撤销订单"""

    @abstractmethod
    def poll_fills(self) -> list[Fill]:
        """轮询成交回报"""

    @abstractmethod
    def get_positions(self) -> list[Position]:
        """查询当前持仓"""

    @abstractmethod
    def get_cash(self) -> float:
        """查询可用现金"""

    @abstractmethod
    def get_order_status(self, order_id: str) -> Order | None:
        """查询订单状态"""


class QMTAdapter(BrokerAdapter):
    """迅投 QMT (xtquant) 实现

    依赖:
    - xtquant 包 (需在 QMT 客户端环境运行)
    - QMT 账号配置 (通过 LiveTradingConfig)

    使用方式:
    1. 本地安装 QMT 客户端
    2. pip install xtquant
    3. 配置 config.qmt_path / qmt_account / qmt_password
    4. mode="simulated" 用模拟盘, mode="live" 用实盘

    注意:
    - xtquant 必须在 QMT 客户端运行时连接
    - 模拟盘和实盘使用同一 API, 只是账号不同
    - T+1 限制由 QMT 本身处理
    """

    def __init__(self, config: LiveTradingConfig):
        self.config = config
        self._xt = None  # lazy import xtquant
        self._session = None
        self._connected = False

    def connect(self) -> bool:
        """连接 QMT 交易服务器"""

    def disconnect(self) -> None:
        """断开连接"""

    def send_order(self, order: Order) -> str:
        """通过 xtquant 下单"""

    def cancel_order(self, order_id: str) -> bool:
        """通过 xtquant 撤单"""

    def poll_fills(self) -> list[Fill]:
        """查询成交回报 (QMT 需要轮询)"""

    def get_positions(self) -> list[Position]:
        """查询 QMT 持仓"""

    def get_cash(self) -> float:
        """查询 QMT 资金"""

    def get_order_status(self, order_id: str) -> Order | None:
        """查询 QMT 订单状态"""

    # 辅助方法
    def _symbol_to_qmt_code(self, symbol: str) -> str:
        """analysis_v2 symbol (000001.sz) → QMT 格式"""

    def _qmt_code_to_symbol(self, qmt_code: str) -> str:
        """QMT 格式 → analysis_v2 symbol"""
```

### 3.10 状态持久化 `state_store.py`

**核心变更**：从旧代码的纯内存+JSON 迁移到 SQLite，保证跨进程可靠。

```python
class StateStore:
    """交易状态持久化 (SQLite)

    旧版只有内存 dict + JSON 备份, 新版使用 SQLite:
    - 原子事务 (BEGIN/COMMIT)
    - 跨进程访问 (CLI status 查询)
    - 历史查询 (按日期查持仓/订单/净值)
    - 崩溃恢复 (WAL 模式)

    表结构:
    - positions: symbol, shares, avg_price, first_buy_date
    - orders: order_id, symbol, side, quantity, price, status, ...
    - fills: fill_id, order_id, symbol, side, quantity, price, ...
    - nav_history: date, nav, cash, market_value, positions_count
    - trading_sessions: date, mode, status, summary
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()

    def save_positions(self, positions: list[Position]) -> None:
        """保存当前持仓 (覆盖)"""

    def load_positions(self) -> list[Position]:
        """加载当前持仓"""

    def save_order(self, order: Order) -> None:
        """保存订单"""

    def update_order(self, order: Order) -> None:
        """更新订单状态"""

    def load_orders(self, date: str | None = None) -> list[Order]:
        """加载订单 (按日期过滤)"""

    def save_fill(self, fill: Fill) -> None:
        """保存成交"""

    def load_fills(self, date: str | None = None) -> list[Fill]:
        """加载成交记录"""

    def save_nav(self, date: str, nav: float, cash: float, market_value: float) -> None:
        """记录每日净值"""

    def load_nav_history(self, start_date: str | None = None) -> pd.DataFrame:
        """加载净值曲线"""

    def save_session(self, session: TradingSession) -> None:
        """保存交易日会话"""

    def load_session(self, date: str) -> TradingSession | None:
        """加载交易日会话"""

    def backup(self) -> str:
        """创建备份 (SQLite VACUUM INTO)"""

    def get_summary(self) -> dict:
        """当前状态汇总: 持仓数, 最新净值, 最近交易日期"""
```

### 3.11 模型漂移检测 `drift_detector.py`

**复用策略**：直接迁移旧代码 `AdvancedDriftDetector`，输入格式适配:

| 旧版输入 | 新版输入 |
|----------|----------|
| `predictions_df: [model, date, code, score]` | 同格式，由 `SignalAdapter` 记录 |
| `actual_returns_df: [date, code, ret]` | 从 `analysis_v2.data` 获取 |

```python
class DriftDetector:
    """模型漂移检测

    直接复用旧版 AdvancedDriftDetector 的核心算法:
    - IC / rolling IC / IC trend
    - PSI (Population Stability Index)
    - KS 统计量
    - 分布漂移
    - 预测稳定性
    - 异常比例

    适配点:
    - baseline 建立: 用训练集 IC 作为基线
    - daily update: 每日收盘后用当日预测 + 实际收益更新
    - health → alert: 检测到 WARNING/CRITICAL 时触发 Monitor
    """

    def __init__(self, config: LiveTradingConfig):
        self.config = config
        self._detector = AdvancedDriftDetector(
            ic_floor=config.drift_ic_floor,
            psi_threshold=config.drift_psi_threshold,
            window=config.drift_check_window,
        )

    def daily_check(
        self,
        predictions: pd.DataFrame,  # [model, date, code, score]
        actual_returns: pd.DataFrame,  # [date, code, ret]
    ) -> ModelHealthMetrics:
        """每日检测, 返回健康状态"""

    def should_pause_trading(self) -> bool:
        """连续 N 次 CRITICAL → 暂停交易"""

    def should_retrain(self) -> bool:
        """连续 M 次 WARNING → 建议重训练"""
```

### 3.12 监控告警 `monitor.py`

```python
class Monitor:
    """健康检查 + 告警通知

    告警渠道:
    - log: Python logging
    - dingtalk: 钉钉机器人 Webhook
    - feishu: 飞书机器人 Webhook
    - email: SMTP 邮件

    告警类型:
    - drift_warning: 模型漂移 WARNING
    - drift_critical: 模型漂移 CRITICAL → 暂停交易
    - risk_breach: 风控规则触发
    - kill_switch: 熔断触发
    - execution_error: 下单失败
    - daily_report: 每日收盘报告 (净值/持仓/换手率/漂移指标)
    """

    def __init__(self, config: LiveTradingConfig):
        self.config = config

    def alert(self, alert: HealthAlert) -> None:
        """发送告警到所有配置的渠道"""

    def send_daily_report(self, session: TradingSession) -> None:
        """发送每日报告"""

    # 内部方法
    def _send_log(self, alert: HealthAlert) -> None:
        """日志告警"""

    def _send_dingtalk(self, alert: HealthAlert) -> None:
        """钉钉 Webhook"""

    def _send_feishu(self, alert: HealthAlert) -> None:
        """飞书 Webhook"""

    def _send_email(self, alert: HealthAlert) -> None:
        """邮件通知"""
```

### 3.13 Kill Switch `kill_switch.py`

**复用策略**：迁移旧代码，改进以下几点:

| 变更 | 说明 |
|------|------|
| 数据源 | `_get_market_return/volatility` 从 mock → `analysis_v2.data` |
| 与 RiskManager 集成 | kill switch 触发 → RiskManager 的 `KillSwitchRule` |
| 持久化 | 状态写入 `StateStore`，进程重启后可恢复 |
| 与 Monitor 集成 | 状态变更 → 发送告警 |

```python
class KillSwitch:
    """紧急熔断机制

    和旧版的主要区别:
    - 数据源从 mock → 真实行情
    - 状态从纯内存 → StateStore 持久化
    - 触发 → 同时通知 Monitor 和 RiskManager

    状态: ACTIVE → WARNING → PAUSED → HALTED
    ⚠ WARNING: 减仓, 只允许卖出
    ⏸ PAUSED: 暂停所有交易
    🛑 HALTED: 必须手动恢复
    """

    def can_trade(self, order_type: str = "any") -> bool:
        """是否允许交易"""

    def trigger(self, trigger: KillSwitchTrigger, reason: str) -> None:
        """触发熔断"""

    def resume(self, reason: str) -> bool:
        """恢复 (HALTED 状态需手动)"""
```

### 3.14 主引擎 `engine.py`

```python
class LiveTradingEngine:
    """实时交易主引擎

    组合所有组件, 编排日频交易流程。
    这是 live_trading 模块的唯一对外入口。
    """

    def __init__(self, config: LiveTradingConfig | None = None):
        self.config = config or LiveTradingConfig()

        # 核心组件
        self.signal_adapter = SignalAdapter(self.config)
        self.portfolio_builder = PortfolioBuilder(self.config)
        self.risk_manager = RiskManager(self.config)
        self.state_store = StateStore(self.config.db_path)
        self.monitor = Monitor(self.config)
        self.drift_detector = DriftDetector(self.config)
        self.kill_switch = KillSwitch(self.config)

        # 执行层 (根据 mode 选择)
        self.broker = self._create_broker()
        self.execution_engine = ExecutionEngine(
            self.broker, self.state_store, self.config
        )

        # 调度器 (外部创建后注入)
        self._scheduler: TradingScheduler | None = None

    def run_daily(self, date: str | None = None) -> TradingSession:
        """执行一次日频交易流程

        这是核心方法, 被 Scheduler 在每个交易日调用:

        1. kill_switch.can_trade() → 如果 False, 跳过
        2. signal_adapter.generate_target(date) → 目标组合
        3. portfolio_builder.build(target, current_positions, ...) → PortfolioDiff
        4. risk_manager.check(diff, positions, ...) → RiskCheckResult
        5. 如果 PASS:
           a. execution_engine.execute(diff, ...) → list[Order]
           b. broker.poll_fills() → list[Fill]
           c. state_store.update_positions(fills)
        6. 如果 FAIL:
           a. 尝试调整后的 diff (adjusted_diff)
           b. 如果仍 FAIL → 跳过, 记录原因
        7. drift_detector.daily_check(predictions, returns)
        8. monitor.send_daily_report(session)
        9. state_store.save_session(session)
        """

    def run_backtest(
        self,
        start_date: str,
        end_date: str,
        initial_capital: float = 1_000_000,
    ) -> pd.DataFrame:
        """回测验证: 用历史数据走一遍日频流程

        关键: 和 analysis_v2/backtesting 的区别
        - backtesting/ 用 vectorbt, 假设完美执行
        - 这里用 PaperExchange, 模拟真实撮合 (含滑点/涨跌停/T+1)
        - 目的: 验证 live_trading 管线在历史数据上的表现
        """

    def get_status(self) -> dict:
        """当前状态: 持仓, 净值, 漂移状态, kill switch 状态"""

    def emergency_stop(self, reason: str) -> None:
        """紧急停止: 撤销所有挂单, 暂停交易"""

    # 内部方法
    def _create_broker(self) -> BrokerAdapter:
        """根据 config.mode 创建 broker:
        - paper → PaperExchange
        - simulated → QMTAdapter (模拟盘)
        - live → QMTAdapter (实盘)
        """

    def _load_current_state(self) -> tuple[list[Position], float]:
        """从 StateStore 加载当前持仓和净值"""

    def _fetch_market_data(self, date: str) -> pd.DataFrame:
        """通过 analysis_v2.data 层获取当日行情"""
```

### 3.15 CLI 命令 `cli.py`

```python
# 注册到 analysis-v2 主 CLI

# analysis-v2 live start [--mode paper|simulated|live] [--config PATH]
# analysis-v2 live stop
# analysis-v2 live status
# analysis-v2 live run-once [--date YYYYMMDD] [--mode paper]
# analysis-v2 live backtest --start YYYYMMDD --end YYYYMMDD
# analysis-v2 live positions
# analysis-v2 live nav-history [--start YYYYMMDD] [--end YYYYMMDD]
# analysis-v2 live drift-report
# analysis-v2 live force-rebalance [--date YYYYMMDD]
```

---

## 4. 数据流详图

### 4.1 日频调仓 (核心流程)

```
日期 T (交易日)

┌───────────────────────────────────────────────────────────────────────────────┐
│                         15:05 日末管线                                       │
│                                                                              │
│  ┌─────────────────────┐                                                     │
│  │ 1. Kill Switch Check │──── FAIL ──→ 跳过, 发告警, 返回空 Session         │
│  └──────────┬──────────┘                                                     │
│             │ PASS                                                           │
│  ┌──────────▼───────────────────────────────────────────────┐                 │
│  │ 2. SignalAdapter.generate_target(T)                       │                 │
│  │    ├─ V4: CombinedStrategy.run(T)                         │                 │
│  │    │   ├─ score_weekly(最新周频因子)                       │                 │
│  │    │   ├─ score_daily(当日因子)                            │                 │
│  │    │   └─ combine() → target 30 stocks                    │                 │
│  │    └─ Timing 过滤 (可选): 对持仓 + 候选扫描              │                 │
│  └──────────┬───────────────────────────────────────────────┘                 │
│             │ TargetPortfolio                                                  │
│  ┌──────────▼───────────────────────────────────────────────┐                 │
│  │ 3. PortfolioBuilder.build(target, current, market_data)   │                 │
│  │    ├─ compute diff (buys / sells / holds)                  │                 │
│  │    ├─ apply lot size (100/200 股整手)                      │                 │
│  │    ├─ apply T+1 filter (当日买入不可卖)                    │                 │
│  │    ├─ apply turnover constraint (< 50%)                    │                 │
│  │    └─ apply liquidity filter                              │                 │
│  └──────────┬───────────────────────────────────────────────┘                 │
│             │ PortfolioDiff                                                   │
│  ┌──────────▼───────────────────────────────────────────────┐                 │
│  │ 4. RiskManager.check(diff, positions, market_data)         │                 │
│  │    ├─ ConcentrationRule (< 8% 单股)                       │                 │
│  │    ├─ IndustryConcentrationRule (< 25% 行业)               │                 │
│  │    ├─ MarketCapRule (> 10 亿)                             │                 │
│  │    ├─ LiquidityRule (> 100 万日成交)                       │                 │
│  │    ├─ VaRRule (< 5%)                                      │                 │
│  │    ├─ MaximumDrawdownRule (< 15%)                         │                 │
│  │    └─ BetaRule (< 1.3)                                    │                 │
│  └──────────┬───────────────────────────────────────────────┘                 │
│             │ RiskCheckResult                                                 │
│             │── PASS ────────────────────────────────────┐                    │
│             │── FAIL (adjustable) ──→ 重试 adjusted_diff ─┤                   │
│             │── FAIL (blocked) ──→ 跳过, 发告警          │                    │
│                                                        │                    │
│  ┌─────────────────────────────────────────────────────▼──────────────────┐    │
│  │ 5. ExecutionEngine.execute(diff, market_data, nav)                     │    │
│  │    ├─ diff → orders (计算股数, 整手约束)                               │    │
│  │    ├─ 大单拆分 (participation rate)                                    │    │
│  │    ├─ 滑点估算                                                         │    │
│  │    └─ broker.send_order(order) × N                                     │    │
│  └──────────┬───────────────────────────────────────────────────────────┘    │
│             │ list[Order]                                                    │
│  ┌──────────▼───────────────────────────────────────────────────────────┐    │
│  │ 6. PaperExchange / QMT 撮合                                           │    │
│  │    ├─ Paper: 以收盘价模拟成交, 处理涨跌停                              │    │
│  │    └─ QMT: 等待成交回报                                               │    │
│  └──────────┬───────────────────────────────────────────────────────────┘    │
│             │ list[Fill]                                                     │
│  ┌──────────▼───────────────────────────────────────────────────────────┐    │
│  │ 7. StateStore 更新                                                     │    │
│  │    ├─ positions (买入/卖出后更新)                                       │    │
│  │    ├─ nav (计算当日净值)                                               │    │
│  │    └─ session (完整交易记录)                                            │    │
│  └──────────┬───────────────────────────────────────────────────────────┘    │
│             │                                                                │
│  ┌──────────▼───────────────────────────────────────────────────────────┐    │
│  │ 8. DriftDetector.daily_check(predictions, returns)                     │    │
│  │    ├─ IC, PSI, KS 统计量                                              │    │
│  │    ├─ health: HEALTHY / WARNING / CRITICAL                            │    │
│  │    └─ WARNING → 告警; CRITICAL ×3 → 暂停交易                         │    │
│  └──────────┬───────────────────────────────────────────────────────────┘    │
│             │                                                                │
│  ┌──────────▼───────────────────────────────────────────────────────────┐    │
│  │ 9. Monitor.send_daily_report(session)                                  │    │
│  │    ├─ 净值: {前日净值} → {当日净值} ({涨跌幅}%)                       │    │
│  │    ├─ 持仓变动: 买入 {N} 只, 卖出 {M} 只                               │    │
│  │    ├─ 换手率: {turnover}%, 滑点: {slippage}bps                        │    │
│  │    ├─ 风控状态: 全部通过 / {X} 条触发                                  │    │
│  │    └─ 漂移状态: {health}                                              │    │
│  └───────────────────────────────────────────────────────────────────────┘    │
└───────────────────────────────────────────────────────────────────────────────┘
```

### 4.2 盘中监控流程

```
盘中 (09:30 - 15:00, 每 30 分钟)

┌───────────────────────────────────┐
│ 1. Kill Switch 状态检查            │
│    ├─ 检查市场跌幅                 │
│    └─ 检查组合回撤                 │
└──────────┬────────────────────────┘
           │ 正常
┌──────────▼────────────────────────┐
│ 2. 对持仓股票做 TimingEngine.scan  │
│    ├─ bearish → 标记下个交易日减仓 │
│    └─ bullish → 无动作             │
└──────────┬────────────────────────┘
           │
┌──────────▼────────────────────────┐
│ 3. Drift Detector 检查            │
│    └─ 如有当日预测 + 实际收益数据 │
└──────────┬────────────────────────┘
           │
┌──────────▼────────────────────────┐
│ 4. 如果需要紧急操作:               │
│    ├─ Kill Switch 触发 → 停止交易  │
│    ├─ 极端情况 → emergency_stop()  │
│    └─ Monitor 发送告警             │
└───────────────────────────────────┘
```

---

## 5. 与现有系统的集成

### 5.1 信号源集成

```python
# SignalAdapter 直接调用 analysis_v2 已有模块

from analysis_v2.ml.v4.strategy import CombinedStrategy
from analysis_v2.ml.v3.live.predictor import load_latest_model, score_today, apply_hard_rules
from analysis_v2.ml.v2.live.predictor import run as v2_run
from analysis_v2.timing_engine.engine import TimingEngine


class SignalAdapter:
    def __init__(self, config: LiveTradingConfig):
        # V4: 直接实例化 CombinedStrategy
        if config.signal_source == "ml_v4":
            self._v4 = CombinedStrategy(V4Config(
                v2_percentile=config.signal_v2_percentile,
                v3_percentile=config.signal_v3_percentile,
                top_k=config.max_positions,
                weighting=config.weighting,
            ))

        # Timing: 按需加载 GoldenConfig
        if config.timing_config_path:
            self._timing = TimingEngine(config_path=config.timing_config_path)
            self._timing.watchlist = config.timing_watchlist

    def generate_target(self, date: str) -> TargetPortfolio:
        if self.config.signal_source == "ml_v4":
            df, date_str = self._v4.run(daily_date=date)
            # df columns: instrument, combined_score, weight
            return TargetPortfolio(
                date=date_str,
                source=SignalSource.ML_V4,
                holdings=df.rename(columns={"instrument": "symbol"}),
            )
```

### 5.2 数据层集成

```python
# 通过 analysis_v2.data 层获取行情, 不直接调用 akshare

from analysis_v2.data import get_stock_daily, get_index_daily, get_stock_info
from analysis_v2.core.config import MARKET_DATA_DIR


class PaperExchange:
    def _get_close_price(self, symbol: str, date: str) -> float:
        """从 analysis_v2 数据层获取收盘价"""
        df = get_stock_daily(symbol, start_date=date, end_date=date)
        return df["close"].iloc[0]

    def _is_limit_up(self, symbol: str, date: str) -> bool:
        """通过涨跌幅判断涨停"""
        df = get_stock_daily(symbol, start_date=date, end_date=date)
        return df["pct_chg"].iloc[0] >= 9.9  # 科创板 19.9 单独处理
```

### 5.3 回测验证集成

```python
# 和 analysis_v2/backtesting 互补, 不是替代

# backtesting/ 用 vectorbt:
#   - 假设完美执行 (收盘价即成交价)
#   - 快速遍历多年数据
#   - 适合因子评估和策略研发

# live_trading.run_backtest() 用 PaperExchange:
#   - 模拟真实撮合 (滑点、涨跌停、T+1)
#   - 速度慢但更真实
#   - 适合验证交易管线的执行效果

# 推荐流程:
# 1. 因子/策略研发 → backtesting/ (快速假设完美执行)
# 2. 策略验证 → live_trading.run_backtest() (模拟真实交易摩擦)
# 3. 模拟盘 → PaperExchange (日频运行, 无真实资金)
# 4. 实盘 → QMTAdapter (真实资金)
```

---

## 6. 复用评估与迁移清单

### 6.1 从旧代码直接迁移

| 模块 | 旧文件 | 新文件 | 迁移难度 | 说明 |
|------|--------|--------|---------|------|
| PortfolioBuilder | `portfolio_builder.py` (560行) | `portfolio_builder.py` | **低** | 接口小改, 核心逻辑复用 |
| CompositeRiskEngine | `risk_manager.py` (605行) | `risk_manager.py` | **低** | 输入格式适配 |
| AdvancedDriftDetector | `drift_detector.py` (387行) | `drift_detector.py` | **低** | 几乎原样迁移 |
| KillSwitch | `kill_switch.py` (378行) | `kill_switch.py` | **中** | mock 数据源需替换 |
| StateStore | `state_store.py` (141行) | `state_store.py` | **中** | 内存 → SQLite |
| PredictionValidator | `prediction_validator.py` (470行) | _(不迁移)_ | - | 由 SignalAdapter 内部数据保证 |
| PipelineRunner | `pipeline_runner.py` (578行) | `engine.py` | **高** | 重写编排逻辑, 复用错误恢复思路 |
| ExecutionEngine | `execution_engine.py` (301行) | `execution_engine.py` | **中** | 加整手/T+1/真实价格 |

### 6.2 新增模块

| 模块 | 说明 | 预估行数 |
|------|------|---------|
| `types.py` | 核心类型定义 | ~150 |
| `config.py` | 配置 | ~120 |
| `signal_adapter.py` | 信号适配 | ~200 |
| `scheduler.py` | 调度器 | ~150 |
| `paper_exchange.py` | 模拟交易所 | ~300 |
| `broker_adapter.py` | Broker 抽象 + QMT | ~250 |
| `monitor.py` | 告警通知 | ~150 |
| `engine.py` | 主引擎编排 | ~300 |
| `cli.py` | CLI 命令 | ~100 |

**总预估**: 迁移 ~2000 行 + 新增 ~1700 行 ≈ **3700 行**

---

## 7. 实现优先级与里程碑

### Phase 1: Paper Trading 基础 (MVP)

**目标**: 能跑通日频模拟盘管线, 生成交易记录和净值曲线。

```
✅ types.py              — 核心类型
✅ config.py             — 配置
✅ signal_adapter.py     — V4 信号源 (只支持 ml_v4)
✅ portfolio_builder.py  — 迁移 + 整手约束
✅ execution_engine.py   — 迁移 + 改进
✅ paper_exchange.py     — 模拟撮合 (收盘价成交, T+1, 涨跌停)
✅ state_store.py        — SQLite 持久化
✅ engine.py             — run_daily() 核心流程
✅ cli.py               — live run-once / live status

验证方式:
1. 用 2024-01 ~ 2024-12 历史数据跑 run_backtest()
2. 对比 analysis_v2/backtesting 的结果, 差异应在交易摩擦内
3. 净值曲线回撤、换手率、持仓数符合预期
```

### Phase 2: 风控 + 监控

**目标**: 加入风控规则链和模型漂移检测, 有告警通知。

```
✅ risk_manager.py           — 迁移 10 条规则, 适配输入格式
✅ drift_detector.py         — 迁移, 接入 analysis_v2 数据
✅ kill_switch.py            — 迁移, 接入真实行情
✅ monitor.py                — 日志 + 钉钉告警
✅ engine.py                 — 集成风控到日频流程

验证方式:
1. 风控规则单元测试 (每个规则独立)
2. 构造极端场景测试 (回撤超限、行业集中度过高)
3. 漂移检测用历史 IC 数据测试
4. Kill Switch 模拟市场暴跌场景
```

### Phase 3: 调度器 + 择时集成

**目标**: 自动化日频运行, 接入 TimingEngine 日内过滤。

```
✅ scheduler.py              — APScheduler 日频调度
✅ signal_adapter.py         — 支持 timing 过滤模式
✅ engine.py                 — 盘前扫描 + 盘中检查
✅ cli.py                    — live start / live stop

验证方式:
1. 连续运行 1 周模拟盘 (PaperExchange)
2. 验证调度器不漏交易日、不重复执行
3. Timing 过滤效果: 对比有无择时的净值曲线
```

### Phase 4: QMT 实盘

**目标**: 可选券商实盘交易通道。

```
✅ broker_adapter.py          — QMT 完整实现
✅ engine.py                  — 论盘/实盘模式切换
✅ 集成测试                    — 论盘环境全流程测试

前置条件:
- QMT 客户端安装和配置
- xtquant 包安装
- 券商模拟盘开通
- 至少 1 个月 PaperExchange 稳定运行记录
```

---

## 8. 关键技术决策

### 8.1 为什么选择 QMT 作为首选 Broker?

| 维度 | QMT (迅投) | vnpy | rqalpha | 自建 |
|------|-----------|------|---------|------|
| A股支持 | **原生** | CTP为主 | 日线回测 | 需自建 |
| Python SDK | **xtquant** | vnpy API | rqalpha API | 需自建 |
| 模拟盘 | **内置** | 需配置 | 内置 | 需自建 |
| 下单类型 | **丰富** (市价/限价/条件) | 中等 | 简单 | 需自建 |
| 社区 | 中等 | **最大** | 中等 | 无 |
| 市场覆盖 | **A股+期货+期权** | 全品种 | A股 | 自定义 |
| 和 analysis_v2 契合度 | **最高** (A股专注) | 中等 (偏期货) | 高 (偏回测) | 最高但成本大 |

**结论**: QMT 是 A 股量化最主流的实盘通道。analysis_v2 专注于 A 股因子选股, QMT 最为契合。

### 8.2 为什么 PaperExchange 而不是用券商模拟盘?

1. **独立验证**: PaperExchange 可以在没有券商账号的情况下运行, 方便开发调试
2. **确定性**: 券商模拟盘的撮合规则不完全透明, PaperExchange 的滑点/T+1 规则完全可控
3. **回测验证**: `run_backtest()` 可以对历史数据做 "前向测试", 这是券商模拟盘做不到的
4. **渐进式**: Paper → 券商模拟盘 → 实盘, 每一步都可以对比差异

### 8.3 为什么 SQLite 而不是纯 JSON/Parquet?

| 维度 | JSON (旧版) | Parquet | **SQLite** |
|------|-------------|---------|-----------|
| 原子写入 | 需要手动 (SHA256) | 天然 | 天然 (事务) |
| 并发访问 | 不好 | 只读 | **WAL 模式** |
| 历史查询 | 需要遍历文件 | 需要分区 | **SQL 查询** |
| 跨进程 | 不安全 | 只读 | **安全** |
| 崩溃恢复 | 需要备份 | 天然 | **WAL 自动恢复** |

### 8.4 为什么日频而不是分钟级?

1. **信号源特性**: V4 CombinedStrategy 是日频选股, TimingEngine 提供日内择时但本质是辅助过滤
2. **因子频率**: analysis_v2 的因子计算基于日线数据, 分钟级因子需要额外开发
3. **实盘可行性**: 日频调仓在收盘后计算、次日开盘执行, 避免高频交易的技术复杂度
4. **滑点可控**: 日频交易量小, 市场冲击低, 和回测假设的差异更小
5. **未来扩展**: Phase 3 支持 TimingEngine 日内过滤, 本质还是日频框架, 盘中只做减仓操作

---

## 9. 风险与缓解

| 风险 | 影响 | 缓解方案 |
|------|------|---------|
| QMT 连接不稳定 | 无法下单/撤单 | KillSwitch 监控连接状态; 自动降级到 PaperExchange |
| 模型漂移未及时发现 | 亏损 | DriftDetector 日频检测, IC<0.03 触发告警, 连续 CRITICAL 暂停 |
| 滑点模型不准 | 实盘和回测差异大 | PaperExchange 用 participation rate 模型; 券商模拟盘验证 |
| T+1 限制遗漏 | 当日买入当日卖出 | PortfolioBuilder._apply_t_plus_1_filter() 强制; QMT 本身也限制 |
| 涨跌停无法成交 | 订单挂起 | PaperExchange 检查涨停/跌停; ExecutionEngine 设超时撤销 |
| 系统崩溃 | 交易中断 | StateStore SQLite WAL 崩溃恢复; 重新启动后从 StateStore 恢复持仓 |
| 数据源延迟 | 因子计算失败 | ResilientPipelineRunner 错误恢复; 降级模式 (使用前一日因子) |
| 并发安全 | 状态不一致 | StateStore 使用 SQLite 事务; ExecutionEngine 使用线程锁 |

---

## 10. 测试策略

### 10.1 单元测试

每个模块独立测试:

| 模块 | 测试重点 |
|------|---------|
| `signal_adapter.py` | V4 输出 → TargetPortfolio 格式转换; Timing 过滤逻辑 |
| `portfolio_builder.py` | 整手约束; T+1 过滤; 换手率限制; 流动性过滤 |
| `risk_manager.py` | 每条规则的边界条件; 规则链的优先级 |
| `paper_exchange.py` | 涨跌停; 滑点模型; 佣金计算; T+1 限制 |
| `execution_engine.py` | 大单拆分; 优先级排序; 成交跟踪 |
| `state_store.py` | 原子写入; 崩溃恢复; 并发访问 |
| `drift_detector.py` | IC 计算正确性; PSI/KS 边界值; 连续 WARNING 触发暂停 |

### 10.2 集成测试

日频全流程模拟:

```python
def test_daily_pipeline():
    """用历史数据走一遍完整日频流程"""
    engine = LiveTradingEngine(LiveTradingConfig(mode="paper"))
    session = engine.run_daily("20240301")

    # 验证: 有成交记录
    assert len(session.fills) > 0
    # 验证: 净值合理变化
    assert session.nav_after > 0
    # 验证: 风控通过
    assert session.risk_checks_passed
    # 验证: 持仓在限制内
    positions = engine.state_store.load_positions()
    assert all(p.weight <= 0.08 for p in positions)
```

### 10.3 回测验证

```python
def test_backtest_consistency():
    """对比 live_trading 回测和 vectorbt 回测的差异"""
    # 1. 用 vectorbt 跑回测 (完美执行假设)
    bt_result = single_factor_backtest(...)

    # 2. 用 live_trading.run_backtest() (模拟交易摩擦)
    lt_result = engine.run_backtest("20230101", "20240101")

    # 3. 差异应在交易摩擦范围内
    # 净值差异 < 5%, 换手率差异 < 10%
    assert abs(lt_result.total_return - bt_result.total_return) < 0.05
```

---

## 11. 文件存储规范

```
data_cache/live_trading/
├── state.db                    # SQLite 状态数据库
├── backups/                     # 每日备份
│   ├── state_20240301.db
│   └── ...
├── sessions/                    # 交易日会话 (Parquet)
│   ├── 20240301.parquet
│   └── ...
├── reports/                     # 每日报告
│   ├── 20240301_daily_report.json
│   └── ...
└── drift/                       # 漂移检测结果
    ├── drift_20240301.parquet
    └── ...
```

符合 `core/config.py` 的临时数据层规范, 使用 `TEMP_LIVE_TRADING_DIR` 常量。
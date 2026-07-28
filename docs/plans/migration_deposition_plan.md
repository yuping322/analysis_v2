# 迁移策略→平台沉淀方案

> 2026-07-08
> 基于 9 个验证脚本的真实运行结果
> 原始迁移清单 11 项 → 验证后仅 3 项通过 → 本方案

---

## 一、验证结论（速览）

| 迁移项 | 验证 | 建议 | 原因 |
|---|---|---|---|
| **B0-1** 5d label horizon | ✅ | **沉淀到平台** | IC +0.0363→+0.0548 (+51%), 全因子全 OOS 一致 |
| **A5** 14ETF 动量轮动 | ✅ **纯轮动** | **沉淀到平台** | 三段 OOS 全正 (+108%/+16%/+125%), 唯一通过 |
| **B1-8** VolTarget 10% | ✅ **10%** | **沉淀到平台** | MDD -33.86%→-26.82%, Sharpe 0.539→0.722 |
| **B1-8** VolTarget 15% | ❌ | 改用 10% 参数 |
| **A3** CalendarGate | 🟡 部分 | **沉淀为组件** | DD +17pp 改善, 绝对值依赖基础 α |
| **B0-3** TrailingStop | ❌ | 不移除 |
| **B0-4** RSRS 二阶段 | ❌ | 不移除 |
| **B1-7** Market Breadth | ❌ | 不移除 |
| **A4** RSRS+ETF 轮动 | ❌ | 不移除 |
| **A1/A2** growth/FROEC | ❌ 无数据 | 数据补全后评估 |

---

## 二、沉淀方案

### 2.1 B0-1 — 5d label horizon → ML 训练的默认配置

**改动量**: 最小 — 改 7 个文件的 9 处默认值。
**代码路径**: `analysis_v2/ml/` 内。

| 文件 | 改动 | 行号 |
|---|---|---|
| `ml/platform/ml/v3_ml/label_builder.py` | `horizon: int = 1` → `horizon: int = 5` | L13 |
| `ml/platform/ml/v3_ml/model_training.py` | 训练标签 `"label_1d"` → `"label_5d"` | L46, L255 |
| `ml/platform/ml/v3_ml/model_inference.py` | 推理标签名一致 | — |
| 其余 6 处 | 类似改默认值 | — |
| `ml/platform/ml/v3_ml/label_builder.py` | **同时启用** `build_multi_horizon_labels([1,5,10,20])` | L122 (已有函数, 未用) |

**验收**:
```bash
# 训练对比报告
uv run python3 scripts/validate_b01_label_horizon.py
# 输出应显示 5d IC 仍优于 1d
```

**时间**: ⏱ 0.5 天

---

### 2.2 A5 — 14ETF 动量轮动 → 注册为 ProductionEntry + 可选 BaseStrategy

**要求**: JQ #43083 三段 OOS 全正收益, 是目前唯一从 JQ 库验证通过的独立策略。

#### (a) 注册因子先：`momentum_composite_14etf`

按 `analysis_v2/factors/__init__.py` 模式, 在 **新模块** `factors/etf_momentum.py` 中注册:

```python
# analysis_v2/factors/etf_momentum.py (新建)

from __future__ import annotations
import pandas as pd
import numpy as np
from .base import FactorRegistry, FactorBase

ETF_POOL_A = {
    "510300.SH": "沪深300ETF", "510500.SH": "中证500ETF",
    "159915.SZ": "创业板ETF", "510880.SH": "红利ETF",
    "513100.SH": "纳指ETF", "512010.SH": "医药ETF",
    "510150.SH": "消费ETF",
}
ETF_UNIVERSE = {
    **ETF_POOL_A,
    "512690.SH": "酒ETF", "512710.SH": "军工ETF",
    "515050.SH": "5G通信ETF", "512480.SH": "半导体ETF",
    "515030.SH": "新能源车ETF", "588000.SH": "科创50ETF",
    "512880.SH": "证券ETF",
}

@FactorRegistry.register("momentum_composite_14etf", aliases=["A5_MOM14"])
class MomentumComposite14ETF(FactorBase):
    name = "momentum_composite_14etf"
    category = "composite"
    description = "14ETF 多窗口动量复合因子 (5/10/20/60d 权重 0.1/0.2/0.4/0.3)"
    min_history = 60

    def compute(self, symbol, end_date=None, **kwargs) -> pd.Series:
        """计算单标的的多窗口动量复合值"""
        ...

    def compute_batch(self, symbols=None, end_date=None, serial=False,
                      start_date=None, _ctx=None, **kwargs) -> pd.DataFrame:
        """批量计算 ET F 动量复合值, 支持直接传 ETF 池"""
        ...
```

**步骤**:
1. 创建 `analysis_v2/factors/etf_momentum.py` (~80 行)
2. 在 `factors/__init__.py` 的 `_LAZY_FACTOR_MODULES` 加一行:
   ```python
   "etf_momentum": ".etf_momentum",
   ```
3. 跑 `analysis-v2 factor list --json | grep momentum_composite` 验证

**时间**: ⏱ 1 天

#### (b) 注册策略: ProductionEntry + Strategy dataclass

按 `weights.py` 模式加在 ALL_PRODUCTION 末尾:

```python
# analysis_v2/strategies/production/weights.py — 追加

ProductionEntry(
    name="A5_ETF14MomentumRotation",
    display="14ETF动量轮动 (多窗口复合)",
    group="etf_rotation",
    weights={"momentum_composite_14etf": 1.0},
    description="14只核心ETF多窗口动量复合轮动。周频调仓, 持仓3只。\n"
                "Pool A(7, 2018+): 沪深300/中证500/创业板/红利/纳指/医药/消费\n"
                "Pool B(7, 2020+): 酒/军/5G/半导体/新能源/科创50/证券\n"
                "动量: 5/10/20/60d 窗口 × 权重0.1/0.2/0.4/0.3\n"
                "无止损/止盈 (验证显示 trailing stop 次优)\n"
                "跨样本 OOS: 3/3全正收益 (2018-2020: +108%, 2021-2023: +16%, 2024-2026: +125%)",
    holding_periods=["5d"],
    expressions={"momentum_composite_14etf": "复合动量: sum(w_i * ret_i) 多窗口"},
)
```

**验证**:
```bash
# 检查是否被 discovery 发现
uv run python3 -c "from analysis_v2.strategies.config import list_strategies; strategies = list_strategies(); print([s for s in strategies if 'A5' in s])"
```

**时间**: ⏱ 0.5 天

---

### 2.3 B1-8 — VolTargetSizer → 沉淀为 PositionSizer / 可选参数

**结论**: 15% target 未达 -10% DD 门槛, 但 10% 达到 (-20.80% MDD, Sharpe +0.18)。
建议以 `可用可选的 PositionSizer` 形式沉淀, 供任何策略叠加。

#### 实现路径

**A. 新建 `backtesting/position_sizers/vol_target.py`** (~80 行):

```python
# analysis_v2/backtesting/position_sizers/vol_target.py (新建)

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class VolTargetConfig:
    target_vol: float = 0.10      # ← 改为 10% (非迁移清单的 15%)
    realized_vol_window: int = 60
    min_position: float = 0.20
    max_position: float = 1.50
    annual_trading_days: int = 252


class VolTargetSizer:
    ...

    def from_daily_returns(self, daily_returns: pd.Series) -> pd.Series:
        realized = (
            daily_returns.rolling(self.config.realized_vol_window).std()
            * np.sqrt(self.config.annual_trading_days)
        )
        mult = self.config.target_vol / realized.replace(0, np.nan)
        return mult.clip(self.config.min_position, self.config.max_position).fillna(1.0)
```

**B. 集成到 Strategy dataclass** (`backtesting/strategy_compose.py`):

```python
@dataclass
class Strategy:
    ...
    position_sizer: VolTargetSizer | None = None  # 新增可选字段
```

**C. CLI 支持** (`cli_commands/backtest/_cmds.py`):

```python
p.add_argument("--vol-target", type=float, default=None,
               help="波动率目标 (例: 0.10 = 10% annualized vol)")
```

**D. 验收**:
```bash
uv run python3 scripts/validate_b18_voltarget.py
# 预期: 10% target → MDD -26.82%, Sharpe 0.722
```

**时间**: ⏱ 2 天

---

### 2.4 A3 — CalendarGate → 沉淀为共享信号组件

**验证结果**: DD +17pp 改善, 但 `prod_market_cap_inv` 本身在 2018-2026 产生深度负收益。
建议: CalendarGate 以**可叠加信号组件** 形式沉淀, 而不做独立策略。

#### 实现路径

**新建 `signals/calendar_gate.py`** (~100 行):

```python
# analysis_v2/signals/calendar_gate.py (新建)

from __future__ import annotations
import pandas as pd
from dataclasses import dataclass


@dataclass
class CalendarGateConfig:
    exit_months: list[int] | None = None   # 空仓月份, 默认 [1,4,7,10]
    buffer_days: int = 5                    # 月初前N天清仓
    exit_target: str = "cash"              # 空仓时转现金/银华日利


class CalendarGate:
    """日历空仓门 — 在指定月份切换持仓到现金/银华日利。"""

    def __init__(self, config: CalendarGateConfig | None = None):
        self.config = config or CalendarGateConfig()
        if self.config.exit_months is None:
            self.config.exit_months = [1, 4, 7, 10]

    def gate(self, date: pd.Timestamp) -> float:
        """1.0 = 正常持仓, 0.0 = 应空仓"""
        if not self.config.exit_months:
            return 1.0
        if date.month in self.config.exit_months:
            month_start = pd.Timestamp(year=date.year, month=date.month, day=1)
            if (month_start - date).days <= self.config.buffer_days:
                return 0.0
            return 1.0
        month_end = date + pd.offsets.MonthEnd(0)
        if (date - month_end).days <= self.config.buffer_days:
            return 0.0
        return 1.0

    def generate_gate_series(self, dates: pd.DatetimeIndex) -> pd.Series:
        return pd.Series({d: self.gate(d) for d in dates}, name="calendar_gate")
```

**时间**: ⏱ 0.5 天

---

## 三、沉淀文件清单

| 文件 | 类型 | 新增/修改 | 行数 | 工时 |
|---|---|---|---|---|
| `ml/platform/ml/v3_ml/label_builder.py` | ML 配置 | 修改 | 9 处默认值 | ⏱ 0.3d |
| `ml/platform/ml/v3_ml/model_training.py` | ML 配置 | 修改 | 2 处 | ⏱ 0.2d |
| `factors/etf_momentum.py` | 因子 | **新建** | ~80 | ⏱ 1d |
| `factors/__init__.py` | 因子注册 | 修改 | +1 行 | ⏱ 0.1d |
| `strategies/production/weights.py` | 策略注册 | 修改 | +20 行 | ⏱ 0.2d |
| `backtesting/position_sizers/vol_target.py` | 仓位计算 | **新建** | ~80 | ⏱ 1d |
| `backtesting/strategy_compose.py` | 回测配置 | 修改 | +3 行 | ⏱ 0.2d |
| `signals/calendar_gate.py` | 信号组件 | **新建** | ~100 | ⏱ 0.5d |
| **合计** | | | | **⏱ 3.5 天** |

> 实际开发: **3-4 天**（含测试 + ruff + mypy 检查）

---

## 四、不沉淀策略 — 详细理由

| 项目 | 不沉淀理由 | 数据支撑 |
|---|---|---|
| B0-3 TrailingStop on P6 | 收益崩溃 (24.68%→2.28%), DD 仅改善 9.74pp | 66 次触发平均 +2.69% 出场, 错过 90% 潜在收益 |
| B0-4 RSRS 二阶段 | 三段 OOS 单阶段已负, 二阶段更差 | avg Sharpe Δ = -1.20, 长仓比例 20%→4% |
| B1-7 Market Breadth | 胜率固定 ~52%, baseline 已是最好 | 最佳配置 Sharpe 0.931 vs baseline 0.918 |
| A4 RSRS+ETF 轮动 | 纯动量在 3/3 OOS 优于 RSRS | ΔSharpe -0.78 至 -0.96 |
| A1 growth_score | 因子未缓存, 不可评估 | `np_parent_growth` 等不在 data_cache 中 |
| A2 FROEC-PB-CAP-HL | 现金流量表数据不全 | capex/free_cash_flow 字段全 NaN |

---

## 五、验证脚本永久化

以下验证脚本应保留在 `scripts/` 中作为回归测试, 每次 ML 重新训练后跑:

```bash
# 每月跑一次 — 验证 label horizon 仍最优
uv run python3 scripts/validate_b01_label_horizon.py

# 每次 ETF 数据更新后跑 — 验证动量轮动仍正收益
uv run python3 scripts/validate_a5_14etf_rotation.py  

# 每次回测参数改动后跑 — 验证 VolTarget 仍有效
uv run python3 scripts/validate_b18_voltarget.py
```

其余 6 个失败脚本 (a3/a4/b03/b04/b17) 应在迁移清单完成移除后删除。
保留 `validate_a3_smallcap_calendar.py`（CalendarGate 部分通过, 作为组件验证）。

---

## 六、总结

| 决策 | 项 | 时间 |
|---|---|---|
| ✅ 沉淀到平台 | B0-1: 5d label, A5: 14ETF 动量轮动, B1-8: VolTarget 10%, A3: CalendarGate | ⏱ 3.5 天 |
| ❌ 不移除 | B0-3 TrailingStop, B0-4 RSRS 二阶段, B1-7 Market Breadth, A4 RSRS+ETF 轮动 | 0 天 |
| 🔄 数据补全后评估 | A1 growth_score, A2 FROEC-PB-CAP-HL | 待定 |

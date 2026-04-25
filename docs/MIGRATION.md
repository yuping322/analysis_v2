# Analysis → Analysis V2 迁移设计文档

## 一、迁移目标

将旧版 `analysis` 模块中尚未迁移的核心业务逻辑，系统地迁移到 `analysis_v2` 架构中。确保：

1. **业务逻辑零遗漏** — 所有因子、信号、风控逻辑完整迁移
2. **彻底解耦** — 所有数据获取严格依赖 `AbstractDataSource` 的 22 个标准抽象方法
3. **统一注册机制** — 因子使用 `FactorRegistry`，信号使用 `SignalDetector`
4. **向后兼容** — 通过别名映射保留旧版 API 的调用方式

---

## 二、迁移策略：先复制、后适配

### 2.1 核心原则

| 原则 | 说明 |
|------|------|
| **先复制后改** | 先将原文件完整复制到 `analysis_v2` 对应目录，保证逻辑不丢失，再逐步适配 |
| **绝对依赖抽象接口** | 所有数据获取必须通过 `AbstractDataSource` 的 22 个方法，禁止绕过接口直接调用底层 |
| **统一注册机制** | 因子统一使用 `@FactorRegistry.register()` 装饰器，信号统一注册到 `SignalDetector` |
| **最小改动** | 只改数据获取层和注册方式，业务计算逻辑保持不变 |

### 2.2 适配清单（每个文件必须完成的改造）

```
┌──────────────────────────────────────────────────────────────┐
│  Step 1: 复制文件                                              │
│  ─────────────────────────────────────────────────────────── │
│  analysis/factors/xxx.py  →  analysis_v2/factors/xxx.py     │
│  analysis/signals/xxx.py  →  analysis_v2/signals/xxx.py     │
│                                                              │
│  Step 2: 替换数据获取                                          │
│  ─────────────────────────────────────────────────────────── │
│  ✗ from jk2bt.data.sources import get_adapter                │
│  ✗ _fetch_ohlcv() / _get_daily_ohlcv()                       │
│  ✓ self.data_source.get_stock_daily()                        │
│  ✓ self.data_source.get_valuation()                          │
│  ✓ self.data_source.get_financial()                          │
│  ✓ self.data_source.get_index_daily()                        │
│  ... (22 个标准方法)                                          │
│                                                              │
│  Step 3: 注册改造                                             │
│  ─────────────────────────────────────────────────────────── │
│  因子: global_factor_registry.register()                     │
│       → @FactorRegistry.register("name", aliases=[...])      │
│  信号: SIGNAL_DETECTORS dict                                 │
│       → SignalDetector.register()                           │
│                                                              │
│  Step 4: 使用 core.indicators                                │
│  ─────────────────────────────────────────────────────────── │
│  ✗ 本地重复实现的 MA/EMA/MACD/RSI/KDJ 等                     │
│  ✓ from ..core.indicators import ma, ema, macd, rsi, kdj     │
│                                                              │
│  Step 5: 使用 core.utils                                     │
│  ─────────────────────────────────────────────────────────── │
│  ✗ 本地定义的 safe_divide / normalize_date                   │
│  ✓ from ..core.utils import safe_divide, normalize_date      │
│                                                              │
│  Step 6: 类型注解 & 文档字符串                                  │
│  ─────────────────────────────────────────────────────────── │
│  补充完整类型注解和 docstring                                  │
└──────────────────────────────────────────────────────────────┘
```

### 2.3 数据获取映射表

旧版代码中的数据获取调用必须映射到 `AbstractDataSource` 的 22 个标准方法：

| 旧版调用方式 | 新版 AbstractDataSource 方法 | 类别 |
|-------------|------------------------------|------|
| `get_adapter().get_daily_data()` | `get_stock_daily()` | 行情数据 |
| `get_adapter().get_stock_daily()` | `get_stock_daily()` | 行情数据 |
| `get_adapter().get_index_daily()` | `get_index_daily()` | 指数数据 |
| `get_adapter().get_stock_valuation_baidu()` | `get_valuation()` | 估值数据 |
| `get_adapter().get_index_valuation()` | `get_index_valuation()` | 估值数据 |
| `finance.run_query()` / `get_income_statement()` | `get_financial(table="income")` | 财务数据 |
| `get_balance_sheet()` | `get_financial(table="balance")` | 财务数据 |
| `get_cashflow_statement()` | `get_financial(table="cashflow")` | 财务数据 |
| `get_finance_indicators()` | `get_finance_indicators()` | 财务指标 |
| `get_dividend()` | `get_dividend()` | 分红数据 |
| `get_index_stocks()` | `get_index_components()` | 指数成分 |
| `get_industry()` | `get_industry_daily()` | 行业数据 |
| `get_industry_list()` | `get_industry_list()` | 行业列表 |
| `get_industry_classification()` | `get_industry_classification()` | 行业分类 |
| `get_bond_yield()` | `get_bond_yield()` | 宏观数据 |
| `get_market_spot()` | `get_market_spot()` | 行情快照 |
| `get_money_flow()` | `get_money_flow()` | 资金流向 |
| `get_north_money()` | `get_north_money()` | 北向资金 |
| `get_north_money_holdings()` | `get_north_money_holdings()` | 北向持仓 |
| `get_trade_days()` | `get_trading_calendar()` | 交易日历 |
| `get_security_info()` | `get_stock_info()` | 股票信息 |
| `get_margin_trading()` | `get_margin_trading()` | 融资融券 |

---

## 三、待迁移模块清单

### 3.1 因子模块 (factors/)

#### 3.1.1 估值因子 — `factors/valuation.py`

| 项目 | 详情 |
|------|------|
| 来源 | `analysis/factors/valuation.py` (~924 行) |
| 目标 | `analysis_v2/factors/valuation.py` |
| 依赖接口 | `get_valuation()`, `get_stock_daily()` |
| 包含因子 | `market_cap`, `pe_ratio`, `pb_ratio`, `ps_ratio`, `pcf_ratio`, `circulating_market_cap` 等 |
| 改造要点 | 移除多源 fallback 逻辑（由 adapter 层处理），改用 `self.data_source.get_valuation()` |

#### 3.1.2 财务因子 — `factors/fundamentals.py`

| 项目 | 详情 |
|------|------|
| 来源 | `analysis/factors/fundamentals.py` |
| 目标 | `analysis_v2/factors/fundamentals.py` |
| 依赖接口 | `get_financial()`, `get_finance_indicators()` |
| 包含因子 | `ROE`, `ROA`, `RNOA`, `net_profit_ratio`, `gross_profit_margin` 等 |
| 改造要点 | 财务报表获取改用 `self.data_source.get_financial(table="income"/"balance"/"cashflow")` |

#### 3.1.3 成长因子 — `factors/growth.py`

| 项目 | 详情 |
|------|------|
| 来源 | `analysis/factors/growth.py` |
| 目标 | `analysis_v2/factors/growth.py` |
| 依赖接口 | `get_financial()`, `get_finance_indicators()` |
| 包含因子 | `profit_growth`, `revenue_growth`, `net_profit_growth` 等 |
| 改造要点 | 财务数据获取走抽象接口 |

#### 3.1.4 质量因子 — `factors/quality.py`

| 项目 | 详情 |
|------|------|
| 来源 | `analysis/factors/quality.py` |
| 目标 | `analysis_v2/factors/quality.py` |
| 依赖接口 | `get_financial()`, `get_finance_indicators()` |
| 包含因子 | `debt_to_asset`, `leverage`, `current_ratio`, `quick_ratio` 等 |
| 改造要点 | 资产负债表数据走 `get_financial(table="balance")` |

#### 3.1.5 Barra 风格因子 — `factors/barra.py`

| 项目 | 详情 |
|------|------|
| 来源 | `analysis/factors/barra.py` |
| 目标 | `analysis_v2/factors/barra.py` |
| 依赖接口 | `get_stock_daily()`, `get_index_daily()`, `get_valuation()` |
| 包含因子 | `beta`, `momentum`, `residual_volatility`, `liquidity`, `size`, `book_to_price` 等 |
| 改造要点 | 行情和估值数据全部走抽象接口 |

#### 3.1.6 因子预处理 — `factors/preprocess.py`

| 项目 | 详情 |
|------|------|
| 来源 | `analysis/factors/preprocess.py` (~348 行) |
| 目标 | `analysis_v2/factors/preprocess.py` |
| 依赖接口 | 无（纯计算逻辑） |
| 包含函数 | `winsorize_med`, `standardlize`, `neutralize`, `orthogonalize` |
| 改造要点 | 无数据依赖，直接复制 + 补充类型注解 |

#### 3.1.7 财务指标因子 — `factors/financial_metrics.py`

| 项目 | 详情 |
|------|------|
| 来源 | `analysis/factors/financial_metrics.py` |
| 目标 | `analysis_v2/factors/financial_metrics.py` |
| 依赖接口 | `get_finance_indicators()`, `get_financial()` |
| 包含因子 | `EPS`, `ROE`, `ROA`, 增长率等 indicator 风格的财务指标 |
| 改造要点 | 统一走 `get_finance_indicators()` |

#### 3.1.8 自定义因子 — `factors/custom.py`

| 项目 | 详情 |
|------|------|
| 来源 | `analysis/factors/custom.py` |
| 目标 | `analysis_v2/factors/custom.py` |
| 依赖接口 | 视具体因子而定 |
| 改造要点 | 逐个分析数据依赖，映射到对应抽象方法 |

#### 3.1.9 常量定义 — `factors/constants.py`

| 项目 | 详情 |
|------|------|
| 来源 | `analysis/factors/constants.py` (~241 行) |
| 目标 | `analysis_v2/factors/constants.py` |
| 依赖接口 | 无 |
| 包含内容 | `CNE6_STYLE_FACTORS`, `FACTOR_LIBRARY`, `FACTOR_IC_BASE` |
| 改造要点 | 直接复制，无需改造 |

#### 3.1.10 数据源辅助 — `factors/data_sources.py`

| 项目 | 详情 |
|------|------|
| 来源 | `analysis/factors/data_sources.py` |
| 目标 | **不迁移**（功能已由 `analysis_v2/data/` 替代） |
| 说明 | `TurnoverDataSource`、retry 逻辑等已由 `Jk2btDataAdapter` 和 `MockDataAdapter` 替代 |

#### 3.1.11 财务表查询 — `factors/finance_tables.py`

| 项目 | 详情 |
|------|------|
| 来源 | `analysis/factors/finance_tables.py` |
| 目标 | **不迁移**（功能已由 `get_financial()` 接口替代） |
| 说明 | `finance.run_query` 风格接口已抽象为 `get_financial(table, period)` |

#### 3.1.12 Qlib Alpha 因子 — `factors/qlib_alpha.py`

| 项目 | 详情 |
|------|------|
| 来源 | `analysis/factors/qlib_alpha.py` |
| 目标 | `analysis_v2/factors/qlib_alpha.py` |
| 依赖接口 | `get_stock_daily()` |
| 包含因子 | Alpha101 / Alpha191 系列因子 |
| 改造要点 | 行情数据走 `get_stock_daily()`，纯计算逻辑不变 |

#### 3.1.13 因子风险分析 — `factors/risk.py`

| 项目 | 详情 |
|------|------|
| 来源 | `analysis/factors/risk.py` |
| 目标 | `analysis_v2/factors/risk.py` |
| 依赖接口 | `get_stock_daily_batch()`, `get_index_daily()` |
| 包含函数 | 因子协方差矩阵、因子风险分析 |
| 改造要点 | 批量行情数据走 `get_stock_daily_batch()` |

### 3.2 信号模块 (signals/)

#### 3.2.1 市场情绪信号 — `signals/sentiment.py`

| 项目 | 详情 |
|------|------|
| 来源 | `analysis/signals/sentiment.py` |
| 目标 | `analysis_v2/signals/sentiment.py` |
| 依赖接口 | `get_bond_yield()`, `get_market_spot()`, `get_valuation()`, `get_north_money()` |
| 包含信号 | `crowding_ratio`, `gisi`, `fed_model`, `graham_index` |
| 改造要点 | 宏观/行情/估值数据全部走抽象接口，信号类继承 `SignalBase` |

#### 3.2.2 信号基类 — `signals/base.py`

| 项目 | 详情 |
|------|------|
| 来源 | `analysis/signals/base.py` |
| 目标 | **已存在** `analysis_v2/signals/base.py` |
| 说明 | V2 已有完整的 `SignalBase` + `SignalDetector` 实现，无需迁移 |
| 注意 | 旧版 `_fetch_ohlcv()` 函数已废弃，所有信号应通过 `self.data_source` 获取数据 |

### 3.3 已迁移模块（无需处理）

以下模块已在 `analysis_v2` 中完成迁移：

| 模块 | 状态 |
|------|------|
| `core/types.py` | ✅ 完成 |
| `core/interface.py` | ✅ 完成（22 个抽象方法） |
| `core/indicators.py` | ✅ 完成（27 个纯函数） |
| `core/utils.py` | ✅ 完成 |
| `data/jk2bt_data_adapter.py` | ✅ 完成 |
| `data/mock_adapter.py` | ✅ 完成 |
| `data/akshare_adapter.py` | ✅ 完成 |
| `data/fetcher.py` | ✅ 完成 |
| `factors/base.py` | ✅ 完成（FactorRegistry） |
| `factors/technical.py` | ✅ 完成（22 个技术因子） |
| `signals/base.py` | ✅ 完成（SignalDetector） |
| `signals/cross.py` | ✅ 完成 |
| `signals/breakthrough.py` | ✅ 完成 |
| `signals/divergence.py` | ✅ 完成 |
| `signals/extreme.py` | ✅ 完成 |
| `signals/rsrs.py` | ✅ 完成 |
| `risk/volatility.py` | ✅ 完成 |
| `risk/drawdown.py` | ✅ 完成 |
| `risk/position.py` | ✅ 完成 |

---

## 四、迁移步骤详解

### 4.1 第一阶段：估值与财务因子（优先级：高）

**目标文件**: `valuation.py`, `fundamentals.py`, `growth.py`, `quality.py`, `financial_metrics.py`

**步骤**:

1. **复制文件** 到 `analysis_v2/factors/` 目录
2. **替换导入**：
   ```python
   # 删除
   from jk2bt.data.sources import get_adapter
   from jk2bt.data.market.stock import get_stock_daily

   # 替换为
   from ..core.interface import DataSourceContext
   ```
3. **替换数据获取**：
   ```python
   # 旧版
   df = get_adapter().get_stock_valuation_baidu(symbol, indicators=['pe_ratio', 'pb_ratio'])

   # 新版
   df = self.data_source.get_valuation(symbol, start_date=start, end_date=end)
   ```
4. **注册因子**：
   ```python
   @FactorRegistry.register("pe_ratio", aliases=["PE", "pe_ratio_ttm"])
   class PERatioFactor(FactorBase):
       name = "pe_ratio"
       category = "valuation"
       description = "市盈率 (TTM)"

       def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
           df = self.data_source.get_valuation(symbol, end_date=end_date)
           return df["pe_ratio"]
   ```
5. **补充类型注解**和文档字符串

### 4.2 第二阶段：Barra 与 Qlib 因子（优先级：中）

**目标文件**: `barra.py`, `qlib_alpha.py`, `risk.py`

**步骤**:
1. 复制文件
2. 替换所有 `get_stock_daily()` / `get_index_daily()` 调用为 `self.data_source.get_stock_daily()` / `self.data_source.get_index_daily()`
3. 批量数据获取使用 `self.data_source.get_stock_daily_batch()`
4. 注册因子，补充类型注解

### 4.3 第三阶段：因子预处理与常量（优先级：中）

**目标文件**: `preprocess.py`, `constants.py`

**步骤**:
1. `preprocess.py` — 无数据依赖，直接复制 + 补充类型注解
2. `constants.py` — 直接复制
3. 更新 `__init__.py` 导出

### 4.4 第四阶段：市场情绪信号（优先级：低）

**目标文件**: `signals/sentiment.py`

**步骤**:
1. 复制文件
2. 将函数式信号改为类式信号，继承 `SignalBase`
3. 替换所有数据获取为 `self.data_source` 调用
4. 注册到 `SignalDetector`

### 4.5 第五阶段：自定义因子（优先级：低）

**目标文件**: `custom.py`

**步骤**:
1. 逐个分析每个自定义因子的数据依赖
2. 映射到对应的 `AbstractDataSource` 方法
3. 注册因子

---

## 五、代码改造模板

### 5.1 因子改造模板

```python
"""
估值因子 - 迁移自 analysis/factors/valuation.py
"""
from typing import Optional
import pandas as pd

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide


@FactorRegistry.register("market_cap", aliases=["market_cap", "MCAP", "总市值"])
class MarketCapFactor(FactorBase):
    """总市值因子"""

    name = "market_cap"
    category = "valuation"
    description = "总市值（亿元）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs
    ) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)
        return df["market_cap"]


@FactorRegistry.register("pe_ratio", aliases=["PE", "pe_ratio", "市盈率"])
class PERatioFactor(FactorBase):
    """市盈率因子 (TTM)"""

    name = "pe_ratio"
    category = "valuation"
    description = "市盈率 (TTM)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs
    ) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)
        return df["pe_ratio"]
```

### 5.2 信号改造模板

```python
"""
市场情绪信号 - 迁移自 analysis/signals/sentiment.py
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import SignalBase
from ..core.utils import safe_divide


class CrowdingRatioSignal(SignalBase):
    """拥挤度信号"""

    name = "crowding_ratio"
    signal_type = "sentiment"
    description = "市场拥挤度指标"

    def __init__(
        self,
        threshold: float = 2.0,
        data_source: Optional[AbstractDataSource] = None
    ):
        super().__init__(data_source)
        self.threshold = threshold

    def detect(
        self,
        symbol: str,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        # 通过抽象接口获取数据
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)
        if df.empty or len(df) < 20:
            return pd.DataFrame()

        # 业务计算逻辑（保持不变）
        returns = df["close"].pct_change()
        vol = returns.rolling(20).std()
        vol_ma = vol.rolling(60).mean()
        crowding = safe_divide(vol, vol_ma)

        signals = []
        for i in range(len(df)):
            if crowding.iloc[i] > self.threshold:
                signals.append({
                    "date": df.index[i],
                    "type": "crowding_high",
                    "direction": "sell",
                    "strength": min(crowding.iloc[i] / (2 * self.threshold), 1.0),
                    "metadata": {"crowding_ratio": crowding.iloc[i]},
                })

        return pd.DataFrame(signals)
```

### 5.3 别名映射模板

旧版 `FACTOR_ALIAS_MAP` 中的别名应迁移到 `@FactorRegistry.register` 的 `aliases` 参数：

```python
# 旧版 analysis/factors/base.py
FACTOR_ALIAS_MAP = {
    "MA5": "ma_5",
    "ma5": "ma_5",
    "PE": "pe_ratio",
    "pe_ratio_ttm": "pe_ratio",
    "总市值": "market_cap",
    # ... 150+ aliases
}

# 新版 analysis_v2/factors/xxx.py
@FactorRegistry.register("ma_5", aliases=["MA5", "ma5"])
class MA5Factor(FactorBase): ...

@FactorRegistry.register("pe_ratio", aliases=["PE", "pe_ratio_ttm", "市盈率"])
class PERatioFactor(FactorBase): ...

@FactorRegistry.register("market_cap", aliases=["MCAP", "总市值"])
class MarketCapFactor(FactorBase): ...
```

---

## 六、迁移检查清单

每个文件迁移完成后，必须逐项检查：

### 6.1 数据获取检查

- [ ] 无 `from jk2bt.data` 直接导入
- [ ] 无 `_fetch_ohlcv()` / `_get_daily_ohlcv()` / `_history_adapter()` 等本地数据获取函数
- [ ] 所有数据获取通过 `self.data_source.get_xxx()` 调用
- [ ] 使用的接口方法在 `AbstractDataSource` 中已定义（22 个方法之一）

### 6.2 注册机制检查

- [ ] 因子使用 `@FactorRegistry.register("name", aliases=[...])` 装饰器
- [ ] 信号继承 `SignalBase` 并实现 `detect()` 方法
- [ ] 信号通过 `SignalDetector.register()` 注册
- [ ] 旧版别名已迁移到 `aliases` 参数

### 6.3 代码质量检查

- [ ] 无重复的 `safe_divide` / `normalize_date` 等工具函数（使用 `core.utils`）
- [ ] 无重复的 MA/EMA/MACD/RSI/KDJ 等指标计算（使用 `core.indicators`）
- [ ] 完整的类型注解
- [ ] 完整的文档字符串
- [ ] 异常处理结构化（不使用宽泛的 `except Exception`）

### 6.4 测试检查

- [ ] 使用 `MockDataAdapter` 可独立运行
- [ ] 因子 `compute()` 返回 `pd.Series`（或 `pd.DataFrame` 对于多列因子）
- [ ] 信号 `detect()` 返回标准格式：`date`, `type`, `direction`, `strength`, `metadata`

---

## 七、迁移顺序与依赖关系

```
                    ┌─────────────────────┐
                    │  Stage 0: 基础设施    │  ✅ 已完成
                    │  core/ + data/       │
                    └──────────┬──────────┘
                               │
              ┌────────────────┼────────────────┐
              ▼                ▼                ▼
    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
    │ Stage 1      │  │ Stage 2      │  │ Stage 3      │
    │ 估值 & 财务   │  │ Barra & Qlib │  │ 预处理 & 常量 │
    │ (高优先级)    │  │ (中优先级)    │  │ (中优先级)    │
    │              │  │              │  │              │
    │ valuation.py │  │ barra.py     │  │ preprocess.py│
    │ fundamentals │  │ qlib_alpha.py│  │ constants.py │
    │ growth.py    │  │ risk.py      │  │              │
    │ quality.py   │  │              │  │              │
    │ financial_   │  │              │  │              │
    │  metrics.py  │  │              │  │              │
    └──────────────┘  └──────────────┘  └──────────────┘
              │                │                │
              └────────────────┼────────────────┘
                               ▼
                    ┌─────────────────────┐
                    │  Stage 4: 情绪信号   │  (低优先级)
                    │  sentiment.py       │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │  Stage 5: 自定义因子 │  (低优先级)
                    │  custom.py          │
                    └─────────────────────┘
```

**依赖说明**:
- Stage 1 的估值/财务因子是基础，Barra 因子依赖估值数据
- Stage 3 的预处理函数被 Stage 1/2 的因子使用，但无数据依赖，可并行
- Stage 4 的情绪信号依赖 Stage 1 的估值因子数据
- Stage 5 的自定义因子视具体实现而定

---

## 八、风险与注意事项

### 8.1 数据格式差异

| 差异 | 旧版 | 新版 |
|------|------|------|
| 列名 | 可能为中文或大小写混用 | 统一小写英文 |
| 日期索引 | 可能为字符串列 | 统一 `DatetimeIndex` |
| 复权处理 | 调用方自行处理 | `get_stock_daily(adjust="qfq")` |

**应对**: 数据格式标准化由 `Jk2btDataAdapter._normalize_ohlcv()` 统一处理，因子/信号层无需关心。

### 8.2 别名兼容

旧版 `FACTOR_ALIAS_MAP` 包含 150+ 别名，迁移时必须完整映射：

```python
# 迁移前：整理旧版别名映射表
# 迁移时：将别名写入 @FactorRegistry.register(aliases=[...])
# 迁移后：删除 FACTOR_ALIAS_MAP
```

### 8.3 缓存机制

旧版因子计算有缓存机制（`_factor_cache`），新版暂不实现。如迁移后发现性能问题，可在 `FactorBase` 层统一添加缓存，而非在每个因子中重复实现。

### 8.4 财务数据周期

旧版财务数据获取可能混用季度/年度/TTM，新版通过 `get_financial(table, period)` 的 `period` 参数明确区分：

```python
# 旧版
income = get_income_statement(symbol)  # 默认季度

# 新版
income = self.data_source.get_financial(symbol, table="income", period="quarterly")
ttm_income = self.data_source.get_financial(symbol, table="income", period="ttm")
```

### 8.5 异常处理

旧版大量使用 `except Exception: return None` 的宽泛捕获。新版应：

```python
# 旧版
try:
    df = get_data(...)
except Exception:
    return None

# 新版
try:
    df = self.data_source.get_valuation(symbol, end_date=end_date)
except ValueError as e:
    # 数据不存在或格式错误
    return pd.Series(dtype=float)
except RuntimeError as e:
    # 数据源未初始化
    raise
```

---

## 九、迁移验证

### 9.1 单元测试策略

每个迁移完成的文件应通过以下测试：

```python
import pytest
from analysis_v2.data.mock_adapter import MockDataAdapter
from analysis_v2.core.interface import DataSourceContext
from analysis_v2.factors import FactorRegistry, compute_factor

@pytest.fixture(autouse=True)
def setup_mock_data():
    """每个测试使用 Mock 数据源"""
    DataSourceContext.set_data_source(MockDataAdapter())
    yield
    DataSourceContext.reset()

def test_pe_ratio_factor():
    """验证 PE 因子计算"""
    result = compute_factor("pe_ratio", "000001.XSHE")
    assert not result.empty
    assert result.dtype == float

def test_factor_aliases():
    """验证别名映射"""
    assert FactorRegistry.get("PE") is not None
    assert FactorRegistry.get("pe_ratio_ttm") is not None
```

### 9.2 集成验证

```python
# 验证完整数据流
from analysis_v2.data.adapter import init_data_source
from analysis_v2.factors import compute_factors
from analysis_v2.signals import SignalDetector, MACrossSignal

init_data_source()

# 计算多因子
factors = compute_factors(
    ["pe_ratio", "pb_ratio", "market_cap", "roe", "ma_5", "rsi_14"],
    "000001.XSHE"
)

# 检测信号
detector = SignalDetector()
detector.register(MACrossSignal(fast=5, slow=20))
signals = detector.detect_all("000001.XSHE")
```

---

## 十、迁移进度追踪

| 阶段 | 文件 | 状态 | 备注 |
|------|------|------|------|
| **Stage 1** | | | |
| | `factors/valuation.py` | ⬜ 待迁移 | ~924 行 |
| | `factors/fundamentals.py` | ⬜ 待迁移 | |
| | `factors/growth.py` | ⬜ 待迁移 | |
| | `factors/quality.py` | ⬜ 待迁移 | |
| | `factors/financial_metrics.py` | ⬜ 待迁移 | |
| **Stage 2** | | | |
| | `factors/barra.py` | ⬜ 待迁移 | |
| | `factors/qlib_alpha.py` | ⬜ 待迁移 | |
| | `factors/risk.py` | ⬜ 待迁移 | |
| **Stage 3** | | | |
| | `factors/preprocess.py` | ⬜ 待迁移 | ~348 行 |
| | `factors/constants.py` | ⬜ 待迁移 | ~241 行 |
| **Stage 4** | | | |
| | `signals/sentiment.py` | ⬜ 待迁移 | |
| **Stage 5** | | | |
| | `factors/custom.py` | ⬜ 待迁移 | |
| **跳过** | | | |
| | `factors/data_sources.py` | ⬛ 不迁移 | 已由 adapter 层替代 |
| | `factors/finance_tables.py` | ⬛ 不迁移 | 已由 get_financial() 替代 |

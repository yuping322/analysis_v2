# 因子系统对齐 — 设计文档

> 商业数据源对齐计划  
> 工作目录: `analysis_factors/`  
> 创建: 2026-05-07

---

## 一、设计目标

将我方 1017 个因子与商业数据源 260 个因子**完全对齐**：
1. 同名同义 → 值一致
2. 同名异义 → 重命名消除冲突
3. 商业有/我方无 → 补齐
4. 数据源缺失 → 构造 Mock 接口

---

## 二、命名规范

### 2.1 与商业源对齐的命名

商业源使用 **CamelCase + 大写数字** 风格，新增因子统一采用此风格：

| 类型 | 商业源示例 | 我方新名 |
|---|---|---|
| MA比值 | `MAC5`, `MAC10` | `MAC5`, `MAC10` |
| ATR原始值 | `ATR6`, `ATR14` | `ATR6_raw`, `ATR14_raw` |
| EMA比值 | `EMA5` | `EMA5` |
| BIAS | `BIAS10` | `BIAS10` |
| ROC | `ROC20` | `ROC20` |
| 财务 | `EBITDA`, `ROE_TTM` | `EBITDA`, `ROE_TTM` |

### 2.2 已有因子改名（消除冲突）

| 当前名 | 含义 | 商源同名指 | 冲突？ | 改名方案 |
|---|---|---|---|---|
| `atr_14` | ATR/close 归一化 | ATR 原始值 | **是** | `atr_14` → `ATR14_norm`（保留别名）；新增 `ATR14_raw` |
| `atr_6` | 同上 | 同上 | **是** | 同上 |
| `ma_5`~`ma_120` | 绝对价格均线 | SMA/close 比值 | **是** | `ma_5` 保留不变；新增 `MAC5` 等比值版 |
| `bias_*` | 乖离率 | 乖离率 | 否 | 新增 `BIAS5` 等为别名/主名 |
| `roc_*` | 变动率 | 变动率 | 否 | 新增 `ROC6` 等为别名/主名 |

### 2.3 注册方式

```python
# 方式一：注册商业名为主名，旧名为别名
@FactorRegistry.register("ATR14_raw", aliases=["atr_14_raw"], category="technical")
class ATR14RawFactor(FactorBase): ...

# 方式二：函数式注册
FactorRegistry.register("MAC5", compute_mac_ratio, 
    inputs=["close"], params={"window": 5},
    category="technical", description="SMA(close,5)/close")
```

---

## 三、模块划分

```
analysis_factors/
├── README.md
├── DESIGN.md                          # 本文件
├── factor_mapping.md                  # 因子映射文档
├── factor_mapping.py                  # 映射数据结构
├── verify_mapping.py                  # 验证脚本
│
├── new_factors/                       # 新增因子实现
│   ├── __init__.py                    # 注册入口
│   ├── mac_ratio.py                   # MAC 比值系列 (MAC5~MAC120)
│   ├── atr_raw.py                     # ATR 原始值系列
│   ├── financial_ratios.py            # 财报比率因子
│   ├── growth_extra.py                # 成长性补充
│   └── risk_extra.py                  # 风险因子补充
│
├── mock_data/                         # Mock 数据接口
│   ├── __init__.py
│   ├── mock_financial.py              # Mock 财务报表数据
│   ├── mock_balance.py                # Mock 资产负债表
│   └── mock_cashflow.py               # Mock 现金流量表
│
├── tests/                             # 测试
│   ├── test_mac_ratio.py
│   ├── test_atr_raw.py
│   ├── test_financial_ratios.py
│   └── test_integration.py            # 集成对比测试
│
└── scripts/                           # 执行脚本
    ├── compute_all.py                 # 全量因子计算
    └── compare_with_commercial.py     # 与商业源逐日对比
```

---

## 四、新增因子详细设计

### 4.1 MAC 比值系列 (6个)

**商源公式**: `SMA(close, N) / close`

| 新因子名 | 公式 | 窗口 | 数据依赖 |
|---|---|---|---|
| `MAC5` | SMA(close,5)/close | 5 | close |
| `MAC10` | SMA(close,10)/close | 10 | close |
| `MAC20` | SMA(close,20)/close | 20 | close |
| `MAC60` | SMA(close,60)/close | 60 | close |
| `MAC120` | SMA(close,120)/close | 120 | close |

**实现**: 添加到 `_BATCH_COMPUTABLE_FACTORS` + 在 `_compute_batch_factors` 中与 `emac_*` 类似处理。

```python
# 在 computer.py _compute_batch_factors 中添加:
for w in [5, 10, 20, 60, 120]:
    ma_val = daily.groupby("symbol")["close"].transform(
        lambda x, ww=w: x.rolling(ww, min_periods=ww).mean()
    )
    result[f"MAC{w}"] = ma_val / daily["close"]
```

### 4.2 ATR 原始值系列 (2个)

**商源公式**: `EMA(TR, N)` (绝对价格波动，不除以close)

| 新因子名 | 公式 | 窗口 |
|---|---|---|
| `ATR6_raw` | EMA(TR, 6) | 6 |
| `ATR14_raw` | EMA(TR, 14) | 14 |

**实现**: 已有的 `compute_atr()` 函数返回的是原始ATR（当前 `atr_14`、`atr_6` 列直接是原始值），只需确保输出中包含。

**与现有 atr_norm 的关系**:
- 现有 `atr_14` = 原始ATR(14)（在 batch 中直接是 `compute_atr(daily, 14)` 结果）
- 现有 `atr_norm` = ATR / close
- **核查**: 当前 `atr_14` 在 batch compute 中就是原始值，但在 technical.py 中注册的 `atr_14` 因子是归一化版...

需要仔细核对！让我先确认 `atr_14` 实际输出的是什么。

### 4.3 重命名的因子 (已有，加商业名别名)

以下因子功能一致，仅需添加商业命名作为主名或别名：

**技术类** (加入 `_BATCH_COMPUTABLE_FACTORS`):

```
BIAS5, BIAS10, BIAS20, BIAS60    ← 已有 bias_5, bias_10, bias_20, bias_60
CCI10, CCI15, CCI20, CCI88        ← 已有 cci_10, cci_15, cci_20, cci_88
ROC6, ROC12, ROC20, ROC60, ROC120 ← 已有 roc_6, roc_12, roc_20, roc_60, roc_120
TRIX5, TRIX10                      ← 已有 trix_5, trix_10
MASS                               ← 已有 mass
PSY                                ← 已有 psy
VR                                 ← 已有 vr
```

**量价类**:

```
VOL5, VOL10, VOL20, VOL60, VOL120, VOL240 ← 已有 vol_*
DAVOL5, DAVOL10, DAVOL20                  ← 已有 davol_*
VROC6, VROC12                             ← 已有 vroc_*
VSTD10, VSTD20                            ← 已有 vstd_*
VEMA5, VEMA10, VEMA12, VEMA26             ← 已有 vema_*
VOSC                                      ← 已有 vosc
TVMA6, TVMA20                             ← 已有 tvma_*
TVSTD6, TVSTD20                           ← 已有 tvstd_*
```

**实现策略**: 直接在 `_BATCH_COMPUTABLE_FACTORS` 中添加商业命名，在 batch 输出中同时写入两种命名的列（引用同一数据）。

```python
# 在 _compute_batch_factors 的结果中:
# 已有 vol_5 列 → 同时创建 VOL5 别名列
result["VOL5"] = result["vol_5"]
result["VOL10"] = result["vol_10"]
...
```

### 4.4 价格/动量类别名

```
Rank1M             ← rank_1m
Price1M            ← price_1m
Price3M            ← price_3m
Price1Y            ← price_1y
EMAC10, EMAC12, EMAC20, EMAC26, EMAC120 ← emac_* (已有，值一致)
MACDC                                   ← macdc (已有)
```

### 4.5 统计/风险类别名

```
Variance20, Variance60, Variance120 ← variance_* (已有)
Skewness20, Skewness60, Skewness120 ← skewness_* (已有)
Kurtosis20, Kurtosis60, Kurtosis120 ← kurtosis_* (已有)
sharpe_ratio_20, sharpe_ratio_60, sharpe_ratio_120 ← 已有
```

### 4.6 新增财报比率因子 (~30个)

这些因子需要财务报表数据。对于暂缺的数据源，先构造 Mock 数据接口。

#### 第一组: 可从我方现有数据源计算 (直接实现)

| 新因子名 | 公式 | 数据字段 | 数据源 |
|---|---|---|---|
| `operating_profit_to_operating_revenue` | 营业利润/营业总收入 | operating_profit, total_revenue | 利润表 |
| `operating_profit_to_total_profit` | 营业利润/利润总额 | operating_profit, total_profit | 利润表 |
| `total_operating_revenue_per_share` | 营业总收入/总股本 | total_revenue, total_shares | 利润表 |
| `total_operating_revenue_per_share_ttm` | 营业总收入TTM/总股本 | total_revenue, total_shares | 利润表 |
| `total_operating_cost_ttm` | 营业总成本TTM | operating_cost | 利润表 |
| `operating_cost_to_operating_revenue_ratio` | 营业成本/营业总收入 | operating_cost, total_revenue | 利润表 |
| `net_profit_to_total_operate_revenue_ttm` | 净利润TTM/营业总收入TTM | net_profit, total_revenue | 利润表 |
| `total_profit_to_cost_ratio` | 利润总额/营业总成本 | total_profit, operating_cost | 利润表 |
| `sales_to_price_ratio` | 营业收入TTM/总市值 | operating_revenue, market_cap | 利润表+估值 |
| `total_asset_growth_rate` | 总资产增长率 | total_assets | 资产负债表 |
| `operating_profit_growth_rate` | 营业利润增长率 | operating_profit | 利润表 |
| `sales_growth` | 营收增长率(如不同于revenue_growth) | operating_revenue | 利润表 |
| `average_share_turnover_quarterly` | turnover.rolling(60).mean() | turnover_rate | 日线 |
| `non_current_asset_ratio` | 非流动资产/总资产 | non_current_assets, total_assets | 资产负债表 |
| `sale_expense_to_operating_revenue` | 销售费用/营业总收入 | sale_expense, total_revenue | 利润表 |

#### 第二组: 需新数据字段 (先Mock)

| 新因子名 | 公式 | 关键数据 | Mock字段 |
|---|---|---|---|
| `long_debt_to_asset_ratio` | 长期负债/总资产 | long_term_debt, total_assets | non_current_liabilities |
| `long_debt_to_working_capital_ratio` | 长期负债/(流动资产-流动负债) | long_term_debt, current_assets, current_liabilities | 同上 |
| `super_quick_ratio` | (货币+交易金融)/流动负债 | cash_equivalents, trading_financial, current_liabilities | 资产负债表 |
| `cash_earnings_to_price_ratio` | 经营CF/总市值 | operating_cash_flow, market_cap | 现金流+估值 |
| `net_operate_cash_flow_to_total_liability` | 经营CF/总负债 | operating_cash_flow, total_liabilities | 现金流+负债 |
| `net_operate_cash_flow_to_total_current_liability` | 经营CF/流动负债 | operating_cash_flow, current_liabilities | 现金流+负债 |
| `net_operate_cash_flow_to_net_debt` | 经营CF/净债务 | operating_cash_flow, net_debt | 现金流+负债 |
| `net_operating_cash_flow_coverage` | 经营CF/总负债 | 同上 | 同上 |
| `raw_beta` | OLS β (252日) | close, market_index | 日线 |
| `maximum_margin` | max(ret, 20) | close | 日线 |
| `relative_strength` | 相对强度指数 | close, market_index | 日线 |
| `margin_stability` | 毛利率近N期标准差 | gross_income_ratio | 多年利润表 |
| `roe_ttm` | 净利润TTM/平均净资产 | net_profit, total_equity | 利润表+负债表 |
| `roa_ttm` | 净利润TTM/平均总资产 | net_profit, total_assets | 同上 |
| `roic_ttm` | (营业利润*(1-t))/(净债务+净资产) | operating_profit, net_debt, total_equity | 利润表+负债表 |
| `quick_ratio` | (流动资产-存货)/流动负债 | current_assets, inventory, current_liabilities | 资产负债表 |
| `inventory_turnover_rate` | 营业成本/平均存货 | operating_cost, inventory | 利润表+负债表 |
| `asset_turnover_ttm` | 营收TTM/平均总资产 | operating_revenue, total_assets | 同上 |
| `roe_ttm_8y` | ROE 8年均值 | roe_ttm (8年数据) | 需8年 |
| `roa_ttm_8y` | ROA 8年均值 | roa_ttm (8年数据) | 需8年 |

---

## 五、Mock 数据接口设计

### 5.1 设计原则

- 对暂缺数据源的因子，提供 Mock 接口使其能**跑通**计算逻辑
- Mock 数据**结构正确**（字段名、数据类型对齐），但值为随机/默认值
- 后续接入真实数据源时，**只换数据不换代码**
- 测试通过即可交付，后续可替换实现

### 5.2 Mock 财务数据接口

```python
# analysis_factors/mock_data/mock_financial.py

class MockFinancialDataSource:
    """Mock 财务数据源 — 后续替换为真实数据"""
    
    # 支持的方法签名与真实数据源一致
    def get_income_statement(self, symbol: str, start_date: str, end_date: str):
        """返回标准化的利润表 DataFrame"""
        
    def get_balance_sheet(self, symbol: str, start_date: str, end_date: str):
        """返回标准化的资产负债表 DataFrame"""
        
    def get_cash_flow(self, symbol: str, start_date: str, end_date: str):
        """返回标准化的现金流量表 DataFrame"""
    
    def get_valuation(self, symbol: str, start_date: str, end_date: str):
        """返回估值数据 DataFrame (market_cap, pe_ratio, pb_ratio 等)"""
```

### 5.3 Mock 数据字段

```python
# 利润表字段
INCOME_FIELDS = [
    "total_revenue", "operating_revenue", "operating_cost",
    "total_profit", "operating_profit", "net_profit",
    "net_profit_parent", "sale_expense", "admin_expense",
    "financial_expense", "interest_expense", "income_tax_expense",
    "asset_impairment_loss", "adjusted_net_profit",
    "total_shares", "eps",
]

# 资产负债表字段
BALANCE_FIELDS = [
    "total_assets", "total_liabilities", "total_equity",
    "current_assets", "current_liabilities",
    "non_current_assets", "non_current_liabilities",
    "inventory", "accounts_receivable", "accounts_payable",
    "cash_equivalents", "fixed_assets",
    "capital_reserve", "surplus_reserve", "undistributed_profit",
    "long_term_debt", "bonds_payable",
]

# 现金流字段
CASHFLOW_FIELDS = [
    "operating_cash_flow", "invest_cash_flow", "financing_cash_flow",
    "goods_sale_cash", "net_increase_cash",
]
```

### 5.4 注册到 DataSourceContext

```python
# 在 new_factors/__init__.py 中:
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_factors.mock_data.mock_financial import MockFinancialDataSource

# 如果真实数据源不可用，则注入 Mock
try:
    ds = DataSourceContext.get_data_source()
    if not hasattr(ds, 'get_income_statement'):
        DataSourceContext.set_data_source(MockFinancialDataSource())
except:
    DataSourceContext.set_data_source(MockFinancialDataSource())
```

---

## 六、已有因子计算范围修复

### 6.1 问题

~40 个已注册的 quality/financial 因子未出现在 parquet 输出中。

### 6.2 原因分析

1. `FactorComputer` 默认用 `get_dynamic_factors(exclude_categories={"intraday"})` 获取因子列表
2. quality/financial 类别的因子需要在 `compute_factors_batch` 中能访问到数据源
3. 数据源可能缺少所需字段

### 6.3 修复方案

**Step 1**: 确认 financial/quality 因子的 `compute_batch` 或 `compute` 方法在数据缺失时返回空 DataFrame 而非抛异常

**Step 2**: 对于缺少数据的因子，使用 Mock 数据使计算跑通

**Step 3**: 检查 FactorResult.merge 阶段是否正确合并了 individual 路径的结果

---

## 七、BIAS/ROC 系统性偏差修复

### 7.1 问题

同日同公式，BIAS 差 ~5%，ROC 差 ~3-5%。

### 7.2 排查方向

1. **复权方式**: 商业源可能用后复权，我方用前复权
2. **滚动窗口 min_periods**: 商业源可能 min_periods = window，我方 min_periods = 1
3. **启动值处理**: EMA 的初始值计算方式
4. **日期偏移**: 均线计算是否包含当天

### 7.3 验证方法

```python
# 用同一数据源(商业源 close) 重新计算 BIAS10
# 如果值一致 → 数据源不同
# 如果不一致 → 公式不同
```

---

## 八、Batch Compute 扩展

### 8.1 需要添加到 `_BATCH_COMPUTABLE_FACTORS` 的新因子

```python
# MAC 比值
"MAC5", "MAC10", "MAC20", "MAC60", "MAC120",

# ATR 原始
"ATR6_raw", "ATR14_raw",

# 商业名别名(引用已有计算)
"BIAS5", "BIAS10", "BIAS20", "BIAS60",
"CCI10", "CCI15", "CCI20", "CCI88",
"ROC6", "ROC12", "ROC20", "ROC60", "ROC120",
"VOL5", "VOL10", "VOL20", "VOL60", "VOL120", "VOL240",
"DAVOL5", "DAVOL10", "DAVOL20",
"VROC6", "VROC12",
"VSTD10", "VSTD20",
"VEMA5", "VEMA10", "VEMA12", "VEMA26",
"VOSC",
"TVMA6", "TVMA20",
"TVSTD6", "TVSTD20",
"TRIX5", "TRIX10",
"MASS", "PSY", "VR",

# 动量/统计
"Rank1M",
"Price1M", "Price3M", "Price1Y",
"Variance20", "Variance60", "Variance120",
"Skewness20", "Skewness60", "Skewness120",
"Kurtosis20", "Kurtosis60", "Kurtosis120",
"sharpe_ratio_20", "sharpe_ratio_60", "sharpe_ratio_120",

# 换手率
"average_share_turnover_quarterly",

# 新增风险
"raw_beta", "maximum_margin", "relative_strength",
```

### 8.2 Batch 输出同时写两套命名

```python
# 在 _compute_batch_factors 返回前:
_ALIAS_MAP = {
    "vol_5": "VOL5", "vol_10": "VOL10", "vol_20": "VOL20",
    "vol_60": "VOL60", "vol_120": "VOL120", "vol_240": "VOL240",
    "davol_5": "DAVOL5", "davol_10": "DAVOL10", "davol_20": "DAVOL20",
    "vroc_6": "VROC6", "vroc_12": "VROC12",
    "vstd_10": "VSTD10", "vstd_20": "VSTD20",
    "vema_5": "VEMA5", "vema_10": "VEMA10",
    "vema_12": "VEMA12", "vema_26": "VEMA26",
    "vosc": "VOSC",
    "tvma_6": "TVMA6", "tvma_20": "TVMA20",
    "tvstd_6": "TVSTD6", "tvstd_20": "TVSTD20",
    "trix_5": "TRIX5", "trix_10": "TRIX10",
    "mass": "MASS", "psy": "PSY", "vr": "VR",
    "rank_1m": "Rank1M",
    "price_1m": "Price1M", "price_3m": "Price3M", "price_1y": "Price1Y",
    "variance_20": "Variance20", "variance_60": "Variance60", "variance_120": "Variance120",
    "skewness_20": "Skewness20", "skewness_60": "Skewness60", "skewness_120": "Skewness120",
    "kurtosis_20": "Kurtosis20", "kurtosis_60": "Kurtosis60", "kurtosis_120": "Kurtosis120",
}

for old_name, new_name in _ALIAS_MAP.items():
    if old_name in result.columns:
        result[new_name] = result[old_name]
```

---

## 九、实施计划

### Phase 1: 基础设施 (Day 1-2)
- [x] 创建 `analysis_factors/new_factors/` 目录结构
- [x] 创建 `analysis_factors/mock_data/` Mock 接口
- [x] 创建 `analysis_factors/tests/` 测试框架

### Phase 2: 别名和 batch 扩展 (Day 2-3)
- [x] 扩展 `_BATCH_COMPUTABLE_FACTORS` 加入商业名
- [x] 在 `_compute_batch_factors` 添加别名输出
- [x] 添加 MAC5~MAC120 计算
- [x] 添加 ATR6_raw, ATR14_raw
- [x] 测试通过

### Phase 3: 财报因子实现 (Day 3-4)
- [x] 实现第一组财报比率 (~15个)
- [x] 实现第二组财报比率 (~15个, 已用真实数据)
- [x] 注册为 FactorRegistry 因子
- [x] financial_ratios_mock.py → financial_ratios_extra.py 重命名

### Phase 4: 验证闭环 (Day 4-5)
- [x] 同日期全量因子计算
- [x] 与商业源逐因子对比
- [x] BIAS/ROC 偏差根因定位
- [x] 输出最终验证报告

### Phase 5: 全面对比 (Day 5)
- [x] 市场指数数据确认可用 (000300.SH)
- [x] 财务比率用真实数据 (financial_ratios_extra.py)
- [x] Volume 因子 min_periods/ddof 逐项对比
- [x] 108个重叠因子全量对比 (36 MATCH / 41 DIFF / 31 NO_DATA)
- [x] 输出 Phase 5 综合对比报告

---

## 十、风险与注意事项

1. **重名处理**: 注册时 `FactorRegistry.register()` 会 warn 并覆盖同名。需先检查是否已有。
2. **性能**: Batch 中添加大量别名列会增加内存，但可接受。
3. **金融数据**: 财务数据已本地可用 (`data_cache/market_data/quarterly/financial_*/`), ✅ 非Mock
4. **不复权数据**: `price_no_fq` 需要不复权价格，这在当前数据管道中可能不支持。
5. **8年数据**: `roe_ttm_8y`、`roa_ttm_8y` 需要至少 8 年财报历史 → ⏭️ 跳过

### Phase 5 Volume 因子对比结论
| Factor | min_periods | ddof | 结论 |
|---|---|---|---|
| VOL5~VOL240 | 1 | - | ✅ 99% match (min_periods=1 影响可忽略) |
| DAVOL5~20 | 1 | - | ✅ 95-96% match |
| VSTD10/20 | 2 | 1 | ❌ NO_DATA (数据基数不同) |
| VROC6/12 | - | - | ⚠️ DIFF (数据基数不同) |
| VEMA5~26 | - | - | ❌ NO_DATA (数据基数不同) |
| TVMA6/20 | 1 | - | ✅ 99.8% match |
| TVSTD6/20 | 2 | 1 | ✅ 99.8% match |

---

## 十一、文件清单

| 文件 | 说明 | 状态 |
|---|---|---|
| `analysis_factors/DESIGN.md` | 本设计文档 | ✅ |
| `analysis_factors/factor_mapping.md` | 因子映射详情 | ✅ |
| `analysis_factors/factor_mapping.py` | 映射数据结构 | ✅ |
| `analysis_factors/new_factors/mac_ratio.py` | MAC比值因子 | ✅ |
| `analysis_factors/new_factors/atr_raw.py` | ATR原始值因子 | ✅ |
| `analysis_factors/new_factors/financial_ratios.py` | 财报比率因子(第一组, 真实数据) | ✅ |
| `analysis_factors/new_factors/financial_ratios_extra.py` | 财报比率因子(第二组, 真实数据) | ✅ |
| `analysis_factors/new_factors/risk_extra.py` | 风险补充因子 | ✅ |
| `analysis_factors/new_factors/batch_extension.py` | Batch扩展 (MAC/ATR/alias) | ✅ |
| `analysis_factors/new_factors/__init__.py` | 注册入口 | ✅ |
| `analysis_factors/mock_data/mock_financial.py` | Mock财务数据(仅测试用) | ✅ |
| `analysis_factors/commercial_aliases.py` | 商业名别名注册 | ✅ |
| `analysis_factors/verify_mapping.py` | 映射验证脚本 | ✅ |
| `analysis_factors/phase2_comparison_report.md` | Phase2对比报告 | ✅ |
| `analysis_factors/phase3_formula_verification.md` | Phase3公式验证报告 | ✅ |
| `analysis_factors/phase4_final_report.md` | Phase4最终验证报告 | ✅ |
| `analysis_factors/phase5_comprehensive_report.md` | Phase5全面对比报告 | ✅ |
| `analysis_factors/scripts/run_final_verification.py` | Phase4验证脚本 | ✅ |
| `analysis_factors/scripts/run_full_comparison.py` | Phase5全量对比脚本 | ✅ |
| `analysis_factors/tests/test_mac_ratio.py` | MAC比值测试 | ✅ |
| `analysis_factors/tests/test_atr_raw.py` | ATR原始值测试 | ✅ |
| `analysis_factors/tests/test_financial_ratios.py` | 财务比率测试 | ⚠️ 需真实财务数据 |
| `analysis_factors/tests/test_risk_extra.py` | 风险因子测试 | ⚠️ 需市场指数数据 |
| `analysis_factors/tests/test_integration.py` | 集成测试 | ⚠️ 依赖全量Pipeline |

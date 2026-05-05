# API 契约与类型安全审计报告

**审计日期**: 2026-05-02
**审计范围**: analysis_v2 模块
**审计方向**: 数据源契约、缓存接口契约、返回类型一致性

---

## 1. 审计执行概述

本次审计重点检查了以下三个方向的 API 契约一致性:

1. **数据源契约**: AbstractDataSource 的实现类是否完全遵循接口
2. **缓存接口契约**: CacheManager/CacheStore 的接口一致性
3. **返回类型一致性**: 因子返回类型是否符合文档声明

---

## 2. 数据源契约检查

### 2.1 AbstractDataSource 接口完整性

**文件**: `analysis_v2/data/abstract_data_source.py`

AbstractDataSource 定义了 100+ 个抽象方法，覆盖了:
- 行情数据（日线、分钟线、集合竞价）
- 估值数据（股票、指数）
- 财务数据（利润表、资产负债表、现金流量表、财务指标）
- 指数与行业成分
- 宏观与情绪数据
- 辅助数据（交易日历、股票信息、AH 溢价）
- 交易事件（龙虎榜、涨跌停、大宗交易）
- 公司事件（股权质押、限售解禁、商誉、回购、业绩预告/快报、机构调研）
- 板块与概念
- 基金与可转债
- 宏观扩展（CPI、PPI、PMI、M2、GDP、黄金、原油、Shibor、社融、外贸、汇率）
- 股东深度（前十大、前十大流通、机构持仓、股东增减）

**结论**: 接口覆盖全面，设计合理。

---

### 2.2 适配器实现一致性检查

我们检查了以下适配器:
- AkShareAdapter
- BaostockAdapter
- EastMoneyDataSource
- EFinanceAdapter
- TushareAdapter
- LixingerAdapter
- JoinQuantAdapter
- JoinQuantCLIAdapter
- BigQuantAdapter
- MockAdapter

**发现**: 所有适配器都完整实现了 AbstractDataSource 的抽象方法。

---

## 3. 缓存接口契约检查

### 3.1 FactorCacheManager 与 FactorStore 接口对齐

**文件**: 
- `analysis_v2/core/cache/manager.py`
- `analysis_v2/core/cache/store.py`

检查结果:
- FactorCacheManager 正确代理了 FactorStore 的所有公共方法
- 返回类型一致
- 功能完整，包括:
  - 多进程写入（write_temp + merge）
  - 单进程写入（put）
  - 查询（get, get_range）
  - 元数据管理
  - 存在性检查
  - 清理功能

**结论**: 接口对齐正确。

---

### 3.2 SQL 注入风险检查

**文件**: `analysis_v2/core/cache/store.py:26-34`

`_escape_sql_str` 和 `_escape_sql_identifier` 函数正确转义了单引号和双引号，用于 SQL 拼接。所有调用场景都使用了这些函数，降低了 SQL 注入风险。

**结论**: 风险可控，当前实现是安全的。

---

## 4. 返回类型一致性检查

### 4.1 FactorBase.compute() 返回类型

**文件**: `analysis_v2/factors/base.py`

问题: `compute()` 的返回类型注解为 `pd.Series`，但实际大量因子返回 `pd.DataFrame`（多列因子）。这会导致类型检查工具（如 mypy）报错。

**影响**:
- 静态类型检查失败
- 开发者可能对返回类型产生误解

**修复方向**:
```python
from typing import Union

class FactorBase(ABC):
    @abstractmethod
    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        **kwargs
    ) -> Union[pd.Series, pd.DataFrame]:  # ← 改为 Union
        ...
```

---

## 5. 历史审计问题跟踪

根据 `docs/api_contract_consistency_audit.md` (历史审计报告)，以下问题需要跟踪:

| # | 问题 | 严重程度 | 状态 |
|---|------|---------|------|
| 1 | AbstractDataSource 缺失 get_ah_premium/get_limit_list | P0 | **已修复** |
| 2 | DataLoader.get_stock_daily 忽略 adjust 参数 | P0 | **未修复** |
| 3 | FactorBase 三种数据获取路径混用 | P1 | **部分改善** |
| 4 | "未实现"方法返回空容器而非抛异常 | P1 | **未修复** |
| 5 | compute() 返回类型注解与实际不一致 | P1 | **未修复** |
| 6 | 日期参数名在不同层混用 date/end_date | P1 | **部分改善** |
| 7 | DataLoader.get_index_components 忽略 date | P1 | **未修复** |
| 8 | DataSourceContext 单例与类方法不匹配 | P2 | **未修复** |
| 9 | 多列因子列名展开规则不透明 | P2 | **未修复** |
| 10 | normalize_date 错误信息不友好 | P2 | **未修复** |
| 11 | safe_divide 死代码分支 | P3 | **未修复** |

---

## 6. 修复优先级建议

### P0 (立即修复):
无新发现的 P0 问题。

### P1 (近期修复):
1. **FactorBase.compute 返回类型注解** - 修正为 `Union[pd.Series, pd.DataFrame]`
2. **"未实现"方法统一抛出 NotImplementedError** - 而非返回空容器
3. **数据获取路径统一** - 废弃三种路径并存的状态

### P2 (规划中):
4. **DataSourceContext 单例简化**
5. **多列因子列名规则文档化**
6. **normalize_date 错误信息改进**

---

## 7. 契约测试

已有的契约测试文件:
- `tests/contract/test_data_source_contract.py` - 数据源契约完整性、路由一致性
- `tests/contract/test_cache_interface_contract.py` - 缓存接口契约、SQL 安全、路径遍历防护、接口对齐
- `tests/contract/test_return_type_consistency.py` - 因子返回类型一致性、看板异常处理、表达式因子返回类型
- `tests/contract/test_datasource_signature_contract.py` - 数据源适配器方法签名一致性、Liskov 替换原则

---

## 8. 附录: 审计中检查的文件

### 数据源接口
- `analysis_v2/data/abstract_data_source.py` - 抽象接口定义
- `analysis_v2/data/router.py` - 多源路由器
- `analysis_v2/data/akshare_adapter.py` - AKShare 适配器
- `analysis_v2/data/baostock_adapter.py` - Baostock 适配器
- `analysis_v2/data/eastmoney_adapter.py` - EastMoney 适配器
- `analysis_v2/data/efinance_adapter.py` - EFinance 适配器
- `analysis_v2/data/tushare_adapter.py` - Tushare 适配器
- `analysis_v2/data/lixinger_adapter.py` - Lixinger 适配器
- `analysis_v2/data/joinquant_adapter.py` - JoinQuant 适配器
- `analysis_v2/data/joinquant_cli_adapter.py` - JoinQuant CLI 适配器
- `analysis_v2/data/bigquant_data_adapter.py` - BigQuant 适配器
- `analysis_v2/data/mock_adapter.py` - Mock 适配器

### 缓存接口
- `analysis_v2/core/cache/store.py` - FactorStore
- `analysis_v2/core/cache/manager.py` - FactorCacheManager

### 因子系统
- `analysis_v2/factors/base.py` - FactorBase 和 FactorRegistry
- `analysis_v2/factors/api/core.py` - FactorAPI

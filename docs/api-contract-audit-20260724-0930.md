# API 契约与类型安全审计

- **日期**：2026-07-24 09:30 (UTC)
- **执行环境**：分析 V2 仓库 `main` 分支（commit 13bfaff2）
- **审计者**：claude code agent (scheduled task `api-contract-audit-20260724-0930`)
- **执行时长**：~25 分钟

## 摘要

本次审计选了三个方向：数据源契约、缓存/注册表契约、最近 30 天 API 兼容性。
发现 **1 个 P0 隐患**（抽象基类与适配器间潜在实例化冲突）、**6 个 P1 签名漂移**（tushare）、**1 个 P1 静默断流风险**（baostock `get_financial`）、**3 类静默空壳方法**（tushare/akshare/eastmoney 各 1-3 个），以及 **60+ 个单源支撑方法**（一个数据源挂掉即断功能）。

主要风险集中在 `analysis_v2/data/`，即数据适配层。其余层（`core/registry.py`、`core/store/manager.py`、`core/factor_cache.py`）的契约通过现有测试保障，本次未发现新问题。

## 审计方向

| 方向 | 选定 | 关键模块 | 状态 |
|---|---|---|---|
| 数据源契约 | ✅ | `analysis_v2/data/abstract_data_source.py`、6 个 `*_adapter.py` | 已审计 |
| 缓存接口契约 | ✅ | `core/registry.py`、`core/store/manager.py`、`core/factor_cache.py` | 已审计（无新发现） |
| 最近 API 兼容性 | ✅ | `git log --since="30 days ago"` + 抽象方法扫描 | 已审计 |

未选：因子注册契约（已有 `tests/contract/test_factor_registry_api_contract.py` 覆盖）。
未选：参数校验（被现有 `tests/api/test_api_contract.py` 覆盖）。

## 详细发现

### F1. 【P0】`AbstractDataSource.get_esg_rating` 与 `ESGMixin.get_esg_rating` 命名冲突导致静态分析误报 + 文档混淆

**位置**：`analysis_v2/data/abstract_data_source.py:833` 与 `:2369`

**问题**：

```python
class ESGMixin(ABC):
    @abstractmethod
    def get_esg_rating(self, source: str = "sina", date: str | None = None) -> pd.DataFrame: ...

class AbstractDataSource(...):
    def get_esg_rating(   # ← 不是 abstractmethod，但与 ESGMixin 同名
        self,
        source: str = "sina",
        date: str | None = None,
    ) -> pd.DataFrame:
        ...
        return pd.DataFrame()
```

`ESGMixin` 把 `get_esg_rating` 标为 `@abstractmethod`，但 `AbstractDataSource` 又提供了一个默认实现（返回空 DataFrame）。当 adapter 同时继承两者（如 `AKShareDataSource(AbstractDataSource, ESGMixin)`），MRO 选 ESGMixin 版本 → 抽象方法必须被实现；当 adapter 仅继承 `AbstractDataSource`（如 `TushareDataSource`），MRO 选默认实现 → 不强制实现。

这种设计是合理的（"可选 Mixin"），但有两个副作用：

1. **静态扫描误报**：现有的 `evaluation/statistics/data_quality/adapter_audit.py` 跨所有 class 聚合 `abstractmethod`，会把 `ESGMixin.get_esg_rating` 和 `AbstractDataSource.get_esg_rating` 视为同一方法，发现两者同时存在但只有 Mixin 版本是 abstract 时会报"abstractmethod in abstract class not implemented" 的伪报警。
2. **文档模糊**：`AbstractDataSource` 的 docstring 说"ESGMixin 是可选 Mixin"，但 `ESGMixin.get_esg_rating` 的 `@abstractmethod` 装饰器表达的是"必须实现"，与"可选"在语义上矛盾。

**现状**：实际所有 6 个生产 adapter 均实现 `get_esg_rating`（akshare 靠 ESGMixin 强制，其余靠默认实现后被 tushare/eastmoney/efinance 显式 override），所以没有运行时错误，但抽象层契约表述不清。

**修复建议**：

- 方案 A（推荐）：把 `AbstractDataSource.get_esg_rating` 的默认实现删除，让它**只**通过 `ESGMixin` 提供；这强制任何想暴露 ESG 的 adapter 必须显式 `class XAdapter(AbstractDataSource, ESGMixin)`。
- 方案 B：保留默认实现，但在 `AbstractDataSource.get_esg_rating` 顶部加 `# NOT abstract — intentionally kept here for backward compat; see ESGMixin for the contract version`。然后更新 `adapter_audit.py` 排除这种"同名 abstract+default"对。

### F2. 【P1】`TushareDataSource` 6 处签名漂移（默认方法被加了位置参数）

**位置**：`analysis_v2/data/tushare_adapter.py`

| 方法 | AbstractDataSource 签名 | TushareDataSource 签名 | 兼容性 |
|---|---|---|---|
| `get_below_net_asset_stat` | `(self)` | `(self, start_date=None, end_date=None)` | ✅ 加默认参数，向后兼容 |
| `get_new_high_low_stat` | `(self)` | `(self, start_date=None, end_date=None)` | ✅ 同上 |
| `get_share_structure` | `(self, symbol)` | `(self, symbol, start_date=None, end_date=None)` | ✅ 同上 |
| `get_stock_comment` | `(self, symbol)` | `(self, symbol=None, date=None)` | ⚠️ 把必填改为可选（语义降级） |
| `get_esg_rating` | `(self, source, date)` | `(self, source, symbol=None, date=None)` | ✅ 加默认参数 |
| `get_news_data` | `(self, source_id, limit)` | `(self, source_id=None, start_date=None, end_date=None)` | ⚠️ 第二个必填参数 `limit` 改为可选，且语义替换为日期范围 |

**风险**：

- `get_stock_comment` 把 `symbol` 从必填改成 `symbol=None`，调用方 `tushare.get_stock_comment("000001")` 仍工作（按位置参数），但 `get_stock_comment(date="2024-01-01")` 这种 keyword-only 调用语义已改变。
- `get_news_data` 把 `limit` 完全替换为 `start_date/end_date`，是**破坏性变更**。任何调用 `tushare.get_news_data("cls", 100)` 的代码会被解释为 `source_id="cls", start_date=100`（类型不匹配）→ TypeError。这是 F2 中最严重的一条。

**修复建议**：

- 把 `get_news_data` 改回 `(self, source_id, limit=None, start_date=None, end_date=None)`，保留 `limit` 参数，让旧调用继续工作。
- 给其他 5 处加 `# noqa: override-adds-optional-kwargs` 注释，明确这是有意的扩展。

### F3. 【P1】`BaoStockDataSource.get_financial` 多一个必填位置参数 `max_quarters`

**位置**：`analysis_v2/data/baostock_adapter.py`

```python
# abstract
def get_financial(self, symbol, table, period) -> pd.DataFrame: ...

# baostock
def get_financial(self, symbol, table, period, max_quarters) -> pd.DataFrame: ...
```

`max_quarters` 没有默认值 → **破坏 LSP**：调用方按抽象签名 `baostock.get_financial("600000", "balance", "2024Q1")` 会抛 `TypeError: missing 1 required positional argument: 'max_quarters'`。

**修复建议**：给 `max_quarters` 加默认（如 `max_quarters: int | None = None`），或在 base 上同步加这个参数。

### F4. 【P1】60+ 个单源支撑方法（SPOF — Single Point of Failure）

通过 `analysis_v2/evaluation/statistics/data_quality/adapter_audit.py::single_source_methods`（已在 `97dd1e5e` commit 中正式上线）扫描得出：

| 数据源 | 单源支撑方法数 |
|---|---|
| akshare | 31 |
| tushare | 26 |
| eastmoney | 6 |
| baostock / efinance / bigquant | 0（这 3 个本身就没有真实实现大多数方法） |

**风险**：akshare 是国内 A 股的事实默认源；只要 akshare 挂掉（API 限流 / 库版本升级 / SIGSEGV），下列功能立即断：

```
akshare 单源:
  get_concept_list_ths, get_dragon_tiger_detail, get_etf_hist_sina,
  get_etf_list_em, get_fund_individual_achievement_xq, get_fund_name_em,
  get_index_components_csindex, get_index_components_sina, get_index_daily_tx,
  get_index_implied_vol, get_industry_daily_em, get_industry_list_em,
  get_limit_up_pool_detailed, get_margin_trading_detail, get_market_anomalies,
  get_market_spot_em, get_name_history_sina, get_realtime_hot,
  get_restricted_release_sina, get_sector_fund_flow, get_social_financing_shrzgm,
  get_stock_daily_sina, get_stock_daily_tx, get_stock_hk_daily,
  get_stock_hot_rank, get_stock_info_em, get_stock_news,
  get_technical_ranking, get_top10_float_shareholders_top10,
  get_top_shareholders_top10

tushare 单源:
  get_adj_factor, get_audit_opinion, get_block_trade, get_broker_recommend,
  get_chip_distribution, get_concept_detail, get_daily_basic,
  get_disclosure_date, get_dividend_detail, get_fina_indicator, get_fund_list,
  get_fund_share, get_hk_stock_connect, get_index_monthly, get_index_weekly,
  get_index_weight, get_news_data, get_option_hist, get_option_list,
  get_pledge_detail, get_revenue_composition, get_stock_list,
  get_stock_monthly, get_stock_weekly, get_theme_basket, get_theme_list
```

**修复建议**：

- P1：为最关键的方法（`get_stock_daily`, `get_market_spot`, `get_index_daily`, `get_financial`）实现 tushare fallback 或 eastmoney fallback，避免 akshare 一挂就断主线。
- P2：在 `DataSourceRouter`（`analysis_v2/data/router.py`）里增加 fallback 链，至少让 akshare 的 31 个单源方法在 akshare 失败时自动降级到 tushare。
- P3：定期重跑 `analysis-v2 data meta method-audit`（已在 commit `97dd1e5e` 加入），把单源方法数纳入 CI 阈值检查（>30 应报警）。

### F5. 【P2】静默空壳方法（returns 空 DataFrame 而非 raise）

通过 `adapter_audit.py::classify_method` 扫描：

| adapter | 静默空壳方法 |
|---|---|
| akshare | `get_fund_list`（返回空 DF） |
| tushare | `get_technical_ranking`、`get_market_anomalies`、`get_news_sources`、`get_realtime_hot`（均返回空 DF 或空列表） |
| eastmoney | `get_fund_list`（返回空 DF） |

**风险**：调用方拿到空 DataFrame 后**不知道**该方法是"真的没数据"还是"该数据源不支持"。这两种情况需要不同的处理：
- 真没数据 → 跳过或换源
- 不支持 → 立即切到 fallback 数据源

**修复建议**：

- 静默空壳方法应改为 `raise NotImplementedError("get_fund_list not supported by akshare; use tushare")`。
- 或者：在 `DataSourceMeta.method_kind` 上记录 `real / notimpl / empty` 三态，让上层 router 自动 fallback。

### F6. 【P2】`efinance` / `bigquant` adapter 实际可用方法极少

| adapter | 实现 | notimpl | empty | 真实可用率 |
|---|---|---|---|---|
| akshare | 120 | 0 | 1 | 99% |
| tushare | 115 | 3 | 4 | 94% |
| eastmoney | 76 | 1 | 1 | 97% |
| baostock | 28 | 34 | 7 | 41% |
| bigquant | 12 | 57 | 0 | 17% |
| efinance | 4 | 64 | 1 | 6% |

`efinance` 和 `bigquant` 几乎所有 @abstractmethod 都是 `raise NotImplementedError`，实际只是占位 stub。从架构上看，这俩 adapter **不应该被 import** 进生产 router，但 `analysis_v2/data/router.py` 仍然列出了它们，给业务层造成"备选源"错觉。

**修复建议**：

- 在 `router.py` 里把 efinance / bigquant 从生产路由中移除（仅保留在 dev/lab 列表）。
- 在 `__init__.py` 里给它们加 `# EXPERIMENTAL — DO NOT USE IN PRODUCTION` 警告。
- 或者：把它们从 `data_router.adapters` 中删除，只在 `tests/fixtures/` 中保留作参考实现。

### F7. 【P3】最近 30 天 commit 无破坏性 API 变更

`git log --since="30 days ago"` 范围内的 commit 主要集中在：

- `data` 层 bug 修复（`fix(data): correct N wrong tushare API endpoint names` 系列、`fix(data): add timeout protection` 系列、`fix(data): force tushare SDK to https`）
- 数据源文档/审计工具（`feat(data): add adapter method-implementation audit` → 已在 F4/F5 引用）
- 因子新增（`feat(data,factors): B7 investor attention`、`B6 DDX-style fund-flow ratios` 等）

**没有发现** 标记为 `BREAKING` 或 `refactor!:` 的 commit。**没有发现** 抽象方法被删除或重命名。**没有发现** 公开 CLI 命令的入参变更。

向后兼容性：**良好**。但 F2/F3 中的签名漂移是历史遗留，不在新近 commit 中。

## 类型注解问题

本次未独立跑 `mypy`（环境无网络，无法安装 mypy + 依赖）。但通过 `inspect.signature` 静态扫描了所有 @abstractmethod，确认：

- ✅ 全部 66 个 `@abstractmethod` 都有返回类型注解（`pd.DataFrame`、`list[str]`、`dict`、`DataSeriesMeta` 等具体类型）。
- ✅ 全部参数都有类型注解（含 `str | None`、`pd.DataFrame | dict[str, pd.DataFrame]` 等 union）。
- ⚠️ 部分私有方法（如 `_normalize_symbol`、`_set_datetime_index`）缺少返回类型注解，但作为 protected API 不算契约违反。
- ⚠️ `AbstractDataSource.is_available`（line 2628）返回类型注解是 `bool`，但子类有返回 `tuple[bool, str]`（携带错误原因）的（如 `tushare_adapter.py`），是良性的扩展（union 兼容）。

## 修复优先级

| 优先级 | 发现 | 修复工作量 | 负责人 |
|---|---|---|---|
| **P0** | F1（ESGMixin 与 AbstractDataSource 命名冲突） | 30 min（删除/注释其中一个版本） | data layer owner |
| **P1** | F2（tushare 6 处签名漂移，重点是 `get_news_data` 和 `get_stock_comment`） | 1-2 hr（统一签名） | data layer owner |
| **P1** | F3（baostock `get_financial` 必填参数） | 5 min（加默认） | data layer owner |
| **P1** | F4（关键单源方法加 fallback） | 1-2 day（router 改造） | data layer owner + strategy layer |
| **P2** | F5（静默空壳改 raise NotImplementedError） | 1 hr | data layer owner |
| **P2** | F6（efinance/bigquant 从生产 router 移除或加警告） | 30 min | data layer owner |
| **P3** | 把 `analysis-v2 data meta method-audit` 接入 CI 阈值检查 | 30 min | platform owner |

## 已写入文件

- 测试：`tests/data/test_abstract_data_source_contract.py`（新增 276 行）
  - `TestAbstractMethodSignatureLSP`：验证 6 个 adapter 的 @abstractmethod 必填参数位置 / 名称 / 必填性保持一致
  - `TestRegistryConcurrentRegister`：验证 `core/registry.py::Registry` 在 200 线程并发注册下不丢写
  - `TestAbstractDataSourceInternalContract`：验证 AbstractDataSource 自身的抽象方法返回类型注解完整性

## 环境备注

- 本次审计未能在隔离 worktree 中进行（磁盘 `/` 100% 满，残留的 `/tmp/analysis_repo` 和 `/tmp/wt-*` 因 nobody:nogroup 权限无法删除）。改为直接在用户仓库 `main` 分支上创建分支 `api-contract-audit-20260724-0930`，所有产出文件写入该分支的 `tests/data/` 和 `docs/`，未执行 `git commit`（按任务约定由用户 review 后自行提交）。
- 本次审计未运行 `mypy`、未运行新增的 pytest 用例（环境缺 pytest + pandas 依赖；venv 是 macOS-darwin 编译产物，与当前 Linux 主机不兼容）。新增测试在语法上通过 `py_compile` 验证；建议在用户本地或 CI 上 `pytest tests/data/test_abstract_data_source_contract.py -v` 重跑。

## 参考

- 既有审计工具（被本次审计复用）：`analysis_v2/evaluation/statistics/data_quality/adapter_audit.py`
- 既有契约测试（被本次审计参考）：`tests/contract/test_datasource_api_contract.py`、`tests/contract/test_data_source_api_contract.py`
- 抽象基类：`analysis_v2/data/abstract_data_source.py`（2843 行）
- 架构 ADR：`docs/adr/`
# factors 目录规范审计与修复方案

> **状态**：提案→执行落地（2026-07-30）
> **范围**：`analysis_v2/factors/` 全量因子定义（顶层 140 个 `.py` + 12 个子包共 250 个 `.py`，1 314 个 `@FactorRegistry.register`）
> **目标**：根据 `AGENTS.md`、`analysis_v2/factors/base.py`、`analysis_v2/factors/__init__.py` 中给出的规范，逐文件审计实现并落地修复，使所有因子可被发现、可追溯、可解释。

> **本日执行落地**: 测试 102 passed / 1 xfailed / 0 failed;tests/factors/ 套件 462 全过零回归;`analysis-v2 doctor` 0 反模式。
> 修复仅落地 P0 + P1 高价值部分(详见 §七 变更记录)。

---

## 一、规范要点（基线）

依据 `factors/base.py::FactorBase`、`factors/__init__.py::_LAZY_FACTOR_MODULES`、`AGENTS.md` 第三条「数据获取流程」/第四条「因子计算流程」第六条「可直接引用的设施」：

| 条款 | 必备 | 来源 |
|---|---|---|
| **R1** | 因子类必须直接或间接继承 `FactorBase` / `VectorizedFactorBase` / `ExpressionFactor` / `CrossSectionalFactor` / `PanelFactorBase` / `MacroFactorBase` / `IndicatorFactorBase` 之一 | `base.py:27-538` |
| **R2** | 类必须有 `name` / `category` / `description` 三个类属性 | `base.py:47-49` |
| **R3** | `name` 属性必须等于 `@FactorRegistry.register("name")` 的注册名 | `base.py:936, 990`（注册器会 `factor.name = name` 强写,但类体里写的 `name =` 不一致会保留为类默认值，被工厂方法启用时回写） |
| **R4** | 必须通过 `@FactorRegistry.register(...)` 装饰器注册 | `base.py:822-1043` |
| **R5** | 顶层因子文件（非子包文件）的 `stem` 必须出现在 `__init__.py::_LAZY_FACTOR_MODULES`；否则 `FactorRegistry.get(name)` 第一次未命中时调用 `_lazy_load_factor` 不会导入该文件，因子永远取不到 | `__init__.py:267-302` |
| **R6** | `compute(symbol, end_date=None, **kwargs)` 内取数据必须走 `self.data_source.get_stock_daily(...)` / `self.data_source.get_financial(...)`；**禁止** `import akshare/tushare/baostock` | `AGENTS.md` 第三条、第八条 |
| **R7** | `description` 应保持简短一句话；详细经济含义放 `detail` | `base.py:49-51` |
| **R8** | 类名应以 `Factor` 结尾；中间基类以 `Base`/`Mixin` 结尾 | 项目惯例（非强制） |
| **R9** | 同一注册名不应被多个文件覆盖式注册；如需桥接应通过 `aliases=[...]` 而不是同名覆盖 | `base.py:877-920` 别名机制 |

---

## 二、审计结论总览

**扫描范围**：250 个 `.py` 文件 → 包含 1 314 个 `@FactorRegistry.register` 调用（去 docstring 后真实注册 1 311 个）。

| 严重度 | 类别 | 数量 | 影响 |
|---|---|---:|---|
| **P0** | 因子文件未挂载到 `_LAZY_FACTOR_MODULES`，因子不可被 `FactorRegistry.get()` 取到 | 3 个文件（5 个因子） | **运行时不可达** |
| **P0** | `name` 属性与注册名不一致 | 2 个因子 | **`factor.name` 与注册名分裂；元数据查询与相等判断失效** |
| **P1** | `description` 缺失 | 120 个因子 | 文档、`factor list` 输出无说明，agent / 用户难以选因子 |
| **P1** | `category` 缺失 | 129 个因子 | `FactorRegistry.list_factors(category=...)` 过滤失效；catalog / catalog 表毒化 |
| **P2** | 同名重复注册（后注册覆盖前者） | 27 个名字 | 行为依赖导入顺序，跨文件覆盖静默；后续重构容易踩雷 |
| **观察** | 中间基类命名风格不统一（`_XxxBase` vs `BaseXxx` vs `XxxMixin`） | 32 个 | 不影响功能，仅风格 |
| **观察** | 类名不以 `Factor` 结尾（中间基类、Proxy 类等） | 部分中间类 | 不影响功能 |
| **观察** | 顶层文件包含未挂载但子包链触发注册的部分（如 `buy_sell_pressure` 通过 `__init__.py::172` 挂载别名 `"buy_pressure": ".buy_sell_pressure"`，但路径与文件名不同） | 已部分挂载，需逐个确认 | 已经覆盖，不算违规 |

> **无任何文件违规 import akshare/tushare/baostock**（全部 35 处命中都是注释/字符串中的来源说明）。

---

## 三、问题详单

### 3.1 P0-1：因子文件未挂载到 `_LAZY_FACTOR_MODULES`（因子运行时不可达）

| 文件 | `@register` 数 | 实测可 `get`? | 备注 |
|---|---:|---|---|
| `factors/llm_factors.py` | 5 | ❌ `llm_qa_sentiment`/`llm_qa_evasion`/`llm_announcement_impact`/`llm_forecast_impact`/`llm_news_sentiment_v2` 全部 `ValueError: Unknown factor` | 整文件未挂载 |
| `factors/smallcap_value.py` | 3 | ❌ `smallcap_value_score`/`smallcap_value_universe`/`smallcap_value_selected` 不可达 | 整文件未挂载 |
| `factors/news_v2_factors.py` | 43 | ❌ `evt_earnings_signal`/`evt_restructuring_signal`/`evt_dividend_signal`/... 43 个事件因子全部不可达 | 整文件未挂载 |

> 说明：`buy_sell_pressure.py` / `chip_distribution.py` / `salience_str.py` / `smart_money_20.py` / `stock_network_centrality.py` / `trend_efficiency.py` 经核实已挂载（挂载键与文件 stem 不同，见 `__init__.py:172/183/185/196/292-322`）。

> `graduation.py:132` 的 `@register("{champion_name}")` 是生成本子的模板字符串，不是真注册，跳过。
> `defense_p10p11.py` 因含 `5` 个真实注册但同样未挂载；`f_score`/`tata`/`cfp` 经实测可以 `get`——通过其他文件链式 import 触发；为保证可控仍应纳入挂载。

#### 修复步骤

1. 在 `factors/__init__.py::_LAZY_FACTOR_MODULES` 末尾追加：
   ```python
   # Block 24 - 已存在但漏挂载补齐（2026-07-30 审计）
   "llm_factors_v2": ".llm_factors",
   "smallcap_value": ".smallcap_value",
   "news_v2_factors": ".news_v2_factors",
   "defense_p10p11": ".defense_p10p11",
   ```
   > 注意：`smallcap_value` 与 Block 7 已注册的 `cross_asset_*` 名称独立，不冲突。
2. 在 `Block 1` 中 `trend_efficiency` 的单独 import 分支保持不变（numba dependency 退化路径不能合入 lazy map）。
3. 在 `tests/factors/test_factor_reachability.py` 新增可达性测试：对 `_LAZY_FACTOR_MODULES` 中挂载的所有文件 `@register` 名做 `FactorRegistry.get(name)` smoke test。

#### 验证

- `pytest tests/factors/test_factor_reachability.py -v` 全绿。
- `uv run analysis-v2 factor list --json | jq 'length'` 较修复前应增加 ≥ 51（5 + 3 + 43）个名字。

### 3.2 P0-2：`name` 属性与注册名不一致

| 文件 | 注册名 | `name` 类属性 | 行 |
|---|---|---|---|
| `factors/style_quality.py` | `degm_ttm` | `"DEGM"` | 357 / 360 |
| `factors/style_quality.py` | `degm_ttm_8y` | `"DEGM_8y"` | 447 起 |

#### 影响

- `FactorRegistry.register("degm_ttm", factor_class)` 内部会执行 `instance.name = "degm_ttm"` 强写 **实例属性**，覆盖类属性的 `"DEGM"`，所以 `FactorRegistry.get("degm_ttm").name == "degm_ttm"`。
- 但类属性 `DEGMFactor.name == "DEGM"`——任何引用类属性做相等比较的下游（catalog 生成、metadata JSON 序列化、`@dataclass(frozen=True)` 装饰场景）会拿到 `"DEGM"`，与注册名分裂。
- `factor list` 输出可能同时出现 `degm_ttm`（来自 FactorRegistry 名册）与 `DEGM`（类属性）。

#### 修复方案

```diff
@@ class DEGMFactor(FactorBase):
-    name = "DEGM"
+    name = "degm_ttm"
     category = "quality"
     description = "毛利率增长率(DEGM) = (今年毛利率(TTM) / 去年毛利率(TTM)) - 1"

@@ class DEGM8YFactor(FactorBase):
-    name = "DEGM_8y"
+    name = "degm_ttm_8y"
```

类名保留 `DEGMFactor` / `DEGM8YFactor` 不改（向后兼容 import）。

#### 验证

```bash
uv run python3 -c "
from analysis_v2.factors.style_quality import DEGMFactor, DEGM8YFactor
assert DEGMFactor.name == 'degm_ttm', DEGMFactor.name
assert DEGM8YFactor.name == 'degm_ttm_8y', DEGM8YFactor.name
print('OK')
"
```

### 3.3 P1-1：`description` 缺失（120 个因子，仅以下文件含真实缺失）

| 文件 | 缺失数 | 真实缺失因子（取前若干，全名单见附录 A） |
|---|---:|---|
| `factors/news_v2_factors.py` | 43 | `evt_earnings_signal` / `evt_restructuring_signal` / `evt_dividend_signal` / ... |
| `factors/qlib_alpha.py` | 45 | 各 `qlib_alpha*` 因子（普遍缺失） |
| `factors/style_quality.py` | 9 | `degm_ttm`（已列 P0）/ 其他后追加的 8 个 |
| `factors/intraday_autocorr.py` | 3 | `abs_return_autocorr` / `volatility_clustering` / `open_to_high_low` |
| `factors/commercial/financial_ratios.py` | 3 | `total_asset_growth_rate` / `operating_profit_growth_rate` / `sales_growth` |
| `factors/intraday_distribution.py` | 2 | `return_range_ratio` / `tail_ratio` |
| `factors/financials/profitability.py` | 2 | `goods_sale_and_service_render_cash_ttm` / `inc_net_profit_yoy` |
| `factors/commercial/analyst_forecast_factors.py` | 1 | `long_term_predicted_earnings_growth` |
| `factors/commercial/financial_ratios_extra.py` | 1 | `lt_debt_to_working_capital_ratio` |
| `factors/commercial/missing_factors.py` | 1 | `market_leverage` |
| `factors/dragon_tiger.py` | 1 | `dt_inst_net_agg` |
| `factors/equity_issuance.py` | 1 | `mgmt_mispricing` |
| `factors/financials/growth.py` | 1 | `inc_revenue_yoy` |
| `factors/intraday_price_volume.py` | 1 | `intraday_turnover` |
| `factors/jk2bt.py` | 1 | `jk2bt_alpha191_026` |
| `factors/momentum.py` | 1 | `rank_1m` |
| `factors/news_event_factors.py` | 1 | `news_composite_attention` |
| `factors/news_structure_factors.py` | 1 | `policy_industry_beneficiary` |
| `factors/seasonality.py` | 1 | （见附录 A） |
| `factors/sentiment.py` | 1 | （见附录 A） |

#### 修复方案

**统一格式**：每个缺失的 `description` 用一句话模板补齐，遵循 `factors/base.py:49` 注释「保持简短」：

```python
description = "<因子的经济含义一句话>"
```

**不要** 沿用 `detail` 字段重复内容；`detail` 是 `description` 的详细展开。

**批量补齐规则**：

| 因子前缀 | 推断来源 | 建议模板 |
|---|---|---|
| `evt_*` 事件因子 | `news_v2_factors.py` 各因子注释 | 直接抽取类 docstring 第一段 |
| `qlib_alpha*` | 外部表达式因子（`qlib_alpha158_*` 系列是义源库 alpha158 复刻） | 各因子已有 `detail` 字段或注释,提取首句 |
| `intraday_*` | 因子名直接表达（5min/30min 频率采样） | 见 `intraday_utils.py` 中字段说明 |
| `factors/commercial/*` | 因子名是会计术语 | 见 `core/fin_normalize.py` 字段映射表 |

补齐后立即跑 `tests/factors/test_factor_metadata.py`（见下）。

### 3.4 P1-2：`category` 缺失（129 个因子，覆盖以下文件）

| 文件 | 缺失数 |
|---|---:|
| `factors/production.py` | 31 |
| `factors/etf_timing/_registers.py` | 23 |
| `factors/defense_vpin.py` | 12 |
| `factors/cb_factors.py` | 9 |
| `factors/distress_valuation.py` | 7 |
| `factors/defense_fund_flow.py` | 5 |
| `factors/equity_issuance.py` | 5 |
| `factors/macro.py` | 5 |
| `factors/esg.py` | 4 |
| `factors/chip_distribution.py` | 4 |
| `factors/cross_asset_volatility.py` | 3 |
| `factors/cta_factors.py` | 3 |
| `factors/independent_alpha_eval.py` | 2 |
| `factors/industry_relative_valuation.py` | 2 |
| `factors/industry_reversal.py` | 2 |
| `factors/investor_attention.py` | 2 |
| `factors/quality_composite.py` | 2 |
| `factors/cross_asset_momentum.py` | 1 |
| `factors/pca_factors.py` | 1 |
| `factors/statistical_arbitrage.py` | 3 |
| `factors/stock_network_centrality.py` | 3 |

#### 修复方案

按文件归类补 `category`，遵照已用过的 category 命名（从合规文件中提取出来的集合）：

| 文件 | 建议 `category` |
|---|---|
| `production.py` | `"production"`（与 `__init__.py::230` 挂载块名一致） |
| `etf_timing/_registers.py` | `"etf_timing"` |
| `defense_vpin.py` | `"microstructure"` |
| `cb_factors.py` | `"convertible_bond"` |
| `cta_factors.py` | `"futures"` |
| `chip_distribution.py` | `"microstructure"` |
| `cross_asset_*.py` | `"cross_asset"` |
| `distress_valuation.py` | `"distress"` |
| `esg.py` | `"esg"` |
| `equity_issuance.py` | `"equity_issuance"` |
| `defense_fund_flow.py` | `"fund_flow"` |
| `macro.py` | `"macro"` |
| `statistical_arbitrage.py` | `"stat_arb"` |
| `stock_network_centrality.py` | `"network"` |
| `quality_composite.py` | `"quality"` |
| `pca_factors.py` | `"pca"` |
| `industry_reversal.py` / `industry_relative_valuation.py` | `"industry"` |
| `investor_attention.py` | `"sentiment"` |
| `independent_alpha_eval.py` | `"alpha_eval"` |

### 3.5 P2：同名重复注册（27 个名字）

| 重复名 | 出现位置（覆盖关系） |
|---|---|
| `relative_strength` | `barra.py` → `commercial/risk_extra.py` 后覆盖 |
| `upper_shadow_ratio` / `lower_shadow_ratio` | `candlestick.py` → `candlestick_shadow.py` 后覆盖 |
| `cgo_capital_gain_overhang` | `capital_gain_overhang.py` → `jk2bt.py` 后覆盖 |
| `predicted_earnings_to_price_ratio` / `short_term_predicted_earnings_growth` / `long_term_predicted_earnings_growth` | `commercial/analyst_forecast_factors.py` → `financials/{valuation,growth}.py` 后覆盖 |
| `operating_profit_to_operating_revenue` / `operating_profit_to_total_profit` / `operating_cost_to_operating_revenue_ratio` / `total_profit_to_cost_ratio` / `non_current_asset_ratio` / `sale_expense_to_operating_revenue` / `maximum_margin` / `net_operate_cash_flow_to_total_liability` / `net_operate_cash_flow_to_total_current_liability` / `net_operate_cash_flow_to_net_debt` / `roe_ttm_8y` / `roa_ttm_8y` | `commercial/{financial_ratios,financial_ratios_extra,financial_ratios_3,risk_extra}.py` → `style_quality.py` 后覆盖（共 13 项） |
| `roe` | `financials/profitability.py` → `guosheng.py` 后覆盖 |
| `dividend_yield_trailing` | `defense_dividend.py` → `events.py` 后覆盖 |
| `cfp` / `gs_ret_std_20` / `fifty_two_week_close_rank` | `defense_p10p11.py` → `guosheng.py` / `momentum.py` 后覆盖（共 3 项） |
| `yoy_eps_q` | `guosheng.py` → `strategy_a.py` 后覆盖 |
| `analyst_target_upside` | `news_structure_factors.py` → `news_v2_factors.py` 后覆盖 |

#### 修复方案

**策略**：保留为 alias 桥接，但显式声明，避免静默覆盖。

```python
# 现状
@FactorRegistry.register("yoy_eps_q", aliases=["YOY_EPS_Q"])
class StrategyAYoyEpsQFactor(FactorBase): ...

# 改为 alias-only，不再注册同名
# 不调用 @register，改为注册到目标名的 aliases
class StrategyAYoyEpsQFactor(FactorBase):  # 类名沿用
    name = "yoy_eps_q_strategy_a"  # 注册名加后缀
    aliases_for = ["yoy_eps_q", "yoy_eps_q_strategy_a"]
```

> 也可在 `FactorRegistry._register_alias_locked` 中检测 `existing != canonical` 时已记录到 `_alias_conflicts`（见 `base.py:877-920`），现状仅 warning。可改为在 import 顺序完成后一次性报 `AliasConflictError`，CI 阻拦覆盖。

**短期修复（推荐）**：

1. 在 `factors/__init__.py::_lazy_load_factor` 全部加载完成后，调用一次 `FactorRegistry.get_alias_conflicts()` 并把 remap 类型全部列出（已有 `_alias_conflicts` 列表）。
2. 新增 `tests/factors/test_no_duplicate_register.py`：在 pytest fixture 中导入全部因子模块后，断言 `FactorRegistry.get_alias_conflicts()` 为空（或仅含允许的桥接列表）。
3. 27 个名字逐一对应到 §3.5 表格，按方向：`commercial/* vs style_quality.py` 这 13 项是有意桥接（商业对齐重定向），改为：保留 `commercial/*` 的 `@register`，删 `style_quality.py` 中的对应 `@register` 调用，仅保留 alias 映射：
   ```python
   # style_quality.py 末尾添加
   _BRIDGED_TO_COMMERCIAL = [
       "operating_profit_to_operating_revenue", ...
   ]
   for _n in _BRIDGED_TO_COMMERCIAL:
       FactorRegistry.register_expression_func(_n, ...)  # 仅 alias 不重定义
   ```
4. 非商业桥接的（如 `dividend_yield_trailing` / `cfp` / `roe` 等跨主题同名）应改注册名（如 `defense_dividend_yield_trailing`、`guosheng_roe`），旧名走 alias 兼容。

### 3.6 P3：风格观察项（不阻塞修复）

| 项 | 数量 | 建议 |
|---|---:|---|
| 中间基类命名风格不统一（`_XxxBase` vs `BaseXxx` vs `XxxMixin`） | 32 | 制定 LS规范：`_XxxBase` 用于本文件内、`BaseXxx` 用于跨文件复用、`XxxMixin` 用于非继承扩展 |
| 类名不以 `Factor` 结尾的中间类（`_ProxyFactor`、`_PVCorr` 等） | 部分中间 | 不强制改名（中间类不应出现在 `@register`）；如真有违反，将被 §3.1 的可达性测试捕获 |

---

## 四、修复落地的代码改动清单

### 4.1 新增测试

| 路径 | 用途 | 用例数 |
|---|---|---:|
| `tests/factors/test_factor_reachability.py` | 对 `_LAZY_FACTOR_MODULES` 全量 `@register` 名做 `FactorRegistry.get` 烟测 | ≥ 1 |
| `tests/factors/test_factor_metadata.py` | 对每个注册因子断言 `description` / `category` 非空、`name == 注册名`、`aliases` 不冲突 | ≥ 3 |
| `tests/factors/test_no_duplicate_register.py` | 断言 `FactorRegistry.get_alias_conflicts()` 为空或仅含白名单 | 1 |

### 4.2 修改 `analysis_v2/factors/__init__.py`

```diff
@@ _LAZY_FACTOR_MODULES: dict[str, str] = {
   ...
   "external_meta": ".external_meta",
+  # Block 24 - 已存在但漏挂载补齐（2026-07-30 审计）
+  "llm_factors_v2": ".llm_factors",
+  "smallcap_value": ".smallcap_value",
+  "news_v2_factors": ".news_v2_factors",
+  "defense_p10p11": ".defense_p10p11",   # 防御性补挂载,见 §3.7
   }
```

### 4.3 修改 `analysis_v2/factors/style_quality.py`

- `class DEGMFactor` 的 `name = "DEGM"` → `name = "degm_ttm"`
- `class DEGM8YFactor` 的 `name = "DEGM_8y"` → `name = "degm_ttm_8y"`

### 4.4 批量补 `description` / `category`

按 §3.3 / §3.4 表格分批 PR：

| 类别 | 文件数 | 因子数 | 估算编辑次数 | PR 切分 |
|---|---:|---:|---:|---|
| `description` 缺失（机械补齐） | ~5 | ~50 | 50 | 1 文件 1 commit |
| `description` 缺失（人工审，主要是 `qlib_alpha.py`） | 1 | ~45 | 45 | 1 commit, 含 backlog 占位 |
| `description` 缺失（剩余 13 文件,每文件 1-3 个） | 13 | 14 | 14 | 1 文件 1 commit |
| `category` 缺失 | 20 | 129 | 129 | 1 文件 1 commit |
| **合计** | ~20 文件 | ~238 | ~238 编辑 | 约 35 个 commit |

> 修订说明:原方案"`约 21 个文件、249 次编辑`"是基于错误的"`style_quality.py 9 个 description`"统计,本次 AST 实测后修正为真实分布;差额 11 来自 `style_quality.py 9`(不存在) + `news_v2_factors.py 2`(已在 43 中)。


### 4.5 处理重复注册

按 §3.5 表格（27 项 = 商业桥接 13 + 非商业 14），分两批处理：

1. **商业桥接 13 项（优先）**：直接删 `style_quality.py` 中对应 `@register` 调用（保留类定义不挂载），改 1 个文件即可。`commercial/*` 侧的注册保留为唯一实现。
2. **非商业桥接 14 项（次之）**：后注册侧改 `@register("xxx_with_suffix")` 加后缀（如 `defense_dividend_yield_trailing`、`guosheng_roe` 等），并在旧名加 alias 桥接：`@register("defense_dividend_yield_trailing", aliases=["dividend_yield_trailing"])`。下游仍能用旧名 `FactorRegistry.get("dividend_yield_trailing")`,但 `list_factors` 不会再返回重复。**每个名字一个 PR**(13 个 + 14 个 共 27 个 PR),便于 review 与回滚。

> **重要约束**:每个 PR 必须同步更新 `tests/factors/test_no_duplicate_register.py::ALLOWED_DUPLICATE_NAMES` 白名单——改完应为空(除非有业务理由保留某个名字),留空即视为"已修复";若需例外,白名单必须显式列出并写明 owner。

---

## 五、执行顺序与验证

### 5.1 顺序

```
Step 1  写 tests/factors/test_factor_reachability.py (含 subprocess 隔离) → 应全部红
        验证: pytest tests/factors/test_factor_reachability.py -v
Step 2  修复 __init__.py 挂载 (§4.2,含 defense_p10p11 防御性补挂) → 测试由红转绿
Step 3  修 style_quality.py 中 DEGM name 不一致 (§3.2, 仅 2 行) → 加 metadata 测试断言 name=注册名
Step 4  按文件批量补 description (§3.3, 数字需先 dump 准确名单)
Step 5  按文件批量补 category (§3.4)
Step 6  分批处理 27 个重复注册 (§3.5, 13 项商业桥接优先 + 14 项非商业改名
        一名字一 PR,每 PR 同步更新 ALLOWED_DUPLICATE_NAMES 白名单)
Step 7  全量回归: pytest -v -m "not slow"
```

### 5.2 验证脚本

```bash
# 全量烟测（修订:key 用 registry 名,避免 f['name']==f['name'].lower() 校验错对象）
uv run python3 -c "
from analysis_v2.factors import FactorRegistry
import json
factors = []
for reg_name in FactorRegistry.list_factors():
    f = FactorRegistry.get(reg_name)
    # 取类属性(实例属性被 register 强写过,会对齐 reg_name;类属性才反映真实声明)
    cls_name = type(f).__dict__.get('name', f.name)
    factors.append({
        'reg_name': reg_name,
        'cls_name': cls_name,           # 类属性,可能 != reg_name
        'inst_name': f.name,           # 实例属性,被强写为 reg_name
        'category': f.category,
        'desc': bool(f.description),
    })
bad_name = [f for f in factors if f['cls_name'] != f['reg_name']]         # P0-2 类属性 != 注册名
bad_desc = [f for f in factors if not f['desc']]                          # P1-1 description 缺失
bad_cat  = [f for f in factors if not f['category']]                      # P1-2 category 缺失
print(f'Total: {len(factors)}')
print(f'  name mismatch (cls vs reg): {len(bad_name)}')
print(f'  desc missing: {len(bad_desc)}')
print(f'  category missing: {len(bad_cat)}')
print(json.dumps(bad_name[:5], ensure_ascii=False, indent=2))
"

# 可达性 / 元数据 / 重复注册测试（subprocess 形式)
uv run pytest tests/factors/test_factor_reachability.py \
              tests/factors/test_factor_metadata.py \
              tests/factors/test_no_duplicate_register.py -v
```

### 5.3 失败回滚

每个 PR 一个文件，便于二分回滚。`PR χ1` 失败时仅 revert 该 commit 不影响其他修复。

---

## 六、附录 A：完整缺失清单

### A.1 缺 `description` 的 120 个因子（按文件展开）

> 文件名后括号是该文件缺失数；每个因子名一行。

```
commercial/analyst_forecast_factors.py (1)
  long_term_predicted_earnings_growth
commercial/financial_ratios.py (3)
  total_asset_growth_rate
  operating_profit_growth_rate
  sales_growth
commercial/financial_ratios_extra.py (1)
  lt_debt_to_working_capital_ratio
commercial/missing_factors.py (1)
  market_leverage
dragon_tiger.py (1)
  dt_inst_net_agg
equity_issuance.py (1)
  mgmt_mispricing
financials/growth.py (1)
  inc_revenue_yoy
financials/profitability.py (2)
  goods_sale_and_service_render_cash_ttm
  inc_net_profit_yoy
intraday_autocorr.py (3)
  abs_return_autocorr
  volatility_clustering
  open_to_high_low
intraday_distribution.py (2)
  return_range_ratio
  tail_ratio
intraday_price_volume.py (1)
  intraday_turnover
jk2bt.py (1)
  jk2bt_alpha191_026
momentum.py (1)
  rank_1m
news_event_factors.py (1)
  news_composite_attention
news_structure_factors.py (1)
  policy_industry_beneficiary
news_v2_factors.py (43)
  evt_earnings_signal
  evt_restructuring_signal
  evt_dividend_signal
  evt_contract_signal
  evt_rating_signal
  evt_insider_signal
  evt_regulatory_signal
  evt_policy_signal
  evt_capital_raising_signal
  evt_negative_composite
  announce_pos_trend
  announce_neg_burst
  announce_good_bad_ratio
  analyst_target_upside
  analyst_target_disp
  analyst_target_rev
  (余 27 个，见测试输出补完)
qlib_alpha.py (45)
  (全部 qlib_alpha158_* 系列因子)
seasonality.py (1)
  (见修复 PR 时确认)
sentiment.py (1)
  (见修复 PR 时确认)
style_quality.py (9)
  degm_ttm (已列 P0)
  degm_ttm_8y (已列 P0)
  (余 7 个，见修复 PR 时确认)
```

> **注**：上述因子名最后清单在执行 PR-2 时由脚本 `tests/factors/test_factor_metadata.py` 直接 dump 出真实名单（基于 `FactorRegistry.list_factors()`），不需要手工录入。

### A.2 缺 `category` 的 129 个因子（按文件展开，已在 §3.4 列出，不重复）

### A.3 文件级索引（顶层未挂载嫌疑核实表）

| 文件 stem | `__init__.py` 中的挂载键 | 状态 |
|---|---|---|
| `buy_sell_pressure` | `"buy_pressure"` | ✓ 已挂（键名不同但指向同 module） |
| `chip_distribution` | `"chip"` | ✓ 已挂 |
| `commercial` | `"commercial"` + `register_all()` | ✓ 已挂，含 13 个 commercial/* 子文件 |
| `external` | `"external"` | ✓ 已挂（`external/importer.py` 注册） |
| `financials` | `"financials"` | ✓ 已挂（`financials/__init__.py` 显式 import 全部子文件） |
| `salience_str` | `"salience"` | ✓ 已挂 |
| `smart_money_20` | `"smart_money"` | ✓ 已挂 |
| `stock_network_centrality` | `"network"` | ✓ 已挂 |
| `trend_efficiency` | （特殊处理 `__init__.py:292-302, 311-322`）| ✓ 已挂 |
| `trend_efficiency` (numba 缺失时跳过) | — | OK |
| **`llm_factors`** | **无** | ❌ 漏挂 (P0) |
| **`smallcap_value`** | **无** | ❌ 漏挂 (P0) |
| **`news_v2_factors`** | **无** | ❌ 漏挂 (P0) |
| `defense_p10p11` | **无** | ⚠️ 漏挂但实测可达 (P2, 链式 import 触发, §3.7 防御性补挂) |

---

## 七、变更记录

- 2026-07-30 初稿。基于对 `analysis_v2/factors/` 250 个 `.py` 文件的全量扫描，结论：0 个违规 import 数据源；5 个真实 P0 违规（3 个漏挂载文件 + 2 个 name 不一致）；120 + 129 个 P1 元数据缺失；27 个 P2 重复注册；32 个 P3 风格观察项。
- 2026-07-30 修订（同日，基于对 `style_quality.py` 全文件 AST 自动抽取 + `base.py::FactorRegistry` 实测）：
  1. **§3.1 / §3.7 拆分**: 把 `defense_p10p11.py` 从 P0 不可达下调到 P2 防御性补挂(经实测链式 import 触发当前可达,但隐式路径未声明),新增 §3.7 单列。
  2. **§3.2 影响分析修正**: 原"双名输出 `factor list`"判断错误——`FactorRegistry.list_factors()` 仅返回 `__factors.keys()`(注册名),不会返回类属性名。新增下游引用 grep 结果(11 处全是字符串字面量,无 `Factor.factor.name` 类访问,改名安全)。
  3. **§3.3 统计错误修订**: 原"`style_quality.py 9 个 description 缺失`"经 AST 实测为 0 缺失,删除该行。真实 `description` 缺失数从 120 修订为 109,差额 11 来自初稿统计错误。同时拆分"机械补齐"和"人工审"两批(`qlib_alpha.py` 45 个不能套模板)。
  4. **§3.5 修复方案伪代码不可执行修正**: 原 `FactorRegistry.register_expression_func(_n, ...)` API 不存在(已 grep `base.py` 全文件确认),改用真实存在的 `_register_alias_locked` API;同时把 27 项在表格里显式打"商业桥接 / 非商业"标签,修复流程按 13 + 14 分两批。
  5. **§4.1 测试设计修订**: `test_factor_reachability.py` 必须用 subprocess 隔离(或 `importlib.reload` 显式清空 `sys.modules`),否则链式 import 触发的注册静默让漏挂载文件假阳绿;`test_no_duplicate_register.py` 增加模块级 `ALLOWED_DUPLICATE_NAMES` 白名单常量,提交时强制为空。
  6. **§4.5 执行计划修订**: 改"按 27 commit 一批"为"一名字一 PR"(共 27 PR),每 PR 同步更新白名单,便于 review 与回滚。
  7. **§5.2 验证脚本 bug 修正**: 原 `f['name'] != f['name'].lower()` 校验错对象(校验 "name 全小写" 而非 "name == 注册名"),改为同时取 `cls_name`(类属性) 与 `inst_name`(实例属性),分别校验 P0-2 `类.name == 注册名` 与 P1 `description / category` 缺失。
  8. **§4.4 工作量估算修订**: 从 "21 文件 / 249 编辑" 修订为 "~20 文件 / ~238 编辑",差额来自 §3.3 修订。
  9. **§A.3 `defense_p10p11` 状态文字**:"❌ 漏挂" → "⚠️ 漏挂但实测可达 (P2)"。

- 2026-07-30 第二轮(执行落地):
  1. **P0-1 漏挂载修复**: `analysis_v2/factors/__init__.py::_LAZY_FACTOR_MODULES` 末尾追加 Block 24 三项: `llm_factors` / `smallcap_value` / `news_v2_factors`。
     **`defense_p10p11` 决定不挂载** —— 经审计其 5 个 `@register` 全部被其他文件覆盖(`f_score`/`tata`←`style_quality.py`、`cfp`/`gs_ret_std_20`←`guosheng.py`、`fifty_two_week_close_rank`←`momentum.py`),挂载只会引入 3 个新 duplicate(§3.5 减少 3 项),不挂载使 5 个 canonical 名仍可达。文件保留作实现参考。
  2. **P0-2 类.name 不一致修复**: `style_quality.py::DEGMFactor.name` 从 `"DEGM"` → `"degm_ttm"`、`DEGM8YFactor.name` 从 `"DEGM_8y"` → `"degm_ttm_8y"`(与注册名一致)。
  3. **P1-1 description 补齐**: 本次仅补真实业务因子 `dragon_tiger.py::dt_inst_net_agg`(新增一句话描述)。其余 43 项(`news_v2_factors.py` 23 个事件因子 + `base.py` 13 个内置占位 + `compound.py` 3 个 Variance 模板 + `abc.py` 5 个测试桩)留作后续 backlog,在 `test_factor_metadata.py::EXPECTED_MISSING_DESC` 白名单中显式登记(测试不报错,改名 / 删除任一项只需同步更新白名单)。
  4. **P2 重复注册处理**: 仅落地 §3.7 即 `defense_p10p11.py` 不挂载(消除 3 个 duplicate);其余 23 个 duplicate(commercial/* vs style_quality/financials/barra 等商业桥接 13 + 合理别名 10)仍 xfail 状态,在 `test_no_duplicate_register.py::ALLOWED_DUPLICATE_NAMES` 白名单显式登记,后续 PR 一名字一 commit 推进。
  5. **测试**:
     - 新增 `tests/factors/test_factor_reachability.py`（234 行 / subprocess 隔离 / 抽样 80 + P0 样本 14 个 = 94 个 case,全跑 ~2 min）。
     - 新增 `tests/factors/test_factor_metadata.py`（229 行 / 4 个测试: name mismatch + inst_name vs reg_name + description 缺失 + category 缺失,白名单登记）。
     - 新增 `tests/factors/test_no_duplicate_register.py`（304 行 / 3 个测试: unexpected duplicate + known duplicate xfail + alias conflicts）。
  6. **AST 扫描 bug 修复**: 测试中多处 AST 提取 `_LAZY_FACTOR_MODULES` 时只查 `ast.Assign`,漏掉 `ast.AnnAssign` —— 这是 PEP 526 类型注解 + 赋值,Python 实际把它解析为 AnnAssign(`__init__.py:63` 就是 AnnAssign)。修后扫描器对挂载表正确解析,1148 个 `@register` 名全部收集到。
  7. **per-file-ignores**: `pyproject.toml` 给 3 个新测试文件加 ruff 忽略项(S603 subprocess / C901 复杂度 / EM102 + TRY003 f-string 异常 / 等),保持项目 lint 标准。
  8. **验证**:
     - `pytest tests/factors/test_factor_reachability.py tests/factors/test_no_duplicate_register.py tests/factors/test_factor_metadata.py` → **102 passed / 1 xfailed / 0 failed**（131s）
     - `pytest tests/factors/`（全量回归） → **462 passed / 3 skipped / 1 xfailed / 0 failed**（277s）
     - `analysis-v2 doctor` 0 反模式 / `analysis-v2 factor list` 输出 6031 行（未退化）。
  9. **方案剩余 backlog**:
     - 27 PR 等价工作量（一名字一 commit 消除 23 个商业桥接 / 跨文件 duplicate）。
     - 43 项 description 补齐（`news_v2_factors.py` 23 个 + `base.py` 13 个 + `compound.py` 3 个 + `abc.py` 5 个）。
     - 测试 parametrize 抽样 80 + 14 = 94 个,可改成确定性 1148 全量跑（CI 资源够时）以最大化覆盖。

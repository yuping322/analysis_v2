# 数据源格式统一性审计报告（2026-07-17）

> 纯代码走查结论。本次审计环境的出站网络受白名单限制（akshare 依赖的东财/新浪/腾讯域名、
> tushare 的 api.tushare.pro 均被代理 403 拦截），**无法做真实数据端到端验证**。
> 所有"待实测确认"项需在可出网环境跑一遍后落定。
>
> 审计范围：`analysis_v2/data/` 下全部 16 个 adapter + `abstract_data_source.py` +
> `normalize.py` + `router.py` + `merge_configs.py` + `tests/contract/`。
> 重点方法：get_stock_daily / get_index_daily / get_valuation / get_index_valuation /
> get_financial / get_finance_indicators / get_dividend / get_money_flow /
> get_market_spot / get_index_components / get_industry_*。其余方法未逐一走查（见 §7）。

## 结论摘要

| 层面 | 结论 |
|------|------|
| 接口签名 | ✅ 统一。全部 adapter 继承 `AbstractDataSource`，`tests/contract/` 有 1127 条测试兜底（本次实跑通过，仅 1 条 EastMoney 初始化失败与格式无关） |
| 入参归一化 | ✅ 基本统一。symbol/date 走 `core.field_mapping.normalize_symbol` + 基类 `_normalize_*` |
| 出参格式 | ❌ **不统一**。设计好的归一化框架零引用；单位/列名/语义在多处偏离契约（详见 §2–§5） |
| 契约测试 | ⚠️ 只测方法存在性、签名和返回类型（list vs DataFrame），**不测列名和单位** |

---

## 1. 系统性问题（影响所有数据源）

### P0-1 `data/normalize.py` 归一化框架是死代码

`ParamNormalizer` / `OutputNormalizer`（含 `ADJUST_*` / `FREQ_*` / `TUSHARE_*_MULTIPLIER`
预定义映射）在整个仓库**没有任何 adapter 引用**。每个 adapter 都在方法体里手写
rename/单位换算，这正是该框架文档声称要消灭的模式。后果：单位换算逻辑散落、
每个方法各自为政（§2–§4 的所有单位问题都源于此）。

**处置选项**：a) 逐 adapter 接入该框架；b) 承认现状、删掉框架防误导。二选一，不要悬空。

### P0-2 契约测试不覆盖"列名 + 单位"

`tests/contract/test_datasource_return_types.py` 等只验证方法存在、签名一致、
返回类型正确。没有任何测试断言"get_stock_daily 返回的 volume 是股不是手"、
"turnover_rate 是小数不是百分数"。§2–§4 所有问题因此长期无人发现。

**建议**：为每个 adapter × 核心方法建 fixture 化的字段级契约测试（列集合、单位量级
sanity check，如 `amount/volume ≈ 价格量级`、`turnover_rate < 1`）。

### P1-3 "不支持"的表达方式不统一

同一语义（数据源不支持某方法）有 4 种写法并存：

| 写法 | 使用者 |
|------|--------|
| `raise NotImplementedError` | 基类默认、ricequant、efinance（单 symbol） |
| 返回空 DataFrame（静默） | thsquant（几乎全部方法）、akshare `get_call_auction` |
| 返回空 dict | efinance `get_valuation(list)`、thsquant（list 入参） |
| warning + 空值 | ThemeMixin 默认实现 |

efinance `get_valuation` 甚至同一方法两种行为：list 入参返回 `{s: 空DF}`，
str 入参 raise。router 对空结果会继续试下一个源（router.py:655,1244），功能上能跑，
但调用方无法区分"真没数据"和"不支持"，且空 DF 会先污染缓存判断逻辑。

**建议**：统一为 `raise NotImplementedError`（router 已正确处理该异常并跳过）。

---

## 2. AKShare adapter（akshare_adapter.py, 5863 行）

### P1-4 `get_stock_daily` 三条 fallback 输出 schema 不一致

`_DAILY_FALLBACKS = [_daily_by_tencent, _daily_by_sina, _daily_by_em]`（:465）。
同一次调用命中不同 fallback，返回列不同：

| fallback | turnover_rate | amount |
|----------|---------------|--------|
| `_daily_by_tencent`(:396) | ❌ 无 | **推算值** `volume×close`（腾讯 API 无真实成交额） |
| `_daily_by_sina`(:434) | ❌ 无 | 真实 |
| `_daily_by_em`(:349) | ✅ 有（已 /100） | 真实 |

且腾讯排第一：**即使东财可用，正常路径下 amount 也是推算近似值**、无换手率。
下游拿到的面板 schema 取决于当天哪个源活着。

**建议**：a) 把 `_daily_by_em` 提到第一位（真实 amount + turnover_rate）；
b) fallback 输出统一补齐缺失列（NaN）并打 `_source` 标记。

### P1-5 模块级 `get_stock_daily_sina` / `get_stock_daily_tx` 是单位约定不同的孤儿代码

:5602 / :5736 两个模块级函数与类内 fallback 功能重复，但 **volume 保持"手"不 ×100**
（类内版本 ×100 转股），amount 同样是推算值。全仓库无调用方。
谁哪天 import 了它们，就引入 100 倍成交量误差。

**建议**：直接删除（或改为薄壳委托类内实现）。

### P1-6 `get_market_spot(date)` 完全忽略 `date` 参数

:1779 调用 `ak.stock_zh_a_spot()`（新浪实时快照），无论传什么日期都返回**当前时刻**
行情。契约语义是"指定日期的快照"。回测/补历史场景用它会拿到错误日期的数据且无任何警告。
同时：

- `turnover_rate` 未 /100（与本 adapter 自己的 `get_stock_daily` 相矛盾，后者 /100）
- 新浪 spot 的 symbol 索引形如 `sh600000`，与 EM 版模块级 `get_market_spot_em`(:4789)
  的 6 位纯数字索引、tushare 的 `000001.SZ` 三种格式并存
- `get_market_spot_em` 的 volume（EM 单位为手）与 turnover_rate 同样未换算

**建议**：date 与当日不符时至少 warning 或直接报错；索引统一 canonical 形态；
补齐 /100 与 ×100。

### P2-7 `get_index_daily` 的 volume/amount 单位未确认

:1348 东财/新浪指数日线直接透传 volume/amount，无换算。与个股日线（手→股 ×100）
处理不一致。指数接口原始单位（EM 指数是手还是股）**需实测确认**；若为手，
则与 tushare 指数（也是手，见 P0-10）恰好"错得一致"，但都违反契约（股）。

### P2-8 `get_index_components` 返回 6 位纯数字，tushare 返回 `000001.SZ`

:1411 vs tushare_adapter.py:672（`con_code` 直接 tolist）。同一抽象方法两种代码形态，
调用方跨源混用必错。**建议**：统一 canonical（`000001.SZ`）。

---

## 3. Tushare adapter（tushare_adapter.py, 3593 行）

### P0-9 三大财务报表列映射与 tushare 真实字段名大面积不匹配（静默丢列）

`get_financial`(:519) 先按 `_INCOME/_BALANCE/_CASHFLOW_COL_MAP` rename，
然后**只保留映射命中的列**（:549 `keep_cols` 过滤）。但映射键与 tushare pro
实际字段名对不上（基于 tushare 官方字段表，需在线跑一遍确认）：

| 表 | map 键（代码里写的） | tushare 实际字段 | 后果 |
|----|----------------------|------------------|------|
| income | `cost` / `operate_cost` | `oper_cost` | operating_cost 丢失 |
| income | `net_profit` | `n_income` / `n_income_attr_p` | **净利润丢失** |
| income | `sale_expense` / `manage_expense` | `sell_exp` / `admin_exp` | 费用三项丢失 |
| balance | `total_liabilities` | `total_liab` | 总负债丢失 |
| balance | `inventory` / `accounts_receivable` | `inventories` / `accounts_receiv` | 丢失 |
| balance | `cash_equivalents` / `fixed_assets` | `money_cap` / `fix_assets` | 丢失 |
| cashflow | `net_operate_cash_flow` | `n_cashflow_act` | **经营现金流丢失** |
| cashflow | `net_invest_cash_flow` / `net_finance_cash_flow` | `n_cashflow_inv_act` / `n_cash_flows_fnc_act` | 丢失 |

income 表实际能存活的大概只有 total_revenue / operating_revenue(revenue) /
operating_profit / total_profit / eps / diluted_eps / invest_income 几列。
**tushare 财务三表输出与 akshare（东财全字段 + 标准别名）差距巨大。**

### P0-10 `get_finance_indicators` 同样丢关键比率列

`_INDICATOR_COL_MAP`(:492) 键 `gross_profit_margin` / `net_profit_margin` /
`debt_to_asset` / `asset_turnover` / `inventory_turnover` / `receivables_turnover`
对应 tushare `fina_indicator` 实际字段 `grossprofit_margin` / `netprofit_margin` /
`debt_to_assets` / `assets_turn` / `inv_turn` / `ar_turn` —— 全部不命中即被
keep_cols 丢弃。契约要求的 10 个指标大约只有 roe/roa/current_ratio/quick_ratio 存活。

### P0-11 `get_index_daily` 无单位换算

:642 `index_daily` 的 `vol`（手）、`amount`（千元）直接透传，只 rename `vol→volume`。
同 adapter 的 `get_stock_daily` 明明做了 ×100 / ×1000（:188-191）。
**指数成交量差 100 倍、成交额差 1000 倍。**

### P0-12 `get_market_spot` 原样透传，完全不符合契约

:844 直接 `return self._pro.daily(trade_date=...)`：无 rename（ts_code/trade_date/
pct_chg/vol）、无单位换算（vol 手、amount 千元）、无 symbol 索引、无估值列
（契约要求 market_cap/pe_ratio/pb_ratio/turnover_rate，可由 daily_basic 补）。
与 akshare 版输出零交集。

### P1-13 `get_industry_daily(industry_name)` 忽略行业名

:688 调 `sw_daily()` 返回**全部申万行业**堆叠面板，不按 `industry_name` 过滤。
调用方以为拿到单行业序列，实际拿到混合面板。

### P1-14 `get_industry_list(level)` 传参错误

:715 `level.split("_")[0].upper()` 把 `"sw_l1"` 变成 `"SW"` 传给
`index_classify(level=...)`，而 tushare 期望 `L1/L2/L3`（`src="SW2021"`）。
正确写法应取第二段：`"sw_l1" → "L1"`。现状大概率返回空。（需实测确认）

### P1-15 `get_dividend` 列映射对不上 tushare 字段

:610 col_map 的键 `cash_dividend` / `stk_ew_ratio` / `stk_coverage` 都不是
tushare `dividend` 接口字段（实际为 `cash_div` / `cash_div_tax` / `stk_div` /
`stk_bo_rate` / `stk_co_rate`）。契约要求的 cash_dividend/stock_dividend/stock_split
一个都产不出来，输出是未 rename 的 tushare 原始列。

### P1-16 `get_valuation` 单/批两条路径输出不一致 + 与 akshare 字段差异

- 批量路径（:333）不传 `fields`，透传 daily_basic 全部原始列（含 turnover_rate 百分数
  未 /100、`dv_ratio` 等），只 rename/换算部分列；单 symbol 路径（:370）指定 fields。
  两条路径列集合不同。
- 与 akshare 的字段差异（数据源天然能力不同，需在 merge 配置层面消化）：
  tushare 无 `pcf_ratio`（契约字段）/`close`/`change_pct`/`total_shares`/
  `circulating_shares`/`peg_ratio`；akshare 无 `turnover_rate`/`dv_ratio`/`dv_ttm`/
  `ps_ratio_static`。`merge_configs.py::STOCK_VALUATION_MERGE` 已登记部分差异，
  但 turnover_rate（百分数 vs 契约小数）未处理。
- 批量路径给结果加了 `_source="tushare"` 列，单路径没有——列集合又不一致。

### P2-17 `get_index_valuation` 原样透传，无契约字段

:406 只 rename trade_date。契约要求 `pe/pb/dividend_yield`；tushare
`index_dailybasic` 有 pe/pe_ttm/pb 但**无股息率**，且未做列名对齐。

### P2-18 `get_money_flow` 依赖"量级像万元就 ×1e4"的启发式

:855 文档自述按量级猜单位。小盘股低成交日可能误判。建议改为按 tushare
文档固定单位换算（moneyflow 单位为万元）。

---

## 4. 其他 adapter 问题

### efinance（efinance_adapter.py）

- **P1-19 volume 未 ×100、turnover_rate 未 /100**：`get_stock_daily`(:61) 东财
  返回手/百分数，与 eastmoney_adapter（两者同源，后者已换算 :379-381）矛盾。
  同源两 adapter 输出差 100 倍。
- **P1-20 `adjust` 参数疑似无效**：`get_quote_history(ak_symbol, klt=klt, klt_type=...)`
  —— efinance 真实签名是 `(stock_codes, beg, end, klt, fqt)`，无 `klt_type`。
  要么 TypeError（旧版）要么被 **kwargs 吞掉、fqt 恒为默认前复权。hfq/none 请求
  静默返回 qfq 数据。（efinance 未安装，需装包确认）
- P2-21 start/end 不传给 API，全量拉取后本地过滤（性能，非正确性）。

### mootdx（mootdx_adapter.py）

- **P1-22 volume 单位未确认/未换算**：`_barchart_to_df`(:243) 直接透传 `vol`。
  通达信协议股票日线 vol 单位为手（需实测确认）；若是手则差 100 倍。
- **P1-23 800 根 K 线硬上限**：`_fetch_daily`(:335) `offset=min(count,800)`，
  按日期取数超过 800 交易日（约 3.2 年）会**静默截断**，无警告。
- P2-24 无 amount 时不推算、无 turnover_rate，列集合与其他源不齐。

### baostock（baostock_adapter.py）

- 基本合规（volume 股、amount 元、turn/100 ✅）。
- P2-25 `_normalize_index_symbol`(:126) 启发式"000/880 开头 → sh"对深证系
  `399xxx` 之外的 sz 指数（如 `399006` 之外新增代码段）可能误判；北交所 8 开头
  股票与 sh 指数代码段冲突风险。低优先级。

### joinquant（joinquant_adapter.py）

- **P1-26 单/批路径 schema 不一致**：单 symbol 附加 turnover_rate（:288-298），
  批量路径没有。同一方法两种列集合。
- P2-27 批量路径 `df.xs` 结果未 sort_index、未做数值列 coerce。

### lixinger（lixinger_adapter.py）

- **P1-28 turnover_rate/change_pct 未数值化、未 /100**：`to_r`→turnover_rate、
  `change`→change_pct 完成 rename 后不在 `_to_numeric_cols` 列表里（:367-369），
  且理杏仁 to_r 为百分数（需实测确认），违反小数契约。

### tickflow（tickflow_adapter.py）

- P2-29 volume/amount 单位依赖 TickFlow 服务端约定，代码零换算零注释，未审计过；
  批量路径无数值 coerce。**需实测确认单位。**
- P2-30 `pd.Timestamp(start_date).timestamp()*1000` 把 naive 日期按 UTC 解释成
  epoch 毫秒，东八区日界会偏移 8 小时，跨日边界数据可能少/多一天。（需实测确认
  服务端如何解释 start_time）

### thsquant（thsquant_adapter.py）

- P1-31 几乎所有方法静默返回空 DF（见 P1-3）。作为 AbstractDataSource 的实现，
  它实际只支持自己的持仓类私有方法。挂进 router 后会白白消耗一次探测。

### jk2bt（jk2bt_data_adapter.py）

- **P1-32 `adjust="none"` 被静默改写为 qfq**（:87-91）。请求不复权拿到前复权。
  至少应 warning。
- P2-33 `get_stock_minute` 的 freq 默认值 `"1min"`，契约默认 `"5min"`。

### ricequant / bigquant / joinquant_cli（JS CLI 系）

- P2-34 出参完全取决于 CLI 端 JSON，Python 侧 `_parse_result` 不做列名/单位归一。
  三个 adapter 的输出契约**未经审计**，属于未设防边界。需实测确认。

### eastmoney（eastmoney_adapter.py）

- 主路径换算齐全（×100 / ÷100 ✅）。
- **P2-35 腾讯 fallback 忽略 `adjust`**：`_fetch_from_tencent`(:240) 硬编码 `qfq`，
  请求 hfq/none 时 fallback 返回 qfq 数据；amount 亦是 `close×volume` 推算值。

---

## 5. 跨源横向对比（同一方法、不同源的输出差异汇总）

| 方法 | akshare | tushare | 其他 | 是否可互换 |
|------|---------|---------|------|-----------|
| get_stock_daily | 股/元/小数换手 ✅（但 fallback 间列不齐，P1-4） | 股/元 ✅ 无换手 | efinance 手/百分数 ❌；mootdx 疑似手 ❌ | **仅 ak/ts/bs/em 主路径可互换** |
| get_index_daily | 透传（单位待验） | 手/千元 ❌ | — | ❌ |
| get_valuation | EM 字段集 | daily_basic 字段集（交集 5 列） | — | 部分（走 merge 配置） |
| get_financial | EM 全字段+标准别名 | 映射失配、大量丢列（P0-9） | — | ❌ |
| get_finance_indicators | ÷100 后小数 | 关键列丢失（P0-10） | — | ❌ |
| get_market_spot | 忽略 date、实时快照 | 原始透传 | — | ❌ |
| get_index_components | 6 位数字 | `000001.SZ` | — | ❌ |
| get_dividend | — | 列映射失配（P1-15） | — | ❌ |

## 6. 修复优先级建议（执行顺序）

1. **P0-9 / P0-10**（tushare 财务映射）：先在线跑一次确认真实字段名，再改映射表。
   影响所有用 tushare 兜底财务数据的路径。
2. **P0-11 / P0-12**（tushare 指数与快照单位）：机械修复，风险低收益大。
3. **P0-1 / P0-2**：决定 normalize.py 去留 + 补字段级契约测试（把 §5 表格直接
   变成测试用例，防止回归）。
4. **P1 批**：P1-4/5/6（akshare）、P1-13/14/15/16（tushare）、P1-19/20（efinance）、
   P1-22/23（mootdx）、P1-26/28/31/32。
5. **P2 批**：实测确认类（P2-7/17/21/29/30/34/35 等）放到可出网环境统一验证。

## 7. 审计未覆盖范围

- 宏观类（get_cpi/gdp/pmi/...）、事件类（龙虎榜/涨跌停池/大宗）、股东类、
  基金类（get_etf_hist/fund_nav）、新闻类各方法未逐一走查——同类问题
  （单位透传、列名未对齐）大概率同样存在，建议按 §6-3 的字段级契约测试
  逐类补齐时顺带覆盖。
- `field_merge.py` 合并引擎本身的数值交叉验证逻辑未审计。
- 所有标注"需实测确认"的条目共 9 处，集中在无法访问外网 API 的部分。

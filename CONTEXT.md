# 领域术语

> 本文件是领域术语表，不含实现细节。实现决策见 `docs/adr/`。

---

## 平台架构概念

### 组件（Component）
最小可组合策略单元。一个 Component 接收 Context、返回 DataFrame，通过 PipelineBuilder 拓扑排序执
行。

### 原语（Primitive）
纯函数式的数值计算单元，不依赖 Context。可被任何组件或脚本 import 使用（如 sma、ema、
rolling_mean）。

### 组件生命周期
三档分层：
- **CORE** — 正式组件，生产可靠，100% 测试覆盖。出错中断 pipeline。
- **EXPERIMENTAL** — 实验组件，经过测试但假设待验证。出错静默跳过。
- **PERIPHERY** — 外围组件，一次性使用，用完即删。不出错缓存。

### Context
不可变的执行上下文。组件之间只通过 `ctx.panel(name)` 通信，不允许直接 import 对方组件。

### PipelineBuilder
拓扑排序 DAG 执行器。管理依赖解析、生命周期过滤、每组件缓存。

### YAML 场景（Scenario）
组件编排的策略配置。YAML 文件定义 step 序列 + 依赖关系 + lifecycle filter。

### 适配器（Adapter）
包装旧有代码（v2/v3/v4）的 bridge 组件。不重写逻辑，只做接口转换。

---

## 因子与信号概念

### 因子（Factor）
截面排序用的数值特征。输入行情/基本面数据，输出每只股票的数值打分。

### 信号（Signal）
事件检测或条件判断。输出离散值（0/1/-1）表示买卖方向。可依赖因子或其他信号。

### Alpha 源
因子所属的学术分类体系，共 11 大类：小市值、价值、动量/反转、质量、低波、红利、可转债、龙头/情绪、
CTA/期货、套利、量价/资金流。

---

## 新闻数据

### 新闻源
当前覆盖中文财经新闻源：华尔街见闻、财联社、金十数据、格隆汇、雪球、东方财富（AKShare）。不扩展国
际新闻或社交媒体的新源。

### 数据管道策略
- 使用 AKShare + Tushare Pro 双源冗余获取新闻数据
- 即時觸發模式（signal pattern），不預先批量計算全部
- 歷史數據不回補，只保留當天及之後的數據

### 实体链接
从本地 stock_list（`stock_info` Parquet 表）自动生成全市场股票名称→代码映射，替换现有硬编码 ~300
只的词典。輔以少量高頻別名（如"茅台"→"貴州茅台"）。

### 情感评分
当前为规则词典方案（240 正向词 + 280 负向词 + 否定词处理）。通过 `SentimentScorer` 抽象接口封装，
后续可替换为 ML 或 LLM 方案。

### 信号
保留全部 18 个新闻信号。涉及的数据表均已注册 `CacheTable` 且有 fetcher handler。

---

## 已知问题

1. `get_stock_hot_rank` (AKShare): 硬编码 `symbol="SZ000665"`（湖北广电），疑似 bug
2. `get_policy_news` (AKShare): stub，仅 Tushare 有实现
3. `get_performance_forecast` (AKShare): 忽略 start_date/end_date 参数

## 策略模式（来自聚宽策略汇总报告 §十.6）

报告 `analysis_v2/ml/strategy_patterns_summary.md` (2200+ 行,基于 569 个社区策略的 10 路并行分析)
给出了针对本项目的具体改进点。完整分析见该文档。当前落地状态:

### 已落地（实际有，但报告列为缺口）

报告 §十.6 P1 列出的"5 个缺口因子"实际**已经在仓库里**,无需重建:

| 报告说的缺口 | 实际位置 |
|------------|---------|
| ARBR/BR 情绪指标 | `factors/sentiment.py:80` (`ARBRFactor`) |
| SGAI/MLEV 财务质量异常 | `factors/commercial/factor_mapping.py:1314/1320` |
| DSRI/LVGI 财务质量异常 | `factors/commercial/factor_mapping.py:2100+` |
| non_linear_size | `factors/commercial/factor_mapping.py:727-729` |
| 龙虎榜席位数据 | `signals/smart_money.py`（信号层） |
| 北向资金 | `factors/northbound.py`（4 个类, 行 47-244） |
| 集合竞价 | `core/schemas/daily.py:472` + `data/{bs,thsquant}_adapter.py` |

> 这部分应当视作"已完成"——后续如果发现某些因子未在 evaluation 看板曝光，再单独处理。

### 已落地（新增）

- `analysis_v2/ml/v2/rule_library/configs/value_dividend.yaml` —— 价值/红利模板（对应 §九 模板 5）
- `analysis_v2/ml/v2/rule_library/configs/multi_factor_fundamental.yaml` —— 多因子/基本面模板（对应 §九
  模板 4）
- 每个 YAML 含 3 条候选策略，基于 §七 量纲 + §三 方法4 多条件过滤公式组装。
- `analysis_v2/ml/v3/factors/event_features.py` —— 事件特征（12 个因子，LimitUp + 反包 + 集合竞价）:
  - 个股/涨停: `limit_up_flag` / `break_limit_up` / `one_word_board` / `consecutive_limit_up`
  - 市场/涨停: `market_limit_up_size` / `market_max_consecutive` / `market_promotion_rate`
  - 反包分歧 (报告 §11.3 共性条件链): `first_negative_divergence` / `shrink_divergence` /
    `reverse_bullish_confirm`
  - 集合竞价 (等数据接通): `auction_volume_ratio` / `auction_open_change` —— 当前 BaoStock/THSQuant
    适配器 `get_call_auction` 返回空，EastMoney/Tushare 有实现
  - 全部注册到 `FACTOR_REGISTRY.family="event"`，`compute_all(df, families=["event"])` 一键出全部 12
    列。
  - 涨跌停价规则: 优先用 df 中已有的 `high_limit` 列;否则用 `prev_close × (1 + 板块比率)` 推断（主板
    10%, 科创/创业 20%）。
  - Smoke test 13 项断言全过：`analysis_v2/ml/v3/factors/tests/test_event_features.py`
- `analysis_v2/ml/v3/rules/event_trading_rules.py` —— 事件规则层 (6 条 buy/sell 决策规则),与 v3/rules
  同 schema 但语义为 "触发\u003d应执行动作":
- `analysis_v2/ml/v3/factors/event_features.py` 末 3 子类 (报告 §11.3.3 / §11.3.4 / §11.6.3 /
  §11.6.4):
- `analysis_v2/ml/v3/rules/regime_gating_rules.py` —— 市场状态 → 风格乘数契约层 (报告 §二 / §2.1):
  - `compute_volatility_regime` / `compute_trend_regime` panel-native 内联 detector (per-instrument,
    无数据 leak)
  - `STYLE_MULTIPLIER_BY_REGIME` 6 regime × 8 style 常数表 (高波→防御/低波→进攻/上趋势→动量/下趋势→
    防御/震荡→反转/中性→不动)
  - `apply_regime_style_gate` 契约入口: 给定 regime 列 → v3/rules schema + mult_<style> 8 列
  - `compose_regime` 一站式: vol + trend 内联,优先级 trend > vol
  - 未知 regime 静默回退 neutral (pass_flag=1), 缺列降级 → pass_flag=0 + missing_cols
  - Smoke test 8 段断言全过: `analysis_v2/ml/v3/rules/tests/test_regime_gating_rules.py` (ruff clean)
- `analysis_v2/ml/v2/rule_library/schema.py` —— 新增 `GateCondition` dataclass + Strategy 字段
  `universe`/`gates`/`asset_pool` (报告 §八 模板 2/3):
  - universe: stock (默认), etf (ETF 池), limit_up_board (打板池)
  - gates: 策略激活门控条件列表 (AND: rsrs / regime_match / symbol_in_pool)
  - asset_pool: 固定可选标的列表
  - signature() + loader 全量解析
- `analysis_v2/ml/v2/rule_library/configs/etf_momentum_rotation.yaml` —— ETF 动量轮动模板 (2 策略):
  - RSRS 门控 + 动量评分排序 + 固定 ETF 池 4-5 只
- `analysis_v2/ml/v2/rule_library/configs/limit_up_board_quick.yaml` —— 打板/涨停短线模板 (2 策略):
  - regime_match 门控 + 竞价/换手/连板事件过滤 + 首板/分歧转一致
- `analysis_v2/ml/v3/rules/rsrs_gate_rules.py` —— RSRS 择时门控规则 (报告 ETF 模板 RSRS):
  - compute_rsrs: panel-native per-instrument rolling OLS(high~low) -> slope/r2/zscore/signal
  - apply_rsrs_gate: L1 规则 schema (pass_flag=1 only when direction=buy), 缺列降级
  - Smoke test 5 段断言 + ruff clean
  - `bottom_reversal_pattern` —— 底分型突破 (T-3 涨停 + T-2 十字星 + T-1 高开突破 7%)
  - `hammer_pattern` —— 锤型低开探底涨停 (含 8d/30d 涨停数过滤)
  - `northbound_bollinger_signal` —— 单周期布林带 (+1/-1/0, 默认 window=20, stdev=2)
  - `northbound_bollinger_composite` —— 4 周期共振 (252/150/80/20, BUY≥3 / SELL≥2 不对称阈值)
  - 全部 16 个 event 因子可由 `FACTOR_REGISTRY.compute_all(df, families=["event"])` 一键出
  - Smoke test 4 段断言全过: `analysis_v2/ml/v3/factors/tests/test_event_features.py` part_v3 (ruff
    clean)
  - sell 类: `tail_no_limitup` / `max_drawdown_stop` / `five_min_crash` / `auction_weak`
  - buy 类:  `limit_up_board_entry` / `break_limit_replay`
  - 输出 schema: `trade_date / instrument / pass_flag / reject_reason / rule_id / rule_level / action`
  - 事件规则 `pass_flag=1` \u003d 触发 (与 tradability 不同); `action` 列指示 buy/sell。
  - 缺列 graceful degradation: pass_flag=0, reject_reason="missing_cols {...}"\u3002
  - Smoke test 7 段断言全过: `analysis_v2/ml/v3/rules/tests/test_event_trading_rules.py` (ruff
    clean)。

### 待落地（按 P0/P1 优先级）

| 优先级 | 任务 | 当前状态 | 触动位置 |
|--------|------|---------|---------|
| P0 | 事件特征桥 `ml/v3/factors/event_features.py` | ✅ 12 因子已落地 (LimitUp 7 + 反包 3 + 集合竞价 2) | 涨停/连板/反包分歧已上线；剩 3 类: 底分型 / 锤型 / 北向布林带 |
| P0 | event_features 扩展：底分型 / 锤型 / 北向布林带 3 子类 | ✅ 已落地 (4 因子) | 报告 §11.3.3 / §11.3.4 / §11.6.3 / §11.6.4:
  bottom_reversal_pattern / hammer_pattern / northbound_bollinger_signal / northbound_bollinger_composite |
| P0 | 事件规则层 `ml/v3/rules/event_trading_rules.py` | ✅ 已落地 (6 规则) | 排板/尾盘未涨停卖/回撤止损/竞价走弱/5 分钟 K 暴跌 / 炸板回封; 缺列 graceful degradation 全过 |
| P1 | 市场门控层 `ml/v3/rules/regime_gating_rules.py` | ✅ 已落地 (panel-native detector + multiplier 契约) | compute_volatility_regime / compute_trend_regime / apply_regime_style_gate
  (RegimeCondition→style_multiplier); 6 regime × 8 style 全覆盖; L1 规则, 缺列降级 |
| P1 | 5 大策略模板补齐 | ✅ 已落地 (ETF + 打板 YAML 模板 + schema + RSRS) | schema.py 已扩 GateCondition/universe/gates/asset_pool; ETF (RSRS 门控+动量评分) + 打板
  (regime_match+事件过滤) 均已就绪; rsrs_gate_rules.py 新规则 |

### 报告里不建议照搬的部分

- **L0/L1/L2 14 道门级联**：来自 QuantGPT 引擎内部口径，与本项目 `v3/rules/` 的 L1/L2 软硬分级有重
  叠，对齐会造成命名冲突。
- **"5 大实战组合 40-50% 防御"仓位建议**：本项目做因子+回测，组合权重应留给上层用户，不要在因子库里
  耦合。
- **MACD/KDJ/RSI/BOLL/缠论**：已在 `indicators/` + `signals/patterns/` 覆盖，验证无断点即可，不需要
  新建模块。

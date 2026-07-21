# 策略模式落地状态（从 CONTEXT.md 迁出）

> 本文档原是 `CONTEXT.md` 的一节，因违反 glossary 与实现分离原则于 2026-07-16 迁出。
> 实现决策见 `docs/adr/`；进度台账见本文件。

---

## 已落地（实际有，但报告列为缺口）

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

## 已落地（新增）

- `analysis_v2/ml/v2/rule_library/configs/value_dividend.yaml` —— 价值/红利模板（对应 §九 模板 5）
- `analysis_v2/ml/v2/rule_library/configs/multi_factor_fundamental.yaml` —— 多因子/基本面模板（对应 §九 模板 4）
- 每个 YAML 含 3 条候选策略，基于 §七 量纲 + §三 方法4 多条件过滤公式组装。
- 事件因子（LimitUp + 反包 + 集合竞价）已落地于 `factors/defense_event.py` 与 `factors/events.py`：
  - 个股/涨停: `limit_up_flag` / `break_limit_up` / `one_word_board` / `consecutive_limit_up`
  - 市场/涨停: `market_limit_up_size` / `market_max_consecutive` / `market_promotion_rate`
  - 反包分歧 (报告 §11.3 共性条件链): `first_negative_divergence` / `shrink_divergence` / `reverse_bullish_confirm`
  - 集合竞价 (等数据接通): `auction_volume_ratio` / `auction_open_change`
  - 北向布林带: `bottom_reversal_pattern` / `hammer_pattern` / `northbound_bollinger_signal` / `northbound_bollinger_composite`
  - 注册到 `FACTOR_REGISTRY.family="event"`，`compute_all(df, families=["event"])` 一键出全部列
  - 涨跌停价规则: 优先用 df 中已有的 `high_limit` 列;否则用 `prev_close × (1 + 板块比率)` 推断（主板 10%, 科创/创业 20%）
- `analysis_v2/ml/v3/rules/event_trading_rules.py` —— 事件规则层 (6 条 buy/sell 决策规则),与 v3/rules 同 schema 但语义为 "触发=应执行动作":
  - sell 类: `tail_no_limitup` / `max_drawdown_stop` / `five_min_crash` / `auction_weak`
  - buy 类:  `limit_up_board_entry` / `break_limit_replay`
  - 输出 schema: `trade_date / instrument / pass_flag / reject_reason / rule_id / rule_level / action`
  - 事件规则 `pass_flag=1` = 触发 (与 tradability 不同); `action` 列指示 buy/sell
  - 缺列 graceful degradation: pass_flag=0, reject_reason="missing_cols {...}"
- `analysis_v2/ml/v3/rules/regime_gating_rules.py` —— 市场状态 → 风格乘数契约层 (报告 §二 / §2.1):
  - `compute_volatility_regime` / `compute_trend_regime` panel-native 内联 detector (per-instrument, 无数据 leak)
  - `STYLE_MULTIPLIER_BY_REGIME` 6 regime × 8 style 常数表 (高波→防御/低波→进攻/上趋势→动量/下趋势→防御/震荡→反转/中性→不动)
  - `apply_regime_style_gate` 契约入口: 给定 regime 列 → v3/rules schema + mult_<style> 8 列
  - `compose_regime` 一站式: vol + trend 内联, 优先级 trend > vol
  - 未知 regime 静默回退 neutral (pass_flag=1), 缺列降级 → pass_flag=0 + missing_cols
- `analysis_v2/ml/v2/rule_library/schema.py` —— 新增 `GateCondition` dataclass + Strategy 字段 `universe`/`gates`/`asset_pool` (报告 §八 模板 2/3):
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

## 待落地（按 P0/P1 优先级）

| 优先级 | 任务 | 状态 |
|--------|------|------|
| P0 | 事件特征桥（LimitUp 7 + 反包 3 + 集合竞价 2） | ✅ 已落地于 `factors/defense_event.py` 与 `factors/events.py` |
| P0 | 事件特征扩展：底分型 / 锤型 / 北向布林带 | ✅ 已落地 |
| P0 | 事件规则层 `ml/v3/rules/event_trading_rules.py` | ✅ 已落地 (6 规则) |
| P1 | 市场门控层 `ml/v3/rules/regime_gating_rules.py` | ✅ 已落地 (panel-native detector + multiplier 契约) |
| P1 | 5 大策略模板补齐（ETF + 打板 YAML 模板 + schema + RSRS） | ✅ 已落地 |

## 报告里不建议照搬的部分

- **L0/L1/L2 14 道门级联**：来自 QuantGPT 引擎内部口径，与本项目 `v3/rules/` 的 L1/L2 软硬分级有重叠，对齐会造成命名冲突。
- **"5 大实战组合 40-50% 防御"仓位建议**：本项目做因子+回测，组合权重应留给上层用户，不要在因子库里耦合。
- **MACD/KDJ/RSI/BOLL/缠论**：已在 `indicators/` + `signals/patterns/` 覆盖，验证无断点即可，不需要新建模块。

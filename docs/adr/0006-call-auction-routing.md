# ADR-0006: call_auction 路由归属

## 状态

2026-07-25 起草

## 背景

call_auction（集合竞价）数据归类为"事件驱动型按需实时拉"（见 AGENTS.md），
但同时 router 优先级配置为 `["eastmoney", "tushare"]`。

tushare adapter 实际有 `get_call_auction` 实现，而 eastmoney 是首选源。

## 决策

- call_auction 保持"按需实时拉"原则，不进 daily sync
- router 优先级 `["eastmoney", "tushare"]` 保留作 failover 路径
  - eastmoney 优先：覆盖较全
  - tushare 作为 fallback：防止 eastmoney 单点故障
- 不添加独立的 daily sync 调度

## 理由

1. call_auction 数据时效性高（T+0），低频使用，不适合每日同步缓存
2. eastmoney 数据质量已足够满足分析需求
3. tushare fallback 提供冗余保障

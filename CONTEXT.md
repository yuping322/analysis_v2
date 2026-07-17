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

> 进度台账与落地状态已迁至 `docs/research/strategy_patterns_status.md`。
> 已知问题清单迁至 `docs/known_issues.md`。
> 实现决策见 `docs/adr/`。

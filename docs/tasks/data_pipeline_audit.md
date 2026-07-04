# Task: 数据管线质量审查 (Data Pipeline Audit)

> **状态**: 活跃 | **类别**: 任务手册 | **更新**: 2026-07-04

## 触发条件

用户说以下任何一种：
- "检查/审查 数据层（datasource、fetcher、schema、存储）有没有 bug"
- "为什么补数据要写临时脚本，框架是不是有缺陷"
- "修复后复查一遍，找同类问题"

## 审查范围

按依赖顺序，只审数据管线（其他层出现同类模式时顺带记录）：

1. `analysis_v2/core/schemas/` — 表注册与元数据（schema、frequency、universe、storage_layer）
2. `analysis_v2/core/store/` — 写入、分区、normalize
3. `analysis_v2/data/*_adapter.py` — 各数据源适配器（重点 tushare/akshare/字段映射）
4. `analysis_v2/data_download/` — fetcher/downloader/plans/data_writer
5. `analysis_v2/cli_commands/data.py` — CLI 入口
6. `scripts/` 中残留的补数脚本 — 每个脚本 = 一个框架缺口的证据

**优先审最近改动的代码**（`git diff <上次审查基线>..HEAD -- <范围>`）：新修复的代码缺陷密度最高。

## 四类缺陷 checklist

### A. 逻辑错误（最高优先级）

- [ ] **参数静默丢弃**：lambda/包装函数收了参数不传下去（如 `lambda s, sd, ed: f(s, end_date=ed)` 把 `sd` 丢了）；函数形参被忽略、内部用常量替代
- [ ] **过滤条件与语义不符**：用 `frequency` 判断分区粒度、用 `"symbol" in schema` 判断"是股票表"、用文件名前缀判断表类型——检查每个过滤器筛出的表集合是否与意图一致（打印集合逐一核对）
- [ ] **集合合并取首个而非并集**：`for src in sources: if ok: return` 模式
- [ ] **静默截断**：`[:N]` 硬切列表、`head(N)`；确认 N 覆盖全集
- [ ] **异常吞掉后返回成功**：`except: pass` / `except: return 0` 导致上游把失败当"无数据"
- [ ] **skip/force 判定**：缓存命中判断是否用交易日历（而非 `bdate_range` 工作日）；单日模式与范围模式行为是否一致

### B. 架构

- [ ] **分层反向依赖**：`analysis_v2/` 包内 import `scripts/`；Layer N import Layer N+1（对照 CLAUDE.md 分层 + `tach.toml`）
- [ ] **同一知识多处硬编码**：universe 映射、字段映射、路径——应收敛到 schema/config 单点
- [ ] **语义字段复用**：一个字段同时表达两种含义（如 frequency 既是数据频率又是抓取节奏）
- [ ] **CLI 能力缺口**：scripts/ 里反复出现的操作是否已有 CLI 等价物；没有则列入迁移清单

### C. 数据格式

- [ ] **单位换算**：万元/元、百分比/小数——同一字段在不同 adapter 的倍率是否一致（对照 `data/*-field-mapping.md`）
- [ ] **日期类型**：写入前统一 date32；`YYYYMMDD` vs `YYYY-MM-DD` 转换点
- [ ] **symbol 规范化**：带/不带交易所后缀的转换是否都走 `normalize_symbol`/`_to_storage_symbol`；分区键与列值一致
- [ ] **哨兵值**：`__NULL__`、空串、NaN 在读回路径是否被还原/排除
- [ ] **schema 声明 vs 实际写入**：新增列是否注册进 CacheTable.schema；主键去重 `keep=` 方向是否正确

### D. 性能

- [ ] **per-symbol × per-date 双重循环**：数据源支持按 `trade_date` 整市场批量时必须走批量路径（估算 API 调用次数：symbols × dates vs dates）
- [ ] **单日补数拉全历史**：只传 `end_date` 不传 `start_date` 的调用
- [ ] **循环内 `pd.concat`/`read_parquet` 全量**：应收集后一次 concat；列裁剪（`columns=`）
- [ ] **`iterrows()`**：行数可能上千的路径改向量化
- [ ] **重复 IO**：同一 parquet/日历在循环内反复读取，应提升到循环外

## 验证与修复规则

1. 每个发现必须给出 `file:line`、**失败场景**（什么输入 → 什么错误结果）、修复方案；不确定的标 PLAUSIBLE 单独列出
2. 修复最小化：只改缺陷本身，不顺手重构
3. 修复后验证（按可用性降级）：`pytest tests/ -k <相关>` → `ruff check` + `python -m ast` 解析 → 手工推演调用链
4. 硬编码凭证（token/密码）一律替换为 `core/config.py` 常量或环境变量，并提醒轮换
5. 报告按 P0（会静默丢数/错数）> P1（浪费 API/性能）> P2（治理）排序

## 完成标准

- [ ] 四类 checklist 全部过一遍，每项要么有发现要么明确"已核对无问题"
- [ ] 所有 P0 修复并通过验证
- [ ] 残留 P1/P2 列入报告，注明不修的理由

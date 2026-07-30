# ADR-0011: 数据适配层与下载层的边界

**状态**: 已采纳
**日期**: 2026-07-16
**决策者**: @fengzhi

---

## 背景

仓库里同时存在两个兄弟目录：`analysis_v2/data/`（18+ 个数据源适配器）与
`analysis_v2/data_download/`（下载器、CLI、批量同步计划）。再加上 `core/config.py`
定义的路径常量（`MARKET_DATA_DIR` 等）和 `data_cache/market_data/daily/` parquet 直读路径
（AGENTS.md 自承 282 个脚本这么干），数据流入口有 3 条以上。事件类数据更复杂：
`data_download/plans.py` 的 `EVENT_PLAN` 与 `data/event_live.py::EventLive` 都能拉
龙虎榜、涨停池等表（`EventLive.list_event_tables()` 当前 12 张，含 `esg_rating`），
前者批量同步到 parquet，后者按需实时拉默认不落盘。

没有任何 ADR 说"新增数据走哪条路、谁是 canonical、谁是 fallback、事件数据双轨
何时并行不冲突"。新人新增数据源时只能靠目录名猜。

## 决策

- **`data/` = per-call 无状态适配层**。封装单数据源 fetch 与字段映射，对外接口由
  `AutoDataSource` 路由统一。不持有调度状态，不负责落盘。
- **`data_download/` = 有状态批量下载层**。按 `PLANS` 调度同步、写 parquet 至
  `data_cache/`。下载实现可调用 `data/` 适配器但不应反向。
- **事件类数据双轨合法但需明示**：默认走 `data/event_live.EventLive` 实时拉、
  不落本地缓存（260MB/天浪费太低频）；需要全量历史分析时走 `data sync event`
  批量同步到 parquet。**同表同日两边都拉过时，以 `write_cache=True` 那次落盘的
  版本为真理**；纯实时未写缓存的版本不视为持久化数据。
- **下游读取一律经 `FactorCache` 或 `data_cache/` parquet**。禁止业务代码直接
  `import akshare_adapter` 调 fetch —— 适配层的稳定接口是 `AutoDataSource`。

## 替代方案

| 方案 | 否决理由 |
|---|---|
| 合并 `data/` 与 `data_download/` 为一个目录 | 18 个 adapter 的字段映射与下载调度逻辑耦合，单元边界模糊 |
| 强制事件数据走批量同步 | 260MB/天事件层浪费，按需拉更划算 |
| 允许业务代码直 import adapter | 已有 282 个脚本这么干的反模式，逐步拦死而非放行 |

## 后果

- ✅ 新增数据源只在 `data/` 加 adapter（实现 `get_*` 接口 + 注册 `provider_registry`）
- ✅ 新增同步计划只在 `data_download/plans.py` 加 stage
- ✅ 重叠场景仲裁：事件数据 → `EventLive` 是默认；批量是显式 opt-in
- ⚠️ 同时需要"实时 + 落盘"时必须显式 `fetch_event(write_cache=True)`，
  不能心存"两边都拉过反正能用"的侥幸
- ⚠️ `scripts/` 下存量直读 parquet 的 282 个脚本不强制清理，但增量禁此路

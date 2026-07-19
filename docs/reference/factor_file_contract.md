# 因子文件契约

> **状态**: 活跃 | **类别**: 参考文档 | **创建**: 2026-07-17

本文档是 `data_cache/factors/` 目录的权威 schema 说明，供外部消费方（如 qsearch 项目的
`AnalysisCacheReader`）对齐读取逻辑，也是 `analysis-v2 data manifest` /
`analysis_v2.api.factor_manifest()` 输出的 schema 依据。实现均以
`analysis_v2/core/factor_cache.py::FactorCache` 为准——本文档描述其行为，行为变更以
代码为准，发现不一致以代码为准并回来修正本文档。

## 目录布局

```
data_cache/factors/
├── 2025/
│   ├── 2025-01-02/
│   │   ├── factors_batch1.parquet
│   │   └── factors_batch2.parquet
│   └── 2025-01-03/
│       └── factors_batch1.parquet
└── 2026/
    └── 2026-01-05/
        └── factors_all.parquet
```

- 顶层按**年份**分区（`<YYYY>/`），年份目录下是**日期**子目录（`<YYYY-MM-DD>/`）。
- 每个日期目录下可以有一个或多个 `factors_*.parquet` 文件（文件名前缀固定为
  `factors_`，后缀任意，例如按批次/来源拆分）。
- 同一日期目录下的多个文件在读取时按文件名排序后依次 outer-merge（`on=["date",
  "symbol"]`）；若两个文件都提供同一因子列，**先合并的文件优先**，后合并文件的
  重复列会被丢弃——这意味着同一因子名不应该在同一日期目录的多个文件里出现不同的值,
  写入方需要自己保证这一点（本层不做冲突检测）。

## Parquet 文件内 schema

| 列 | 类型 | 说明 |
|---|---|---|
| `date` | 可解析为 datetime 的类型 | 读取时统一 `pd.to_datetime` 转换；应与目录名一致 |
| `symbol` | string | 读取时统一 `.str.lower()`；写入方大小写不敏感 |
| `<factor_name>` | float（推荐） | 因子值列，列名即因子名；一个文件可以有多个因子列 |

`date`/`symbol` 是索引列，其余任意数量的列都被当作因子列。`FactorCache._build_panels`
把合并后的长表按因子名拆分为 `{factor_name: DataFrame(date × symbol)}` 的宽面板字典。

## 命名空间约定

- 基础因子（analysis_v2 自产）：无前缀，直接使用语义名（如 `pe_ratio`、`roe_ttm`）。
- 外部/回流因子（未来 qsearch 等外部项目产出、经证书审核后回流）：预留 `ext_` 前缀，
  避免与基础因子撞名。这条约定是为将来因子回流通道占位——回流通道本身（如何审核、
  由谁写入）不在本文档范围，属于后续策略层规范工作。

## As-of 纪律（前视偏差防护）

**因子值只允许使用截至该日期收盘时可得的数据计算**。具体要求：

1. 禁止用未来数据回填历史值（no restatement in place）。如果某个因子的计算方法后续
   修正，新方法必须写成新的因子名或新的版本目录，不能覆盖旧日期目录下已写入的值。
2. 财务类因子（依赖季报/年报）必须使用**披露日期**而非**报告期截止日期**作为可得性
   判断依据——`report_date <= trading_date` 是不够的，必须是
   `disclosure_date <= trading_date`。
3. 任何回测/评估读取某个 `T` 日的因子值，都应该能够复现"如果在 `T` 日当天运行整个
   计算流程，会得到完全相同的值"。

违反第 1/2 条是本仓库定义的**硬错误**（见 CLAUDE.md 项目原则），不是可以后续放宽的
建议。`analysis-v2 data manifest --pit-sample N` 提供抽样验证（委托
`evaluation/statistics/audit/pit_audit.py::run_pit_audit`，用未来相关性作为前视信号
的代理指标），但抽样通过不等于证明合规——它只能发现"未来相关性明显异常"这一类粗粒度
泄漏，不能替代计算逻辑本身的审查。

## Manifest（因子清单）

`analysis_v2.api.factor_manifest(start, end)` 对目录做 **schema-only 扫描**（只读
parquet 的列名，不加载任何行数据），返回：

```json
{
  "schema_version": "1.0",
  "generated_at": "2026-07-17T00:00:00+00:00",
  "factors": {
    "pe_ratio": {"first_date": "2025-01-02", "last_date": "2026-06-30", "n_dates": 488}
  },
  "n_factors": 214,
  "pit_check": {
    "status": "completed",
    "n_sampled": 5,
    "n_checked": 5,
    "n_passed": 5,
    "factors": { "...": "见 PITAuditResult.to_dict()" }
  }
}
```

`pit_check` 字段只在 CLI 调用时传了 `--pit-sample N`（N>0）才会出现；直接调用
`api.factor_manifest()` 不含此字段（该函数本身不做 PIT 审计，审计是
`analysis-v2 data manifest` CLI 命令的附加步骤，见
`cli_commands/data.py::_run_pit_sample_check`）。

获取方式：

```bash
# CLI，落盘到 data_cache/factors/manifest.json（默认路径）
analysis-v2 data manifest --start 2025-01-01 --end 2026-06-30

# CLI，附带 PIT 抽样审计
analysis-v2 data manifest --start 2025-01-01 --end 2026-06-30 --pit-sample 10

# 内存中直接调用（不落盘）
from analysis_v2.api import factor_manifest
manifest = factor_manifest("2025-01-01", "2026-06-30")
```

## 契约测试

`tests/api/test_factor_file_contract.py` 用一个固定的 5 因子 × 20 日 fixture 目录
（`tests/fixtures/factor_cache_sample/`）验证：`FactorCache` 能正确读出面板 → 
`factor_manifest()` 生成的 manifest 与 fixture 已知内容一致（roundtrip）。qsearch 侧
的 `AnalysisCacheReader` 应该用同一份 fixture 做等价验证，以确认双方对本文档描述的
schema 理解一致。

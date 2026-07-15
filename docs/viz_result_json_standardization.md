# 可视化标准化方案：`result.json` 统一 Schema + `viz from-run`

**状态**: 草案 | **日期**: 2026-07-15

---

## 1. 问题分析

### 1.1 `result.json` 无统一 schema

13 个 CLI 命令各自写死不同结构，`viz` 模块无法通用消费：

| 命令 | `result.json` 内容 | 结构类型 |
|---|---|---|
| `eval comprehensive` | `{ic: {...}, group_returns: [{...}], ic_decay: {...}}` | 汇总 dict |
| `backtest run` | `BacktestResult.to_dict()` — 含 equity/drawdown/trades | 嵌套 dict |
| `beta run` | `{sharpe, ann_ret, max_dd, calmar, ir, ...}` | 扁平 metrics |
| `etf backtest` | `{annual_return, sharpe_ratio, max_drawdown, ...}` | 扁平 metrics |
| `strategy compare` | `[{name, sharpe, ann_ret, ...}, ...]` | 列表 |
| `signal` | `{type, config, results: [{symbol, signals, ...}]}` | 嵌套 dict |
| `timing` | pipeline 内部格式 | 自定义 |
| `assess-run` | 市场评估多维度 dict | 嵌套 dict |
| `alpha-lab` | `MiningResult.to_dict()` | 嵌套 dict |

### 1.2 `eval comprehensive` 缺原始序列

当前 `result.json` 只存汇总统计量：

```json
{
  "ic": {"mean_ic": -0.076, "std_ic": 0.112, "ir": -0.681, ...},
  "group_returns": [
    {"group": 0, "mean": 0.0063, "cum_return": 67.25, ...},
    ...
  ],
  "ic_decay": {"1": {"ic_mean": 0.021, ...}, "2": {...}, ...}
}
```

但 `plot_ic_timeseries()` 需要**完整日度 IC 序列**（`pd.Series`，每日期一个 IC 值），`plot_quantile_returns()` 需要**浮点数列表**（`[Q1_cum, Q2_cum, ...]`），而不是 dict 列表。这些原始数据在评估时存在内存中，写 result.json 时被丢弃。

### 1.3 `viz chart --input` 无法消费 run 目录

当前 `viz chart` 只认 CSV/Parquet 文件，按硬编码规则解析：

- `.csv` → `pd.read_csv`，然后猜测列结构
- `.json` → 只认 `equity-curve` 模式（读 `equity_curve` + `equity_dates` 字段）
- `.parquet` → `pd.read_parquet`

对 `eval comprehensive` 的嵌套 `result.json` 完全无效。

### 1.4 `group_returns` 格式不匹配

`result.json` 存储：
```json
[{"group": 0, "mean": 0.0063, "std": 0.0143, "sharpe": 7.001, "cum_return": 67.25, ...}, ...]
```

`plot_quantile_returns()` 期望：
```python
group_returns=[0.067, 0.004, 0.001, 0.001, -0.001]  # 浮点数列表
```

---

## 2. 方案设计

分三步实施，每步独立可验证。

### Step A：定义 `EvalResult` 标准 dataclass

**位置**：`analysis_v2/core/types.py`（与现有 `BacktestResult`、`MiningResult` 并列）

```python
@dataclass
class EvalResult:
    """评估结果标准格式。

    评估命令（eval comprehensive 等）写，viz from-run 读。
    type 字段区分命令类型，viz 据此选择渲染策略。
    """

    type: str                              # "factor_eval" | "backtest" | "signal" | "market_assessment" | ...
    factor_name: str                       # 因子名
    start: str                             # YYYY-MM-DD
    end: str

    # ── IC 相关 ──
    ic_summary: dict[str, float] | None    # {mean_ic, std_ic, ir, t_stat, p_value, pos_pct, n_days}
    ic_series: list[tuple[str, float]] | None  # [(date_str, ic_value), ...] 供 plot_ic_timeseries

    # ── 分组收益 ──
    group_returns: list[float] | None      # [Q1_cum, Q2_cum, ..., QN_cum]
    group_labels: list[str] | None         # ["Q1", ..., "QN"]

    # ── IC 衰减 ──
    ic_decay: dict[str, float] | None      # {"1": 0.021, "2": 0.026, ...}  供 plot_ic_decay

    # ── 扩展 ──
    extra: dict[str, Any] | None = None    # 命令特有字段，不破坏标准结构

    def to_dict(self) -> dict[str, Any]:
        d = {"type": self.type, "factor_name": self.factor_name,
             "start": self.start, "end": self.end}
        if self.ic_summary is not None:
            d["ic_summary"] = self.ic_summary
        if self.ic_series is not None:
            d["ic_series"] = self.ic_series
        if self.group_returns is not None:
            d["group_returns"] = self.group_returns
        if self.group_labels is not None:
            d["group_labels"] = self.group_labels
        if self.ic_decay is not None:
            d["ic_decay"] = self.ic_decay
        if self.extra is not None:
            d["extra"] = self.extra
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EvalResult":
        return cls(
            type=d["type"],
            factor_name=d.get("factor_name", ""),
            start=d.get("start", ""),
            end=d.get("end", ""),
            ic_summary=d.get("ic_summary"),
            ic_series=d.get("ic_series"),
            group_returns=d.get("group_returns"),
            group_labels=d.get("group_labels"),
            ic_decay=d.get("ic_decay"),
            extra=d.get("extra"),
        )
```

**设计决策**：
- `ic_series` 存为 `list[tuple[str, float]]` 而非嵌套 JSON——避免 2000+ 天数据让 result.json 膨胀，同时保持人类可读
- `type` 字段是路由键：`viz from-run` 根据 type 决定用哪组 chart 函数
- 保存 `group_labels` 以便多 run 对比时标签对齐

### Step B：改造 `eval comprehensive` 写端

**文件**：`analysis_v2/cli_commands/evaluation.py` → `_load_and_run_comprehensive()`

**变更点**（改动 ~20 行）：

1. IC 汇总继续存 `result["ic_summary"]`（改 key 名 `ic` → `ic_summary` 以匹配 schema）
2. **新增**：保存 `ic_series` 为 `[(date_str, ic_val), ...]`
3. **新增**：从 `group_returns` DataFrame 提取 `cum_return` 列转为浮点数列表
4. 构造 `EvalResult` 并调用 `to_dict()` 写入 `result.json`
5. `_write_comprehensive_report()` 适配 key 名变更

**输出目录结构不变，但 `result.json` 内容变为**：

```json
{
  "type": "factor_eval",
  "factor_name": "prod_ret_amt_std",
  "start": "2025-01-01",
  "end": "2026-06-30",
  "ic_summary": {"mean_ic": -0.076, "std_ic": 0.112, "ir": -0.681, "t_stat": -2.87, "p_value": 0.004, "pos_pct": 0.42, "n_days": 356},
  "ic_series": [["2025-01-02", -0.032], ["2025-01-03", 0.018], ...],
  "group_returns": [67.251, 0.369, 0.140, 0.118, -0.100],
  "group_labels": ["Q1", "Q2", "Q3", "Q4", "Q5"],
  "ic_decay": {"1": 0.021, "2": 0.026, "3": 0.030, ...}
}
```

### Step C：新增 `viz from-run` 子命令

**文件**：`analysis_v2/cli_commands/viz.py`

**用法**：

```bash
# 单 run — 输出 IC 时序 + IC 衰减 + 分组收益 三图 HTML
analysis-v2 viz from-run data_cache/temp/evaluation/eval_comprehensive_20260715_153954_16c50e/

# 单 run — 指定输出路径
analysis-v2 viz from-run data_cache/temp/evaluation/eval_comprehensive_xxx/ -o report.html

# 多 run 对比 — IC 时序叠加 + metrics 对比网格
analysis-v2 viz from-run run1/ run2/ run3/ -o compare.html

# 仅出特定图表
analysis-v2 viz from-run run1/ --charts ic,decay
```

**实现逻辑**（~80 行）：

```
for each run_dir:
    1. 读 manifest.json → 确认 command 类型
    2. 读 result.json → EvalResult.from_dict()
    3. ic_series → pd.Series(date→float)
    4. 按 type 路由到 renderer

Renderer: factor_eval
    if 单 run:
        fig1 = plot_ic_timeseries(ic_series)
        fig2 = plot_ic_decay({int(k): v for k, v in ic_decay.items()})
        fig3 = plot_quantile_returns(group_returns, group_labels)
        → 合成单页 HTML（三图纵向排列）
    if 多 run:
        fig1 = 多因子 IC 时序叠加（同一坐标轴多条线）
        fig2 = plot_metrics_comparison({
            name1: {annual_return: ..., sharpe: ..., ...},
            name2: {...},
        })
        → 合成单页 HTML
```

**多 run 对比图的 IC 时序叠加**：不做新的 chart 函数，直接在 renderer 中用 plotly 叠加多条 `go.Scatter`。

**metrics 对比**：从 `group_returns` 反推近似的 annual_return/sharpe（基于分档 cum_return），或用 `extra` 扩展槽传递。

---

## 3. 影响范围

### 新增文件

| 文件 | 说明 |
|---|---|
| `docs/viz_result_json_standardization.md` | 本文档 |

### 修改文件

| 文件 | 改动量 | 说明 |
|---|---|---|
| `analysis_v2/core/types.py` | +50 行 | 新增 `EvalResult` dataclass |
| `analysis_v2/cli_commands/evaluation.py` | ~20 行 | `_load_and_run_comprehensive()` 补写 raw series + 用 EvalResult |
| `analysis_v2/cli_commands/viz.py` | ~80 行 | 新增 `from-run` 子命令 + handler |

### 不变

- 所有 `plot_*` chart 函数**签名不变**，下游代码零影响
- `eval comprehensive` 除 result.json 内容变化外，CLI 接口不变
- `manifest.json` / `report.md` 不变
- 现有 `viz chart` 子命令不变

---

## 4. 测试计划

### 单元测试

- `test_eval_result_roundtrip()` — `to_dict` → `from_dict` 往返一致性
- `test_eval_result_read_old_format()` — 兼容旧 result.json 的 fallback 逻辑
- `test_viz_from_run_single()` — 单 run 目录出三图 HTML
- `test_viz_from_run_multi()` — 三个 run 目录出对比 HTML

### 集成测试

- 用三个现有 run 目录验证 `viz from-run` 输出有效 HTML
- 验证新 `eval comprehensive` 输出的 result.json 能被 `viz from-run` 消费

---

## 5. 后续扩展

- **Phase 2**：`backtest run` 的 `result.json` 迁移到 `EvalResult(type="backtest")`，`viz from-run` 自动路由到回测图表组（equity curve + drawdown + monthly returns）
- **Phase 3**：`signal` / `beta` / `etf` 等命令逐步迁移
- **Phase 4**：`viz from-run` 支持 `--preset quick|full|email` 参数，复用 `presets.py` 的图表组定义

---

## 6. 假设

1. `eval comprehensive` 是当前唯一需要对接 `from-run` 的评估命令（其他命令后续迁移）
2. `ic_series` 存为 JSON 数组可行（~2000 天 × 每条两个值 → ~50KB），不拆 CSV 文件
3. 多 run 对比限定同 `type`（如都是 `factor_eval`）；跨类型对比暂不支持
4. 旧 `result.json`（无 `type` 字段）由 `from-run` 做 fallback 识别，读 `manifest.json` 的 `command` 字段推断类型

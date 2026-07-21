# Platform — ML 分数工厂的组件框架

> **定位（ADR-0009）**：platform 是 ml **分数工厂**内部的组件化框架，服务于
> 模型训练、打分与生命周期管理，**不是**主链（strategies/backtesting）的替代品。
> ml 与主链的唯一接口是文件契约（`ml/contract.py`：ScorePanel/Weights），不是
> import。历史上"吞并主链"的 ROADMAP 已废止（见 `ROADMAP.md` 顶部说明）。

## Philosophy

Compose ML/scoring logic from **testable, composable Components**.
Every piece of logic (factor, signal, risk check, report) is a Component.
Components are zero-dependency: they receive a Context and return a DataFrame.
The Platform handles composition, ordering, caching, and lifecycle management.

## Architecture

```
L5  Scenarios      YAML-defined strategy configs
L4  Pipeline       PipelineBuilder — topological execution DAG
L3  Components     Registered strategy blocks (factors, signals, risk, orders)
L2  Protocols      Component / Context / Order type contracts  
L1  Primitives     Pure-function building blocks
L0  Registry       ComponentRegistry singleton + caching
```

## Quick Start

```python
from analysis_v2.ml.platform import (
    Context, PipelineBuilder, ComponentBase, ComponentMeta,
    registry,
)
import pandas as pd

# 1. Define a component
class MySMA(ComponentBase):
    meta = ComponentMeta(name="my_sma", category="primitive", lifecycle="CORE")
    def __call__(self, ctx: Context) -> pd.DataFrame:
        close = ctx.panel("market_data")["close"]
        sma = close.groupby(level="instrument").rolling(20).mean()
        return pd.DataFrame({"sma": sma.values}, index=close.index)

# 2. Register it
registry.register(MySMA())

# 3. Build a pipeline
builder = PipelineBuilder()
builder.add("my_sma")

# 4. Create context with data
ctx = Context(panels={
    "market_data": (your_dataframe, PanelMeta(name="market_data", frequency="1d")),
})

# 5. Run
result = builder.run(ctx)
print(result.panel("my_sma"))
```

## 3-Tier Lifecycle

| Lifecycle | Error Handling | Cache | Test Requirement | Use Case |
|-----------|---------------|-------|------------------|----------|
| `CORE` | Raise `PipelineRunError` | ✅ Full cache | Full coverage | Production factors, signals |
| `EXPERIMENTAL` | Log warning, skip | ✅ Full cache | Full coverage | New hypotheses under validation |
| `PERIPHERY` | Silent skip | ❌ No cache | Full coverage, opt-in only | Reports, visualization, one-shot analysis |

Use `lifecycle_filter` to constrain execution:

```python
# Only run CORE components (skip EXPERIMENTAL and PERIPHERY)
result = builder.run(ctx, lifecycle_filter=Lifecycle.CORE)
```

## Component Dependencies

Components can declare dependencies in their metadata:

```python
class MySignal(ComponentBase):
    meta = ComponentMeta(
        name="signal",
        category="signal",
        lifecycle="CORE",
        depends_on=("my_sma",),  # declared dependency
    )
    def __call__(self, ctx: Context) -> pd.DataFrame:
        sma = ctx.panel("my_sma")
        ...
```

Or specify them at pipeline build time:

```python
builder.add("signal", depends_on=["my_sma"])
```

The pipeline sorts topologically via Kahn's algorithm, with lifecycle
priority (CORE > EXPERIMENTAL > PERIPHERY) for tie-breaking.

## Caching

- CORE and EXPERIMENTAL components are cached (keyed by component name + panel metadata).
- PERIPHERY components are never cached.
- Cache can be disabled globally: `builder.cache_enabled = False`.
- Clear cache: `builder.clear_cache()`.

## Directory Layout

```
analysis_v2/platform/
├── __init__.py              # Public API exports
├── README.md                # This file
├── protocols/               # Type contracts
│   ├── component.py         # ComponentBase, ComponentMeta, Lifecycle, @component
│   ├── context.py           # Context (immutable), PanelMeta, RegimeState
│   └── order.py             # Order, TargetPosition, Side
├── registry.py              # ComponentRegistry singleton
├── primitives/              # Pure-function building blocks
│   ├── returns.py           # pct_change, log_return, rolling_volatility
│   ├── rolling_stats.py     # rolling_mean/std/sum/min/max
│   ├── ma.py                # sma, ema, wma
│   └── percentile.py        # rolling_rank, rolling_zscore, cross_sectional_rank
├── pipeline/                # Pipeline execution
│   ├── __init__.py
│   └── builder.py           # PipelineBuilder, Step
└── adapters/                # Data source adapters
    ├── __init__.py
    └── parquet.py            # ParquetAdapter
```

## Testing

```bash
# Run all platform tests
pytest tests/platform/ -v

# Run specific file
pytest tests/platform/test_pipeline.py -v

# Run unique tests only
pytest tests/platform/ -v --no-header -q
```

All components follow the same test standard regardless of lifecycle:

| Aspect | Requirement |
|--------|-------------|
| Unit tests | Each component has at least 1 test |
| Error path | Tested (CORE raises, others skip) |
| Edge cases | Empty input, missing panels, etc. |

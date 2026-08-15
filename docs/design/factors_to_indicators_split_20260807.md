# factors → indicators 底层算子拆分调研（2026-08-07）

> 状态：调研完成，未改动任何代码。仅分析，供后续决策与执行参考。
> 目的：评估"把 `analysis_v2/factors/` 中的底层算子和无业务含义的基础库尽可能拆到 `analysis_v2/indicators/`"的改动成本与具体改动点。

## 一、结论摘要

- **总成本：单人多周（约 3~4 周人日），并行可压缩到 1~2 周**。
- 改动是**机械性的批量 import 修改 + 全量回归**，而非逻辑重写。
- 关键利好：`technical.py` / `momentum.py` / `volume.py` 等大型混合模块的**算子其实早已下沉到 `indicators` / `indicators.kernels`**，factors 里剩余的是因子类定义 + 注册，**本来就不该迁**——实际可拆存量比文件表面看起来小得多。
- 拆分对象分为三层：Tier 1 纯算子模块（可整体迁移）、Tier 2 计算基础设施（迁移可行但需决策）、Tier 3 混合/业务模块（不建议迁）。

## 二、架构现状

### 2.1 依赖方向（已确认）

- `indicators` **不依赖** `factors`（方向干净，单向分层成立）。目前被 27 个 factors 文件 + 1 个 scoring 文件引用。
- `factors` 内大量模块已经 `from ..indicators import` 或 `from analysis_v2.indicators.kernels.group_rolling import`，底层滚动算子（`rolling_sum/shift/rolling_rank/pct_change/rolling_mean`）已在 indicators 内。
- factors 模块间耦合以**相对导入**（`from .base import` / `from ._vectorize import`）为主，共约 651 条跨模块 import。

### 2.2 indicators 现状

`indicators/`（6 个文件）定位：**纯技术指标计算包**——只接收 DataFrame/Series，不负责数据获取，无外部依赖，纯函数。已含技术指标（ma/ema/rsi/macd/...）、talib 封装、gs_quant、qlib、kernels（rolling 族）。

## 三、候选拆分明细

### Tier 1 — 纯算子模块，可整体迁移（纯机械，不动逻辑）

| 模块 | 规模 | 因子注册 | 入边引用 | 成本 | 备注 |
|---|---|---|---|---|---|
| `_vectorize.py` | 6KB | 无 | **30** 文件 + 6 tests | 中 | 最高扇出公共算子（`get_or_create_ctx` / `vec_to_wide` / `panel_to_row_array`） |
| `cross_section_ops.py` | 5.7KB | 无 | 2 factors + **10 跨层**（ml/strategies）+ 6 tests | 中高 | 跨层引用最多的模块（`cross_zscore` / `negate` / `build_composite` / `safe_rank` 等） |
| `cross_sectional_transforms.py` | 12KB | 无 | 2 | 低 | `CROSS_SECTIONAL_REGISTRY` 变换注册表 |
| `pipeline.py` | 12KB | 无 | 1（ml/factors_adapter） | 低 | |
| `transforms.py` | 3.5KB | 无 | 1 | 低 | |
| `orthogonalize.py` | 7.4KB | 无 | 7（factors 内） | 低 | 正交化算子 |
| `intraday_utils.py` | 0.5KB | 无 | 7（factors 内） | 低 | |
| `processors.py` | 1.9KB | 无 | **0** | 极低 | 疑似死代码，可顺带评估删除 |
| `quant_lab/technical,transform,volatility.py` | — | 无 | factors/quant_lab 内 | 低 | quant_lab 内嵌算子 |

### Tier 2 — 计算基础设施（迁移可行，但需决策）

| 模块 | 规模 | 引用面 | 注意事项 |
|---|---|---|---|
| `expression/` 引擎 | **3248 行** | 12 文件（含 api、evaluation、cli、factor_batch 跨层） | 无业务含义（公式编译器/求值器），但依赖 **numba**——会打破 indicators"无外部依赖"原则，需单独拍板 |

### Tier 3 — 混合/业务模块（不建议迁）

以下模块**算子已下沉到 indicators，剩余为因子类 + 注册，迁移会造成 indicators → factors 反向依赖，违反单向分层**：

- `technical.py`（55 个注册因子）：算子即 `from ..indicators import atr, boll, ...`，无自有算子。
- `technical_talib.py`（68 个注册因子）：全部为 talib 包装的 IndicatorFactor 实例。
- `momentum.py`（29）、`volume.py`（24）、`volatility_extended.py`（13）、`return_derived.py`（7）、`size_derived.py`（2）：同样算子已在 `indicators.kernels`，剩余是注册类。
- `base.py`（FactorBase/FactorRegistry 注册表核心）、`_panel_ctx.py`（PanelContext 计算上下文）、`_data_loaders.py`（依赖 data.* + factors.industry，业务性）——不迁。
- `etf_timing/`、`champions/`、`exclusion/` 等子包——业务性基础设施，不迁。

> 结论：Tier 3 中**实际可抽的算子存量几乎为零**（已下沉完毕），真正要搬的是 Tier 1 + 可选 Tier 2。

## 四、具体改动点

1. **文件移动**：Tier 1 的 8 个文件 + quant_lab 3 个算子文件 `git mv` 到 `indicators/`（建议保持同文件名，避免内容 diff）。
2. **`indicators/__init__.py` 扩展**：目前只 re-export 技术指标，需新增对迁入算子的命名空间 re-export（截面算子、向量化、变换、正交化、预处理）。
3. **批量 import 重写**（成本主体）：
   - `_vectorize` → 30 处 factors 内 + 6 处 tests：`from analysis_v2.factors._vectorize import` → `from analysis_v2.indicators._vectorize import`（factors 内部 `from ._vectorize` → 绝对路径）。
   - `cross_section_ops` → 10 处跨层：`strategies/regime/s2_dynamic_weights.py`、`strategies/regime/single_factor_scan.py`、`strategies/composite/combined.py`、`strategies/jq/factor_map.py`、`strategies/production/c7.py`、`ml/platform/data/data_adapter.py`、`ml/platform/components/backtest/long_only.py`、`ml/platform/components/factors/{baseline_factors,jq_factors,strategy_b_factors}.py`。
   - 其余模块合计 ~20 处。
4. **兼容桩（可选，强烈建议）**：在 factors 原位置留 re-export 桩（`from analysis_v2.indicators._vectorize import *`），让旧 import 不炸，**测试零改动**，稳定后再删。这是降风险的关键手段。
5. **`expression/`（如迁）**：`compile_formula` / `ExprEvaluator` 被 api、evaluation/gates、cli_commands/factor/*、factor_batch/data_normalize 等 12 处引用，需一并改；numba 依赖决策单独拍板。
6. **回归**：
   - `pytest -m "not slow"`（tests/ 对 `_vectorize`、`cross_section_ops`、`_panel_ctx` 有 6~11 个用例直接引用，必须全绿）
   - `ruff check . && ruff format . && mypy analysis_v2/`
   - **因子全量注册冒烟**：`analysis-v2 factor list` 数量不变（~1378 个）。

## 五、风险点

- **最大风险不是 import 而是注册顺序/懒加载**：`_LAZY_FACTOR_MODULES`（`factors/__init__.py`）中的模块都不在 Tier 1，所以**懒加载映射几乎不用改**（利好消息）。
- 因子名全部不变（Tier 1 无注册，Tier 3 不迁）→ **无缓存 / champions / 策略权重的名字兼容问题**。
- 若放弃兼容桩直接全局重写，单次全量回归可能牵出隐藏耦合（如 `cross_section_ops` 在 ml 内部的间接引用），建议**桩过渡**。

## 六、建议落地顺序

1. `processors`（0 引用，验证迁移流程）
2. `transforms` / `orthogonalize` / `intraday_utils` / `cross_sectional_transforms`（小引用面）
3. `_vectorize` / `pipeline`（中引用面）
4. `cross_section_ops`（跨层引用面，最后攻坚）
5. 单独决策 `expression/`（numba 依赖）

## 七、待决策问题

- [ ] `expression/` 是否迁移？（引入 numba 到 indicators 是否可接受）
- [ ] 是否采用兼容桩过渡，还是全局一次性重写 import？
- [ ] `processors.py` 是否确认为死代码并删除？

## 附录 A：调研方法

- 通过 AST 解析统计全仓库（`analysis_v2/` + `tests/`）对候选模块的 import 依赖（入边）与候选模块自身的出边依赖。
- 以 `FactorRegistry.register` / FactorBase 子类判定模块是否含因子注册（区分纯算子 vs 混合模块）。
- 实际核验了 `technical.py` / `technical_talib.py` / `momentum.py` 的算子来源（均来自 `..indicators` / `indicators.kernels`）。

## 附录 B：候选模块依赖快照

```
分析基准：analysis_v2/factors/
_calculate.csv 不适用；关键数字：
  factors 内部跨模块 import ≈ 651 条
  indicators 当前引用面：27 factors 文件 + 1 scoring 文件
  _vectorize 入边：30 factors 文件 + 6 tests（3 个函数）
  cross_section_ops 入边：2 factors + 10 跨层 + 6 tests
  expression/ 引用面：12 文件（api / evaluation / cli / factor_batch）
```

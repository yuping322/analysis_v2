# T1 附录：全仓静默降级点清单（待评估，未处理）

> 来源：T1 任务第 4 步 `grep -rn "falling back\|fallback" analysis_v2/`。
> 本任务（T1）只处理了 `qp_optimizer.py` 的三处（详见
> `T1_solver_dependency.md`）。下表是扫描到的**其余**疑似同类模式——
> "缺依赖/出异常就悄悄换算法或换数据，日志一条 warning，调用方无感知"。
> 未逐个深入评估，仅按代码证据初判风险等级，供后续任务排期。

全仓 `fallback`/`falling back` 命中约 250 处（含文档、脚本、注释），
绝大多数是良性用法（性能路径降级如 numba→pandas、纯 I/O 读取降级如
duckdb→文件扫描、命名参数如 `ohlcv_fallback` 之类的显式开关）。以下只列
"静默换算法/换数据，且不是显式选项"的可疑项。

## 高风险（改变结果语义，建议优先评估）

| 文件:行 | 现象 | 为何可疑 |
|---|---|---|
| `analysis_v2/backtesting/factor_timing.py:275` | "No valid weights computed, falling back to equal-weight average" | 在**执行层**内部静默换算法，与 T1 修复的 QP 优化器是同一类问题，且是 backtesting 唯一执行核心相关代码 |
| `analysis_v2/evaluation/statistics/factor_quality/basic.py:115` | "requested date not in cache, falling back to random" | 用随机日期替代缺失日期做因子质量评估，若非测试代码则会静默污染评估结果 |
| `analysis_v2/ml/platform/components/strategy/strategy.py:111` | `except Exception: logger.exception("ML scoring failed, falling back to composite")` | 宽泛 `except Exception` 吞异常后切换到完全不同的打分算法 |
| `analysis_v2/ml/platform/data/universe.py:105` | "get_stock_pool(%s) failed: %s — fallback to cap quantiles" | 股票池获取失败后静默换成按市值分位数的另一套选股逻辑 |
| `analysis_v2/strategies/etf_kalman_rotation.py:95,119` | pykalman 未安装 / Kalman 滤波失败 → "falling back to raw momentum" | 两处都会把卡尔曼滤波策略静默换成原始动量信号，且后者捕获的是宽泛异常 |
| `analysis_v2/ml/models/conformal_xgb.py:201` | "xgboost not available, falling back to sklearn GradientBoostingRegressor" | ImportError 后静默换模型类，训练/预测结果不可比 |
| `analysis_v2/ml/platform/components/fusion/portfolio_combiners.py:173` | `except ...: pass  # fallback to inv-sigma` | 空 `except: pass`，静默切换到逆方差加权 |

## 中风险（有部分缓解但仍值得复核）

| 文件:行 | 现象 | 备注 |
|---|---|---|
| `analysis_v2/ml/primitives/kalman_preprocessor.py:151-159` | pykalman 未安装 → EMA 降级 | 有 `use_ema_fallback` 构造参数可关闭，但默认值是 `True`，等于默认静默 |
| `analysis_v2/ml/platform/ml/preprocessing/factor_preprocessor.py:929-942` | 同上（EMA 降级），另一处实现 | 同上 |
| `analysis_v2/evaluation/pipeline/engine.py:138` | "%s: quality_gate result missing, using fallback" | 质量门禁结果缺失时的兜底，需确认兜底值是否偏保守 |
| `analysis_v2/data/stock_pools.py:241` | "Unknown scope '%s', falling back to commercial" | 未识别的 scope 参数静默退回默认股票池，而非报错 |

## 明确排除（判断为良性，不列入后续评估）

- 数据读取路径降级：`core/store/duckdb.py`（rglob 兜底扫描）、
  `cli_commands/market/index_analysis.py`（duckdb→pandas）、
  `data/session_cache.py`（复权类型链式回退）——都是 I/O 可用性问题，不改变
  计算语义。
- 性能路径降级：`indicators/kernels/group_rolling.py` /
  `indicators/kernels/cross_sectional.py`（numba→pandas 纯函数等价实现）。
- 显式配置项：`core/factor_cache.py::ohlcv_fallback`、
  `domain/etf/types.py::fallback` 字段等——调用方主动选择，非隐式兜底。

## 建议

不在本任务处理；建议后续单独立项（可并入现有 T 系列任务或新开一个
"执行层/策略层静默降级治理"任务），按上表"高风险"项逐个核实：
1. 是否真的会在生产路径触发（而非仅测试/边缘分支）；
2. 触发后调用方是否有能力感知（日志是否会被监控）；
3. 修复方式参照 T1 的模式——能确定契约的换成显式异常，需要保留自动降级的
   必须把降级作为调用方显式选项，而不是隐式默认。

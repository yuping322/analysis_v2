# 测试质量与覆盖审计报告

本文档从**测试覆盖率、测试设计质量、断言完整性、测试独立性与可维护性**的角度对 analysis_v2 代码库进行审查。

---

## 1. 模块级测试覆盖空白 — 21 个模块无对应测试

在 77 个业务模块中，以下 21 个模块**完全没有被任何测试文件引用**：

### 1.1 signals/ 信号层（5 个模块无测试）

**文件：** `signals/breakthrough.py`, `signals/divergence.py`, `signals/patterns.py`, `signals/regime.py`, `signals/rsrs.py`

这些模块合计实现了 **14 个信号检测类**，包括：

- `VolumeBreakoutSignal` — 成交量突破检测
- `BreakoutSignal` — 价格突破检测
- `HighLowSignal` — 创高/新低检测
- `BollingerBreakoutSignal` — 布林带突破检测
- `RSIDivergenceSignal` — RSI 背离检测
- `MACDDivergenceSignal` — MACD 背离检测
- `GoldenCrossSignal` — 金叉检测
- `DeathCrossSignal` — 死叉检测
- `GapUpSignal` / `GapDownSignal` — 跳空检测
- `ThreeRisingCandlesSignal` / `ThreeFallingCandlesSignal` — 三连阳/阴检测
- `RegimeVolatilitySignal` / `RegimeTrendSignal` — 市场状态检测
- `RSSRSSignal` / `RSSRSIndexSignal` — RSRS 择时检测

**风险：** 信号检测是交易策略的核心逻辑，缺少测试意味着背离算法、突破判定、极值检测等关键金融逻辑没有验证。特别是 `divergence.py` 中的 `_find_local_extrema` 函数使用了 `series.shift(-1)` 进行向后看窗口，在实盘中可能引入未来信息偏差，但没有测试验证这一点。

**建议：** 为 signals/ 层创建 `test_signals_*.py` 测试文件，使用 MockDataSource 提供模拟 OHLCV 数据，覆盖每种信号的触发条件和边界情况。

### 1.2 daily_job/ 日批处理管道（3 个模块无测试）

**文件：** `daily_job/runner.py`, `daily_job/data_loader.py`, `daily_job/factor_computer.py`

`runner.py` 是整个系统的核心执行入口（`python -m analysis_v2.daily_job.runner`），负责：

1. 加载数据（DataLoader）
2. 计算因子（FactorComputer）
3. 写入缓存（FactorStore）

**风险：** 日批流程完全没有集成测试。缓存命中跳过逻辑、空数据异常处理、结果合并逻辑都没有被验证。如果 `loader.has_data` 返回错误值或 `computer.compute` 抛出未预期的异常，流程行为是未知的。

**建议：** 使用 MockDataSource 编写端到端集成测试，覆盖：缓存命中跳过、空数据处理、正常计算流程、部分因子报错的容忍行为。

### 1.3 factors/ 因子模块（8 个模块无测试）

| 模块 | 内容 |
|------|------|
| `factors/intraday.py` | 日内已实现波动率、偏度因子 |
| `factors/intraday_autocorr.py` | 日内自相关因子 |
| `factors/intraday_distribution.py` | 日内分布因子 |
| `factors/intraday_pattern.py` | 日内模式因子 |
| `factors/intraday_price_volume.py` | 日内价量因子 |
| `factors/intraday_volatility.py` | 日内波动率因子 |
| `factors/processors.py` | 截面数据处理器（委托给 preprocess） |
| `factors/qlib_alpha.py` | Qlib Alpha 因子 |

其中 intraday 系列因子存在一个共同问题：`get_stock_minute(symbol, date=date_str, freq="5min")` 的调用需要真实数据源，在 MockDataSource 中可能未实现此方法。这导致即使编写测试，也难以隔离。

### 1.4 risk/ 风控模块（1 个模块无测试）

**文件：** `risk/drawdown.py`

包含 4 个函数：`compute_drawdown`, `compute_max_drawdown`, `compute_recovery_time`, `monitor_drawdown`。回撤计算涉及时间序列索引操作（`prices.index.get_loc`, `prices.iloc[:end_loc + 1]`），如果索引类型不支持 `get_loc`（如整数索引），可能抛出 `TypeError`。

### 1.5 data/ 数据适配层（1 个模块无测试）

**文件：** `data/jk2bt_data_adapter.py`

jk2bt 数据源适配器。虽然 `AbstractDataSource` 定义了契约，但此适配器的实现没有测试验证方法签名和返回格式是否符合契约。

### 1.6 utils/ 工具模块（1 个模块无测试）

**文件：** `utils/generate_industry_config.py`

---

## 2. 测试无断言 — 80+ 个 test 函数缺少验证

审计发现 **80+ 个测试函数中没有任何 assert 语句**。这些测试执行了代码但没有验证结果正确性。

### 2.1 典型模式：仅执行不验证

许多测试函数的结构为：

```python
def test_something(self):
    result = some_function(args)
    # 没有 assert，测试总是通过
```

即使函数抛出异常，测试会失败，但**函数返回错误结果时测试依然通过**。这被称为 "false green" — 看起来全是绿灯，实际上没有覆盖正确性验证。

涉及文件包括：

- `test_cache_memory.py`: ~15 个测试无断言
- `test_cache_store.py`: ~8 个测试无断言
- `test_core_utils.py`: ~10 个测试无断言
- `test_factors_base.py`: ~25 个测试无断言
- `test_signals_base.py`: ~12 个测试无断言
- `test_indicators.py`: ~2 个测试无断言
- `test_expression_factor.py`: ~3 个测试无断言
- `test_factors_risk.py`: ~3 个测试无断言

### 2.2 可能的原因与修复

部分无断言测试是有意为之（例如测试 "不抛出异常"），但更多情况下是遗漏。建议：

- 为每个 test 函数添加至少一个 assert
- 对于"不抛出异常"的意图，使用 `pytest.raises` 显式标注，或添加 `assert result is not None` 等基础验证
- 运行 `pytest` 时使用 `--strict-markers` 或在 CI 中配置覆盖率门限（如 `--cov-fail-under=80`）

---

## 3. 测试耦合与全局状态污染 — 缓存与数据源

### 3.1 全局数据源上下文未隔离

`test_vectorized_batch.py` 使用了 `autouse=True` 的 fixture 来设置 MockDataSource 并清理缓存：

```python
@pytest.fixture(autouse=True)
def setup_data_source():
    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)
    get_data_cache().invalidate()
    yield
    DataSourceContext.reset()
```

但其他测试文件（如 `test_factors_base.py`、`test_mock_scenarios.py`）也各自管理数据源上下文，导致：

- 测试运行顺序可能影响结果
- 全局 `DataSourceContext` 是单例，并发或并行测试运行时会产生数据竞争
- `test_consistency` 被标记为 `@pytest.mark.xfail` 注释为 "Flaky test: fails intermittently due to cache isolation issues"

**风险：** 测试不稳定（flaky tests）会导致开发者逐渐不信任测试套件，忽略真正的失败。

**建议：** 集中管理全局状态隔离。使用 `pytest.fixture` 的 `scope="function"` 确保每个测试独立。考虑引入 `pytest-xdist` 的并行运行前，先消除全局状态依赖。

### 3.2 `time.sleep` 用于时序控制

多个测试文件使用 `time.sleep` 进行时间等待：

| 文件 | sleep 调用次数 | 最长等待 |
|------|---------------|---------|
| `test_cache_memory.py` | 6 次 | 1.1s |
| `test_cache_store.py` | 2 次 | 0.05s |

这些测试主要用于验证 TTL 过期和并发行为。问题在于：

- `time.sleep(1.1)` 假定系统调度精确，在 CI 环境中容易失败
- 测试总时长被显著拖慢（多个 1.1s 的 sleep 累计）
- 无法模拟边界条件（如精确在 TTL 到期那一刻）

**建议：** 使用 `freezegun` 或 `unittest.mock.patch` 来操纵时间，而不是依赖真实等待。

---

## 4. 测试文件体积过大 — 可维护性隐患

| 文件 | 行数 | 测试数 | 平均每测试行数 |
|------|------|--------|--------------|
| `test_factors_base.py` | 1,431 | 127 | 11.3 |
| `test_cache_store.py` | 1,159 | 111 | 10.4 |
| `test_factors_risk.py` | 1,139 | 131 | 8.7 |
| `test_mock_scenarios.py` | 1,140 | 21 | 54.3 |
| `test_indicators.py` | 1,106 | 125 | 8.8 |
| `test_core_utils.py` | 1,052 | 124 | 8.5 |
| `test_cache_memory.py` | 827 | 80 | 10.3 |

`test_mock_scenarios.py` 平均每测试 54 行，说明测试函数内部包含大量设置逻辑。这通常意味着：

- 测试函数做了太多事情（违反单一职责）
- setup 代码重复，没有提取为 fixture
- 测试内部创建了多层嵌套数据结构

**建议：** 单个测试文件超过 1,000 行时应考虑拆分。`test_factors_base.py` 可以拆分为：
- `test_factors_base_abstract.py` — 抽象基类和注册表
- `test_factors_base_expression.py` — 表达式因子
- `test_factors_base_concurrency.py` — 并发相关

---

## 5. 缺少 CI/CD 配置 — 无自动化测试守护

项目根目录下不存在 `.github/workflows/`、`.gitlab-ci.yml`、`Jenkinsfile` 或任何 CI 配置文件。

**现状：** 测试只能手动运行 `python -m pytest tests/`。这意味着：

- 合并代码时没有自动测试拦截
- 测试覆盖率不会自动收集
- flaky tests 不会被追踪
- 无法保证 `main` 分支始终可测试

**建议：** 添加 GitHub Actions workflow：

```yaml
name: Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -e ".[dev]"
      - run: pytest tests/ --cov=analysis_v2 --cov-report=xml
      - uses: codecov/codecov-action@v4
```

---

## 6. `test_akshare.py` 缺少真实 API 调用隔离

`test_akshare.py` 中创建了真实的 `AKShareDataSource` 实例并调用了其方法：

```python
def setUp(self):
    self.ds = AKShareDataSource()
```

`AKShareDataSource` 会调用外部网络 API（如东方财富、腾讯财经等），但测试没有：

- 使用 `@pytest.mark.slow` 或 `@pytest.mark.integration` 标记
- 提供 mock 响应（尽管有 `test_mock_scenarios.py`，但 `test_akshare.py` 本身没有 mock）
- 设置网络超时或重试策略

**风险：** 如果运行完整测试套件，网络请求会：
- 显著拖慢测试速度
- 因网络波动产生 flaky failures
- 可能触发 API 限流

**建议：** 将 `test_akshare.py` 中涉及真实网络请求的测试标记为 `@pytest.mark.integration`，并在默认 CI 运行中排除（`pytest -m "not integration"`）。

---

## 7. 缺少性能回归测试

代码库涉及大量金融数据计算（批量因子、向量化指标、截面处理），但没有：

- 基准性能测试（benchmark）
- 回归测试验证性能没有退化
- 内存使用测试（如 `test_factors_risk.py` 中的协方差矩阵计算在大规模数据上的表现）

**建议：** 添加 `tests/test_benchmarks.py`，使用 `pytest-benchmark` 对核心计算路径建立性能基线。

---

## 8. MockDataSource 的覆盖度不足

`MockDataSource`（`data/mock_adapter.py`）是当前测试体系的核心，但它提供的方法有限：

- 未实现 `get_stock_minute` → intraday 因子无法测试
- 未实现 `get_industry` / `get_northbound` → 行业因子、北向资金因子无法测试
- 未实现 `get_valuation` 的部分变体 → 估值相关因子可能受限

**建议：** 扩展 `MockDataSource` 覆盖 `AbstractDataSource` 的所有方法，使其能够支撑全量因子和信号测试。

---

## 总结优先级

| 优先级 | 问题 | 影响范围 |
|--------|------|---------|
| P0 | signals/ 模块无测试 | 14 个交易信号类无验证 |
| P0 | daily_job/ 管道无测试 | 核心执行入口无保障 |
| P1 | 80+ 测试无断言 | 虚假通过率，无法检测逻辑错误 |
| P1 | 无 CI/CD 配置 | 代码质量无自动守护 |
| P2 | 测试耦合/全局状态 | Flaky tests 降低信任 |
| P2 | 大文件可维护性 | 修改成本高，容易引入回归 |
| P3 | MockDataSource 不完整 | 部分因子无法隔离测试 |
| P3 | 无性能回归测试 | 性能退化无法及时发现 |

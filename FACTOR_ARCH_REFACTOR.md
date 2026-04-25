# 因子架构优化方案

## 1. 现状与问题

### 1.1 当前架构概览

当前因子系统包含 5 大功能块：

1. **因子生成**：`technical.py`、`style_value.py` 等模块中手工定义 100+ 个因子类
2. **第三方注册**：`technical_talib.py`、`qlib_factors.py`、`gs_quant_factors.py` 注册外部指标
3. **基类与注册表**：`base.py` 提供 `FactorBase`、`FactorRegistry`、`FactorCache`
4. **截面处理**：`preprocess.py`、`processors.py` 提供 winsorize/standardize/neutralize
5. **前后处理与 API**：`api/core.py`、`api/query.py`、`engine.py` 提供批量计算入口

### 1.2 核心问题

| 问题 | 影响 | 典型表现 |
|------|------|----------|
| **参数化缺失** | 代码随因子数线性膨胀 | `MA5Factor`/`MA10Factor`/`MA20Factor`... 每个窗口一个类 |
| **注册方式混乱** | 生命周期不一致，难以维护 | 装饰器/工厂函数/直接操作 `_factors` dict 三种并存 |
| **数据入口分裂** | 数据源替换困难 | `FetchMixin` 存在但多数因子直接调用 `data_source.get_stock_daily()` |
| **批量入口重复** | 逻辑分散，行为不一致 | `QueryBuilder` 和 `FactorBatchEngine` 各自实现截面处理 |
| **截面/时序边界模糊** | 接口语义矛盾 | `NeutralizedFactor.compute(symbol)` 内部触发全市场截面计算 |
| **无依赖管理** | 组合因子重复计算子因子 | `ScoreFactor` 手动 `Registry.get()`，无拓扑排序和中间结果复用 |
| **缓存机制残缺** | 性能浪费 | 仅缓存 `pd.Series`，`DataFrame` 和多因子组合无缓存 |

---

## 2. 优化目标

1. **声明式配置**：因子通过配置/参数定义，消灭 90% 的样板类
2. **单一职责**：`compute()` 只负责**时序计算**，截面处理由统一管道负责
3. **统一入口**：所有数据获取、注册、批量计算走统一接口
4. **依赖感知**：组合因子自动解析依赖图，避免重复计算
5. **可观测**：每个因子支持获取 metadata（inputs, outputs, params, description）

---

## 3. 详细优化方案

### 3.1 参数化因子（P0）

#### 问题
```python
# 当前：每个参数一个类，大量重复
@FactorRegistry.register("ma_5")
class MA5Factor(FactorBase):
    def compute(self, symbol, end_date=None, **kwargs):
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=100)
        return ma(df['close'], 5)

@FactorRegistry.register("ma_10")
class MA10Factor(FactorBase):
    def compute(self, symbol, end_date=None, **kwargs):
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=100)
        return ma(df['close'], 10)
```

#### 方案：配置驱动 + 工厂批量注册

```python
# factors/config/technical.py
TECHNICAL_FACTORS = [
    {"name": "ma_{window}", "func": "ma", "inputs": ["close"], 
     "params": {"window": [5, 10, 20, 60]}, "category": "technical"},
    {"name": "ema_{window}", "func": "ema", "inputs": ["close"], 
     "params": {"window": [12, 26]}, "category": "technical"},
    {"name": "rsi_{window}", "func": "rsi", "inputs": ["close"], 
     "params": {"window": [6, 14]}, "category": "technical"},
    {"name": "macd", "func": "macd", "inputs": ["close"], 
     "output_names": ["dif", "dea", "hist"], "category": "technical"},
]
```

```python
# factors/parametric.py
class ParametricFactor(FactorBase):
    """通过配置动态生成的参数化因子"""
    
    def __init__(self, config: FactorConfig):
        self.config = config
        self.name = config.name
        self.category = config.category
        
    def compute(self, symbol: str, end_date=None, **kwargs) -> Union[pd.Series, pd.DataFrame]:
        # 统一数据获取
        df = self.fetch_data(symbol, end_date, self.config.inputs)
        
        # 提取输入列
        args = [df[col] for col in self.config.inputs]
        
        # 合并配置参数与运行时参数
        params = {**self.config.default_params, **kwargs}
        
        # 调用指标函数
        result = self.config.func(*args, **params)
        
        # 标准化输出
        return self._format_output(result, df.index)

# 启动时批量注册
for cfg in TECHNICAL_FACTORS:
    if "{window}" in cfg["name"]:
        for window in cfg["params"]["window"]:
            name = cfg["name"].format(window=window)
            FactorRegistry.register(name, ParametricFactor(cfg.clone(window=window)))
    else:
        FactorRegistry.register(cfg["name"], ParametricFactor(cfg))
```

**收益**：`technical.py` 从 1400+ 行压缩到 ~50 行配置，`style_value.py` 同理。

---

### 3.2 统一数据访问层（P0）

#### 问题
- `FetchMixin.fetch_ohlcv()` 存在但无人使用
- `IndicatorFactor` 用 `fetch_ohlcv`，`MA5Factor` 用 `data_source.get_stock_daily()`
- 导致数据源切换时需要修改 N 个文件

#### 方案：强制所有因子通过 `DataContext` 获取数据

```python
# base.py
class FactorBase(ABC):
    @property
    def data_context(self) -> DataContext:
        """统一数据上下文，支持本地缓存和批量获取"""
        from ..core.interface import DataSourceContext
        return DataSourceContext.get_data_context()
    
    def fetch_ohlcv(self, symbol: str, end_date=None, count=100, 
                    columns: List[str] = None) -> pd.DataFrame:
        """唯一数据入口，内部做缓存和列校验"""
        return self.data_context.get_ohlcv(
            symbol=symbol, end_date=end_date, count=count, 
            columns=columns or ["open", "high", "low", "close", "volume"]
        )
    
    def fetch_valuation(self, symbol: str, end_date=None) -> pd.DataFrame:
        return self.data_context.get_valuation(symbol, end_date)
```

**约束**：禁止因子类直接调用 `self.data_source.xxx()`，必须通过 `data_context`。

---

### 3.3 注册表规范化（P1）

#### 问题
- `qlib_factors.py:158` 直接写 `FactorRegistry._factors[full_name] = factor`
- 装饰器注册类，工厂注册实例，语义不统一

#### 方案：统一注册协议

```python
class FactorRegistry:
    @classmethod
    def register(cls, name: str, factor_or_cls: Union[FactorBase, Type[FactorBase]], 
                 aliases: List[str] = None):
        """
        统一注册入口：
        - 传入实例：直接注册
        - 传入类：实例化后注册（自动注入 name）
        """
        if isinstance(factor_or_cls, type):
            instance = factor_or_cls()
            instance.name = name
        else:
            instance = factor_or_cls
            instance.name = name
            
        with cls._lock:
            cls._factors[name] = instance
            if aliases:
                for alias in aliases:
                    cls._aliases[alias.lower()] = name
                    
    # 禁止直接操作内部 dict，改为私有属性
    _factors: Dict[str, FactorBase] = {}
    _aliases: Dict[str, str] = {}
```

**重构清单**：
- [ ] `qlib_factors.py` 改为调用 `FactorRegistry.register_instance()`
- [ ] `technical_talib.py` 改为 `register_factor()` 工厂（或批量配置注册）
- [ ] 删除 `FactorRegistry._factors` 的直接外部写入

---

### 3.4 批量计算管道化（P1）

#### 问题
- `QueryBuilder._compute_factors_batch()` 和 `FactorBatchEngine.compute()` 功能重叠
- `QueryBuilder` 自行处理 `winsorize/standardize/neutralize`
- `FactorBatchEngine` 也处理一遍，且逻辑可能不一致

#### 方案：Pipeline 模式

```python
# pipeline.py
class FactorPipeline:
    """
    因子计算管道：
    1. 解析因子依赖图（DAG）
    2. 批量计算原子因子（时序）
    3. 应用截面后处理（winsorize/standardize/neutralize/rank）
    """
    
    def __init__(self, data_context: DataContext):
        self.data_context = data_context
        self.cache = FactorCache()
        
    def run(
        self,
        factors: List[str],
        symbols: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        post_process: List[PostProcessStep] = None,
    ) -> Dict[str, pd.DataFrame]:
        
        # 1. 构建依赖图
        dag = self._build_dag(factors)
        
        # 2. 按拓扑序计算
        results = {}
        for level in dag.topological_sort():
            for factor_name in level:
                if factor_name in results:
                    continue
                    
                factor = FactorRegistry.get(factor_name)
                if factor.is_composite:
                    # 组合因子：从已计算的依赖中获取输入
                    dep_results = {dep: results[dep] for dep in factor.dependencies}
                    results[factor_name] = factor.compute_from_deps(dep_results)
                else:
                    # 原子因子：批量计算
                    results[factor_name] = self._compute_atomic_batch(
                        factor, symbols, start_date, end_date
                    )
        
        # 3. 应用截面后处理
        if post_process:
            results = self._apply_post_process(results, post_process, symbols, end_date)
            
        return {k: results[k] for k in factors}
    
    def _compute_atomic_batch(
        self, factor: FactorBase, symbols: List[str], 
        start_date, end_date
    ) -> pd.DataFrame:
        """利用数据源的批量 API 优化性能"""
        # 优先使用 factor.compute_batch（数据源原生批量）
        if hasattr(factor, 'compute_batch'):
            return factor.compute_batch(symbols, start_date, end_date)
        
        # 回退：并行计算（线程池）
        return self._parallel_compute(factor, symbols, start_date, end_date)
```

**修改 `QueryBuilder`**：只负责参数组装，计算完全委托给 `FactorPipeline`

```python
class QueryBuilder:
    def run(self) -> FactorResult:
        pipeline = FactorPipeline(self.data_context)
        post_process = self._build_post_process_steps()
        
        results = pipeline.run(
            factors=self._factors,
            symbols=self._securities,
            start_date=self._start_date,
            end_date=self._end_date,
            post_process=post_process,
        )
        return FactorResult(results, ...)
```

---

### 3.5 截面处理分离（P1）

#### 问题
- `NeutralizedFactor.compute(symbol)` 内部做截面，接口语义是单股但实际是全市场
- `preprocess.py` 既有 `Series` 级别也有 `DataFrame` 级别，职责混杂

#### 方案：时序 vs 截面严格分层

```
┌─────────────────────────────────────┐
│  Layer 3: API / QueryBuilder        │  ← 用户交互
├─────────────────────────────────────┤
│  Layer 2: PostProcess Pipeline      │  ← 截面处理（winsorize/standardize/neutralize）
│     ├─ WinsorizeStep                │
│     ├─ StandardizeStep              │
│     └─ NeutralizeStep               │
├─────────────────────────────────────┤
│  Layer 1: Factor Compute (Time-Series)│  ← 时序计算，纯单股/纯矩阵
│     ├─ AtomicFactor.compute()       │
│     └─ CompositeFactor.compute()    │
├─────────────────────────────────────┤
│  Layer 0: Data Context              │  ← 数据获取与缓存
└─────────────────────────────────────┘
```

**规则**：
- `FactorBase.compute()` **永远只返回时序结果**（单股 Series 或多股 DataFrame）
- 截面操作只在 `PostProcess Pipeline` 中执行
- 删除 `NeutralizedFactor` 类，改为 `NeutralizeStep` 在管道中应用

```python
class NeutralizeStep(PostProcessStep):
    def apply(self, df: pd.DataFrame, context: ComputeContext) -> pd.DataFrame:
        """截面中性化：在管道中统一处理，因子本身不做截面"""
        industry = context.get_industry(df.columns)
        size = context.get_market_cap(df.columns, df.index)
        return neutralize_cross_section(df, industry, size)
```

---

### 3.6 依赖管理与缓存升级（P2）

#### 问题
- `ScoreFactor`/`CombinedFactor` 手动获取子因子，重复计算
- 缓存只支持 `pd.Series`，不支持 `DataFrame` 和中间结果

#### 方案：DAG + 多级缓存

```python
class FactorNode:
    """因子依赖图中的节点"""
    def __init__(self, name: str, factor: FactorBase):
        self.name = name
        self.factor = factor
        self.dependencies: List[str] = factor.dependencies or []
        self.is_composite = len(self.dependencies) > 0
        
class FactorDAG:
    """因子依赖图管理"""
    def build(self, factor_names: List[str]) -> List[List[str]]:
        """返回拓扑排序后的分层结果"""
        # 自动解析组合因子的依赖
        ...
        
class FactorCache:
    """多级缓存：
    - L1: 内存 LRU（单进程）
    - L2: 磁盘缓存（跨进程/跨会话）
    """
    def get(self, key: str) -> Optional[pd.DataFrame]:
        # 支持 DataFrame
        ...
        
    def make_key(self, factor_name: str, symbols: List[str], 
                 start_date, end_date, params: dict) -> str:
        """缓存 key 包含完整参数"""
        symbols_hash = hashlib.md5(
            ",".join(sorted(symbols)).encode()
        ).hexdigest()[:8]
        params_str = json.dumps(params, sort_keys=True)
        return f"{factor_name}:{symbols_hash}:{start_date}:{end_date}:{params_str}"
```

**组合因子改造**：

```python
class CompositeFactor(FactorBase):
    """组合因子基类，自动依赖管理"""
    dependencies: List[str] = []
    
    @property
    def is_composite(self) -> bool:
        return True
    
    def compute(self, symbol: str, end_date=None, **kwargs) -> pd.Series:
        # 默认实现：获取依赖因子的 Series 后组合
        dep_values = {}
        for dep_name in self.dependencies:
            factor = FactorRegistry.get(dep_name)
            dep_values[dep_name] = factor.compute(symbol, end_date, **kwargs)
        return self.combine(dep_values)
    
    @abstractmethod
    def combine(self, dep_values: Dict[str, pd.Series]) -> pd.Series:
        pass

class ScoreFactor(CompositeFactor):
    dependencies = ["pe_ratio", "pb_ratio", "roe", "inc_revenue_year_on_year"]
    weights = [0.25, 0.25, 0.25, 0.25]
    
    def combine(self, dep_values):
        # 标准化后加权
        ...
```

---

## 4. 新架构模块关系

```
analysis_v2/factors/
├── __init__.py              # 对外暴露 FactorAPI, FactorRegistry
├── api/
│   ├── core.py              # FactorAPI（变薄，委托给 Pipeline）
│   ├── query.py             # QueryBuilder（参数组装）
│   └── result.py            # FactorResult（不变）
├── pipeline.py              # 【新增】FactorPipeline（核心编排）
├── base.py                  # FactorBase, FactorRegistry, FactorCache
├── parametric.py            # 【新增】ParametricFactor, 配置驱动
├── composite.py             # 【新增】CompositeFactor, 组合因子基类
├── config/                  # 【新增】因子配置目录
│   ├── technical.py         # 技术因子配置
│   ├── valuation.py         # 估值因子配置
│   └── talib.py             # talib 批量配置
├── preprocess.py            # 保留，但只保留底层函数
├── processors.py            # 【废弃】逻辑合并到 pipeline.py
├── engine.py                # 【废弃】逻辑合并到 pipeline.py
├── factory.py               # 【简化】保留 create_factor() 兼容旧代码
├── custom.py                # 保留自定义复杂因子
├── neutral.py               # 【废弃】中性化移到 Pipeline PostProcessStep
└── [其他因子模块]            # 逐步迁移到 config/ 或保留为 custom
```

---

## 5. 实施路线图

### Phase 1：基础改造（1-2 周）
- [ ] 引入 `ParametricFactor`，将 `technical.py` 中重复类迁移到配置
- [ ] 统一数据入口：所有因子改用 `fetch_ohlcv()`/`fetch_valuation()`
- [ ] 注册表规范化：禁止直接操作 `_factors`，统一走 `register()`

### Phase 2：管道化（1-2 周）
- [ ] 实现 `FactorPipeline`，替代 `FactorBatchEngine`
- [ ] `QueryBuilder` 改为纯参数组装，计算委托 Pipeline
- [ ] 截面处理从因子类中剥离，统一到 `PostProcessStep`
- [ ] 删除/合并 `engine.py`、`processors.py`

### Phase 3：依赖与缓存（1 周）
- [ ] 实现 `FactorDAG` 拓扑排序
- [ ] `CompositeFactor` 基类，改造 `ScoreFactor`、`CombinedFactor`
- [ ] 缓存升级：支持 `DataFrame`、完整参数 key

### Phase 4：清理与迁移（1 周）
- [ ] `technical_talib.py` 改为配置批量注册
- [ ] `qlib_factors.py` 改为合规注册
- [ ] 补充参数化因子的 metadata（description、inputs、params）
- [ ] 回归测试

---

## 6. 预期收益

| 指标 | 当前 | 优化后 | 收益 |
|------|------|--------|------|
| 技术因子代码行数 | ~1400 行 | ~50 行配置 | **-96%** |
| 估值因子代码行数 | ~480 行 | ~30 行配置 | **-94%** |
| 注册方式 | 3 种并存 | 1 种统一 | 可维护性 ↑ |
| 组合因子重复计算 | 无优化 | DAG 复用中间结果 | **性能 ↑ 50%+** |
| 数据源替换成本 | 需改 N 个文件 | 改 1 处（DataContext） | **维护成本 ↓ 80%** |
| 新增一个 MA 窗口 | 新增 1 个类（~15 行） | 配置加 1 个数字 | **效率 ↑ 10x** |

---

## 7. 兼容性说明

- **API 层保持兼容**：`FactorAPI.get_factors()`、`compute_factor()` 签名不变
- **注册表兼容**：已注册的因子实例继续工作，逐步迁移到参数化
- **旧因子类保留**：`custom.py` 中的复杂因子可继续继承 `FactorBase`
- **过渡策略**：新因子用参数化，旧因子逐步迁移，不一次性推翻

---

## 附录：改造代码对比

### 改造前（MA 因子）
```python
# technical.py: 43-82 行
@FactorRegistry.register("ma_5")
class MA5Factor(FactorBase):
    def compute(self, symbol, end_date=None, **kwargs):
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty: return pd.Series(dtype=float)
        result = ma(df['close'], 5)
        return _trim_result(result, count)

@FactorRegistry.register("ma_10")
class MA10Factor(FactorBase):
    def compute(self, symbol, end_date=None, **kwargs):
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty: return pd.Series(dtype=float)
        result = ma(df['close'], 10)
        return _trim_result(result, count)
```

### 改造后（MA 因子）
```python
# config/technical.py
TECHNICAL_FACTORS = [
    {"name": "ma_{window}", "func": ma, "inputs": ["close"], 
     "params": {"window": [5, 10, 20, 60]}, "category": "technical"},
]

# 启动时自动注册：ma_5, ma_10, ma_20, ma_60
# 无需手写任何类
```

---

*文档版本：v1.0*
*日期：2026-04-25*

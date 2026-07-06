# 底层缺失能力技术方案

## 已核查：不需要做的

| 能力 | 核查结果 |
|---|---|
| `rank()` `zscore()` `winsorize()` `neutralize()` | ✅ 已在 `factors/transforms.py` 实现，`factors/__init__.py:277` 导出 |
| `compute_forward_returns` | ✅ 已有 `controllib.build_forward_returns()`、`FactorCache.with_returns()` |
| 概念板块下载 | ✅ `analysis-v2 data sync daily` Stage 6 已包含概念数据 |
| `pro.index_weight` | ✅ tushare_adapter:2673 已有 |
| `pro.disclosure_date` | ✅ tushare_adapter:2735 已有 |
| `ak.fund_individual_achievement_xq` | ✅ akshare_adapter:3352 `get_fund_performance_xq()` 已有 |
| `ak.fund_fee_em` | ✅ akshare_adapter:3427 `get_etf_fees()` 已有 |
| `ak.fund_name_em` | ✅ akshare_adapter:3465 `get_fund_list_full()` 已有 |
| `concept_loader` 查询接口 | ✅ `get_concept_stocks()` `get_stock_concepts()` 已有 |

---

## 真正缺失的底层能力

### G1: 资金流向数据统一模块 (`analysis_v2.data.money_flow`)

**问题**: 135个scripts各自实现资金流向数据获取，没有统一入口和数据模型。

**现状**:
- `akshare_adapter.py:1773` `get_money_flow(symbol)` 个股资金流
- `akshare_adapter.py:1840` `get_north_money()` 北向资金
- `akshare_adapter.py:1880` `get_north_money_holdings(symbol)` 北向个股持仓
- `data/__init__.py:280-282` 已暴露这3个API
- 缺少板块资金流向、缺少统一缓存层、缺少标准化schema

**方案**:

```python
# 文件: data/money_flow_loader.py
# 不新建包，一份文件就够了

class MoneyFlowLoader:
    """资金流向数据加载器 — 统一的 caching + 标准化层
    
    依赖: 底层 get_money_flow/get_north_money 已有 adapter 实现
    新增: Parquet 缓存、板块资金流、标准化 schema
    """

    def __init__(self, cache_dir: str | Path | None = None):
        self._cache_dir = Path(cache_dir or CACHE_DIR / "money_flow")
        self._ds = AutoDataSource()
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def get_stock_flow(
        self, symbol: str, start: str, end: str, *, use_cache: bool = True
    ) -> pd.DataFrame:
        """个股资金流向，缓存优先
        
        Schema: date, symbol, net_inflow(元), net_inflow_ratio(%),
                super_large_net, large_net, medium_net, small_net
        统一单位为元（tushare 返回万元时自动 ×1e4）
        """
        ...

    def get_north_flow(
        self, start: str, end: str, *, use_cache: bool = True
    ) -> pd.DataFrame:
        """北向资金日频净流入
        
        Schema: date, total_net_inflow, sh_net_inflow, sz_net_inflow
        """
        ...

    def get_sector_flow(
        self, date: str | None = None, sector_type: str = "industry"
    ) -> pd.DataFrame:
        """板块资金流向排名（行业/概念）
        
        新增能力: akshare 的 stock_sector_fund_flow_rank()
        Schema: sector_code, sector_name, net_inflow(元), rank
        """
        ...

    def refresh_cache(self, start: str, end: str, workers: int = 4):
        """批量缓存指定日期范围的所有资金流数据"""
        ...
```

**数据目录**: `data_cache/money_flow/{stock,north,sector}/`

**新增adapter方法**:
- `akshare_adapter.py` 加 `get_sector_fund_flow(sector_type)` 包装 `ak.stock_sector_fund_flow_rank()`
- `data/__init__.py` 加 `_API_METHODS` 注册

---

### G2: 板块资金流向 adapter (`akshare_adapter.get_sector_fund_flow`)

**问题**: akshare 有 `stock_sector_fund_flow_rank()` 但 adapter 没包装。

**方案**:

```python
# akshare_adapter.py 新增
def get_sector_fund_flow(
    self, sector_type: str = "industry", date: str | None = None
) -> pd.DataFrame:
    """板块资金流向排名
    
    sector_type: "industry" | "concept"
    返回: sector_code, sector_name, net_inflow, rank, leading_stock
    """
    self._require_available()
    try:
        if sector_type == "industry":
            df = ak.stock_sector_fund_flow_rank(indicator="今日", sector_type="行业资金流向")
        else:
            df = ak.stock_sector_fund_flow_rank(indicator="今日", sector_type="概念资金流向")
        ...
        return df
    except Exception as e:
        log_api_error(f"get_sector_fund_flow({sector_type})", e)
        return pd.DataFrame()
```

---

### G3: ML 模型多元化 (`analysis_v2.ml.models`)

**问题**: 当前 `ml/platform/` 只支持 LightGBM 回归。5个scripts需要XGBoost、分类器、集成。

**方案**:

```python
# 新建: ml/models/__init__.py
# 新建: ml/models/lightgbm.py — 从 model_training.py 提取工厂
# 新建: ml/models/xgboost.py — 新
# 新建: ml/models/sklearn.py — 新 (RF/SVM/LR)
# 新建: ml/models/ensemble.py — 新 (Voting/Stacking)

# 原则: 每个工厂返回 unfitted sklearn-compatible estimator
#       XGBoost 为可选依赖，导入时无 ImportError，调用时检查

# ml/models/xgboost.py
def build_xgb_regressor(
    n_estimators=200, learning_rate=0.05, max_depth=6, random_state=42, **kwargs
):
    try:
        import xgboost as xgb
    except ImportError:
        raise ImportError("需安装 xgboost: uv sync --extra ml")
    return xgb.XGBRegressor(n_estimators=n_estimators, learning_rate=learning_rate,
                            max_depth=max_depth, random_state=random_state, **kwargs)

def build_xgb_classifier(**kwargs):
    ...

# ml/models/sklearn.py
def build_rf_classifier(n_estimators=200, random_state=42, **kwargs):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, **kwargs)

def build_svm_classifier(**kwargs): ...
def build_logistic_classifier(**kwargs): ...

# ml/models/ensemble.py
def build_voting_ensemble(estimators: list[tuple[str, Any]], voting="soft"): ...
def build_stacking_ensemble(estimators: list[tuple[str, Any]], final_estimator=None): ...
```

**已存在的 WalkForwardTrainer** 通过 `model_factory` 参数已支持任意sklearn模型，新工厂直接插入：

```python
trainer = WalkForwardTrainer(config)
results = trainer.run(df, model_factory=build_xgb_regressor, ...)
```

---

### G4: 组合因子优化器 (`analysis_v2.mining.composite_optimizer`)

**问题**: 5个脚本各自实现权重扰动、门控、OLS集成，与GA挖掘无关（GA已完善）。

**方案**:

```python
# 新建: mining/composite_optimizer.py

# ── 权重扰动（纯函数）──
def perturb_weights(
    base_weights: dict[str, float],
    scales: list[float] = (0.8, 1.0, 1.2),
    *, normalize=True, seed=None
) -> list[dict[str, float]]:
    """权重缩放的笛卡尔积，L1归一化"""
    ...

def perturb_weights_random(
    base_weights: dict[str, float],
    n_iterations: int, *, noise=0.15, seed=None
) -> list[dict[str, float]]:
    """随机乘性抖动 ±noise"""
    ...

# ── 组合合成（纯函数）──
def build_composite(
    factor_panels: dict[str, pd.DataFrame],
    weights: dict[str, float]
) -> pd.DataFrame:
    """加权求和，自动对齐 date×symbol 交集"""
    ...

def gated_composite(
    factor_panels: dict[str, pd.DataFrame],
    weights: dict[str, float],
    gate_factor: str,
    gated_factors: list[str],
    *, threshold=0.0, null_when="below"
) -> pd.DataFrame:
    """条件置空门控"""
    ...

# ── OLS 集成（纯函数）──
def ols_ensemble(
    factor_panels: dict[str, pd.DataFrame],
    target: pd.DataFrame,
    *, method="ols", alpha=1.0
) -> dict[str, float]:
    """截面 OLS 回归确定权重"""
    ...

# ── 低相关选择（纯函数）──
def select_low_correlation(
    factor_panels: dict[str, pd.DataFrame],
    ic_scores: dict[str, float],
    *, min_ic=0.02, max_corr=0.70
) -> list[str]:
    """贪心法选低相关高IC子集"""
    ...

# ── 评估（委托 FactorEval）──
def evaluate_composite(
    composite: pd.DataFrame,
    returns: pd.DataFrame,
    *, n_quantiles=5, min_dates=5
) -> dict[str, float]:
    """IC/IR/monotonicity/coverage"""
    ...

# ── 端到端编排（使用 FactorCache）──
def optimize_composite(
    factor_names: list[str],
    base_weights: dict[str, float],
    *, start, end, strategy="perturb",
    train_end=None, gate_factor=None, gated_factors=None,
    n_iterations=100, seed=None
) -> dict[str, Any]:
    """加载面板 → 优化 → 返回最佳权重+评估"""
    ...
```

**复用**: 所有评估函数委托 `FactorEval.ic()`，数据加载用 `FactorCache.get_many()`。

---

### G5: `ak.stock_hk_daily` adapter 方法

**问题**: akshare 港股日线 `stock_hk_daily` 没包装，lixinger 有但需token。

**方案**:

```python
# akshare_adapter.py 新增

def get_hk_stock_daily(
    self, symbol: str, start_date: str | None = None,
    end_date: str | None = None, adjust: str = "qfq"
) -> pd.DataFrame:
    """港股日线数据
    
    使用 ak.stock_hk_daily()，避免依赖 lixinger token。
    symbol: 港股代码（如 '09880'）
    adjust: "qfq" | "hfq" | ""
    返回: date, open, close, high, low, volume, turnover
    """
    self._require_available()
    try:
        df = ak.stock_hk_daily(symbol=symbol, adjust=adjust)
        ...
        return df
    except Exception as e:
        log_api_error(f"get_hk_stock_daily for {symbol}", e)
        return pd.DataFrame()
```

**注册**: `data/__init__.py` 加 `_API_METHODS`。

---

### G6: `ak.stock_zh_a_hist_min_em` 分钟线补全

**问题**: 现有 `get_stock_minute()` 用腾讯API（仅近3日），EM API 可获取历史多日。

**方案**:

```python
# akshare_adapter.py 修改 get_stock_minute()

def get_stock_minute(
    self, symbol: str, date: str | None = None,
    freq: str = "5", source: str = "auto"
) -> pd.DataFrame:
    """股票分钟线
    
    新增 source="em" 时用 ak.stock_zh_a_hist_min_em() 获取历史多日分钟线。
    source="tx" 时用现有腾讯 API（默认，实时行情）。
    source="auto" 时：date<3日前 → em，否则 tx。
    """
    if source == "em" or (source == "auto" and date and 
                          (datetime.now() - pd.to_datetime(date)).days > 3):
        return self._fetch_em_minute(symbol, date, freq)
    return self._fetch_tx_minute(symbol, date, freq)

def _fetch_em_minute(self, symbol: str, date: str, freq: str = "5") -> pd.DataFrame:
    """东方财富分钟线（历史多日）"""
    ak_symbol = self._normalize_symbol(symbol)
    df = ak.stock_zh_a_hist_min_em(symbol=ak_symbol, period=f"{freq}",
                                    start_date=date, end_date=date)
    ...
```

---

### G7: 数据同步概念板块 CLI 计划注册

**问题**: 概念数据 fetcher handler 存在，但 `plans.py` 没有确认为独立 `DownloadPlan`。

**方案**:

```python
# data_download/plans.py

# 核查: 确认 CONCEPT_PLAN 是否已在 DAILY_PLAN 中
# 如果已在, 无需修改
# 如果不在, 添加:

CONCEPT_PLAN = DownloadPlan(
    name="concepts",
    stages=[
        DownloadStage(
            tables=["concept_list"],
            description="概念板块列表",
            batch_size=10,
        ),
        DownloadStage(
            tables=["concept_member"],
            description="概念板块成分股",
            batch_size=5,
        ),
    ],
)

# cli_commands/data.py 的 _cmd_sync 加 choices:
#     "concepts": CONCEPT_PLAN
```

**核查** `DAILY_PLAN` 是否已包含 `concept_list`/`concept_member`。如已包含则跳过。

---

## 实施优先级

| 优先级 | 能力 | 文件 | 预估行数 | 被多少scripts需要 |
|---|---|---|---|---|
| P0 | G4 组合因子优化器 | `mining/composite_optimizer.py` | ~350 | 5 |
| P1 | G1 资金流向统一模块 | `data/money_flow_loader.py` | ~200 | 135 |
| P1 | G2 板块资金流 adapter | `akshare_adapter.py` +1方法 | ~50 | 135 |
| P2 | G3 ML模型多元化 | `ml/models/` 4文件 | ~300 | 5 |
| P2 | G5 港股日线 adapter | `akshare_adapter.py` +1方法 | ~40 | 1 |
| P3 | G6 分钟线补全 | `akshare_adapter.py` 改1方法 | ~40 | 1 |
| P3 | G7 同步计划注册 | `plans.py` + 核查 | ~20 | 80+ |

---

## 约束

1. **不新建包**：single file 能解决的不用 package（G1 这么长也只有一个文件）
2. **不重复包装**：已有 adapter 方法的直接用，只加真正缺失的逻辑
3. **纯函数优先**：G4 大部分函数纯函数，无 I/O 无全局状态
4. **委托已有设施**：G4 评估委托 `FactorEval.ic()`，数据用 `FactorCache`
5. **可选依赖**：XGBoost 为 extras，调用时 raise ImportError

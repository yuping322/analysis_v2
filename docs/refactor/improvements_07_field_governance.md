# I7：`StrategyMeta` 字段治理 + `conditional_factor_sets` 拆分

> 改进对象：v1 主方案 §「字段总览 → StrategyMeta」与 §「P3 → conditional_factor_sets 字段」。
> 状态：草案，2026-07-14 基线。
> 影响阶段：P0 - P3 全部新增字段 / M0.5 新字段补缺。

## 问题陈述

v1 字段总览：13 → 31 字段，硬上限 35。"硬上限 35" 在紧 P3 后就把空间用完，**任何 P4 / 新阶段都无字段可加**。同时：

1. **`conditional_factor_sets: dict[str, dict[str, Any]]`** 嵌套 dict 是反模式：
   - 键集不固定（regime 名字各异：bull/bear/sideways/high_vol 是 4 分支，但 sentiment_cycle 可能 6 分支）；
   - value `dict[str, Any]` 类型不明，IDE / mypy 无法静态检查；
   - 嵌套 `Any` 在 dataclass 中等于"放弃类型保护"。

2. **`regime_cash_gate: dict[str, float]`** 同问题：regime 名是动态字符串，但 v1 阶段 0 守门测试不验证 regime 名是否在合法集合内。

3. **`universe_filter: dict[str, Any]`** 同问题：`exclude_boards: list[str]` 和 `min_listing_days: int` 和 `bm: str` 类型完全不同，全塞 `dict[str, Any]`，跨 commit 改 schema 时无编译期信号。

4. **`directional_weights` / `weights` 双轨**：v1 说"运行时优先 `directional_weights`"，但 `__post_init__` 没自动 sync —— 调用方同时给两个 dict 时 silently 优先 directional。

5. **v1 P0 列了 5 字段，实际还需要 `top_k: int` / `rebalance_days: int` / `min_factors_required: int`**（见 I5 FScoreQuality 审计），P0 实际是 8 字段，不是 5；上限 35 会更早触顶。

6. **`weight_compose: str`** 取值集未固化，"rolling_ic:60d" 用冒号分参 vs "risk_parity" 没参数 —— **字符串协议**形似灵活，但无法在 `__post_init__` 校验。

## 设计目标

- **将嵌套 Any dict 拆为独立 dataclass**：`ConditionalFactorSets` / `RegimeCashGate` / `UniverseFilter` / `WeightComposeSpec`。
- **字段总数**：实际新增 ≥ v1 的 18 项，但目前预算加 5 项 → 实际 23 项（总 36，超 1），上限从 35 提到 **40**（每提升 1 个需 PR 标 ROI）。
- **类型守门进 `__post_init__`**：dataclass 字段自带类型 + 有限取值集在 `__post_init__` 强校验。
- **新字段注册表**进 `_runtime/fields.py`，**字段定义 = 注册即合法**（v1 守门测试规则 3）。
- **`directional_weights` 自动 sync**: 若 `weights` 给 `_weights` 不为空而 `directional_weights` 为空，`__post_init__` 拷贝过来；同时两者都给则报错（除非 `weights_override` 显式标记）。

## 字段拆分方案

### v2 字段集（修订）— **dataclass 节制原则**

> **节制原则（v2 修订）**：v1 草稿提了 6 个新 dataclass 是 speculative abstraction。
> 实际"已知需要"的 dataclass = 2 个：
> - **`WeightComposeSpec`** — `weight_compose: str` 字段被 P0-c1 用到，且需要冒号分参解析（`rolling_ic:60d`），必拆
> - **`ConditionalFactorSets`** — `conditional_factor_sets: dict[str, dict[str, Any]]` 类型在 P3 才用到，但嵌套 Any 在 P1 阶段守门测试就会强制拆
>
> 推迟到 N≥2 个 strategy 实际用到时再拆（commit-level refactor，不跨 P-x 阶段）：
> - `RegimeCashGate`（P1 用）— 等 regime_cash_gate 字段被 ≥2 个 strategy 实际使用后再建 dataclass
> - `UniverseFilter`（P2 用）— 同上
> - `DualThreshold`（P3 用）— 同上
> - `ConditionalBranch`（ConditionalFactorSets 内部用）— 与 `ConditionalFactorSets` 同时落地，不延后
>
> N=1 时仍用 `dict[str, Any]` + 守门测试 schema fixture 校验；
> N≥2 时再做 dataclass 化。**N 阈值由守门规则 10 守门**。

### 字段上限治理（teeth）— **consolidate-before-add 原则**

> **替换 v1 草稿"扩 1 PR 标 ROI"**——这是 v1 35→40 通胀的同款程序，无 governance 实际效果。
> v2 改为：**加 1 字段必须先整合 0.5 字段**（即 net add ≤ 0.5 / 阶段）。
>
> 具体规则：
> 1. 每次 StrategyMeta 字段增改 PR，必须在 PR 描述列出"被 deprecated / 删除的字段清单"
> 2. `test_strategy_meta_field_registration`（规则 3 v2）拒绝 `_DEPRECATED` 字段保留在 dataclass 中
> 3. P-x commit 净增字段数 = (新增 - 弃用) ≤ ceil(本阶段允许上限 × 0.5)
> 4. 字段上限从 35 → **42**（实测 v2 总数 38，余量 4）
> 5. 上限到达 42 时，**强制"先弃用 1 字段再加 1 字段"**（不再是"加 1 标 ROI"）

### v2 字段集（修订）

```python
@dataclass
class WeightComposeSpec:
    """weight_compose 字段的拆出类型"""
    op: str  # "equal" | "ic_weighted" | "ir_weighted" | "rolling_ic" | "risk_parity" | "inverse_vol"
    window: int = 60  # rolling_ic 专用
    min_periods: int = 20
    clip_ic: float = 0.05

    @classmethod
    def parse(cls, s: str) -> "WeightComposeSpec":
        """解析 'rolling_ic:60d' 这种字符串为 Spec"""
        if not s:
            return cls(op="equal")
        if ":" in s:
            base, params = s.split(":", 1)
            ...
        return cls(op=s)


@dataclass
# v1 草稿的 ConditionalBranch / RegimeCashGate / UniverseFilter / DualThreshold 已删除
# （见 v2 节制原则；推迟到 N≥2 个 strategy 实际使用时再拆）
_PLACEHOLDER_DATACLASSES_REMOVED = """
原 v1 草稿定义的 4 个 dataclass 已被 v2 节制原则推迟：
  - ConditionalBranch: 与 ConditionalFactorSets 同步落地（M1 P0-c1 之后 + 等 P3 首用时）
  - RegimeCashGate: 推迟到 P1 第二个 strategy 用到时
  - UniverseFilter: 推迟到 P2 第二个 strategy 用到时
  - DualThreshold: 推迟到 P3 第二个 strategy 用到时
"""


@dataclass
class ConditionalFactorSets:
    condition_key: str  # "regime" | "sentiment_cycle" | "market_state"
    condition_provider: str  # FQ function name
    branches: dict[str, ConditionalBranch]
    hysteresis_days: int = 0
    cross_section: bool = False  # True 表示按 (date, symbol) dispatch
    chunk_days: int = 60  # cross_section chunk 大小
    
    def __post_init__(self):
        if not self.branches:
            raise ValueError("branches 不能为空")
        if self.condition_key not in ("regime", "sentiment_cycle", "market_state"):
            raise ValueError(f"condition_key {self.condition_key!r} 未注册")


@dataclass
# （RegimeCashGate / UniverseFilter / DualThreshold 见 _PLACEHOLDER_DATACLASSES_REMOVED）
```

### StrategyMeta 修订（v2 字段集）

```python
@dataclass
class StrategyMeta:
    # 基础元信息（v1 不变）
    name: str
    display: str = ""
    group: str = ""
    description: str = ""
    factors_needed: list[str] | None = None
    holding_periods: list[str] | None = None
    version: str = "1.0.0"
    strategy_class: str = ""
    author: str = ""
    tags: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    status: str = "active"
    stop_loss_config: dict[str, Any] | None = None
    
    # P0 壳化核心（8 字段，v1 列了 5 + 实际需要 3）
    weights: dict[str, float] = field(default_factory=dict)
    directional_weights: dict[str, float] = field(default_factory=dict)
    negate_factors: list[str] = field(default_factory=list)
    cross_section_weighting: str = "equal"  # 替代 v1 的 weighting，避开 V4Config.weighting
    standardize: str = "raw"  # "raw" | "zscore" | "rank_pct"
    weight_compose: WeightComposeSpec = field(default_factory=WeightComposeSpec)
    top_k: int = 30  # 新增（v1 未列）
    rebalance_days: int = 5  # 新增
    min_factors_required: int = 2  # 新增
    
    # P1 regime + 动态权重
    regime_func: str = ""
    regime_cash_gate: RegimeCashGate | None = None
    regime_hysteresis_days: int = 0
    dynamic_weight_fn: str = ""
    dynamic_weight_window: int = 60
    dynamic_weight_min_days: int = 30
    
    # P2 universe + 风控阀门
    universe_filter: UniverseFilter | None = None
    industry_cap_pct: float = 0.0
    industry_provider: str = ""
    breadth_gate: dict[str, Any] = field(default_factory=dict)  # 仍 dict（4 档阈值集）
    near_limit_up_filter: float = 0.0
    calendar_cash_months: list[int] = field(default_factory=list)
    
    # P3 conditional + event + ML
    conditional_factor_sets: ConditionalFactorSets | None = None
    event_detector: str = ""
    event_params: dict[str, Any] = field(default_factory=dict)
    dual_threshold: DualThreshold | None = None
    ml_score_provider: str = ""
    
    def __post_init__(self):
        # v1→v2 迁移：拒绝 silent coerce
        if isinstance(self.weight_compose, str) and self.weight_compose != "":
            raise TypeError(
                "StrategyMeta(weight_compose=str) 已废弃；"
                "改用 StrategyMeta(weight_compose=WeightComposeSpec.parse('...'))。"
                "在 registry 层统一升级，不在 __post_init__ 静默转。"
            )
        if isinstance(self.conditional_factor_sets, dict):
            raise TypeError(
                "StrategyMeta(conditional_factor_sets=dict) 已废弃；"
                "改用 StrategyMeta(conditional_factor_sets=ConditionalFactorSets(...))。"
                "升级脚本在 tools/upgrade_strategy_meta_v1_to_v2.py（M0-c2 一并落地）。"
            )
        # directional_weights / weights 自动 sync
        if self.directional_weights and self.weights:
            raise ValueError(
                "directional_weights 与 weights 不可同时非空；"
                "迁移期请显式 weights=... 之后只填 directional_weights"
            )
        if not self.directional_weights and self.weights:
            self.directional_weights = dict(self.weights)
        # factors_needed fallback 含 negate_factors
        if self.factors_needed is None:
            self.factors_needed = list(self.directional_weights.keys())
        if self.holding_periods is None:
            self.holding_periods = ["5d", "10d", "20d"]
        # 校验 cross_section_weighting
        if self.cross_section_weighting not in ("equal", "zscore", "rank_pct"):
            raise ValueError(...)
```


### 字段数对照（v2 修正后）

> **基线修正（v2 起草时漏查 `config.py:36-57`）**：实际 `StrategyMeta` 现有 **16 字段**，
> 清单：`name` / `display` / `group` / `weights` / `description` / `factors_needed` / `holding_periods` /
> `version` / `strategy_class` / `author` / `tags` / `config` / `created_at` / `updated_at` / `status` / `stop_loss_config`。
> v1 用 "13" 是早期口径（漏 `tags` / `config` / `stop_loss_config`），v2 接受后整张表全部错位。
> 修正后 v1 = 16+5+5+5+4 = **35**（v1 自身余量 0，是 v1 设计缺陷），v2 = 16+8+5+5+4 = **38**。
> 硬上限从 35 → **42**（不是 40）；守门规则 `test_field_count_under_cap` 阈值同步改 42，余量 4 留给 P4 / M4.5 调研。

> **基线修正（v2 起草时漏查 `config.py:36-57`）**：实际 `StrategyMeta` 现有 **16 字段**，
> 清单：`name` / `display` / `group` / `weights` / `description` / `factors_needed` / `holding_periods` /
> `version` / `strategy_class` / `author` / `tags` / `config` / `created_at` / `updated_at` / `status` / `stop_loss_config`。
> v1 用 "13" 是早期口径（漏 `tags` / `config` / `stop_loss_config`），v2 接受后整张表全部错位。
> 修正后 v1 = 16+5+5+5+4 = **35**（v1 自身余量 0，是 v1 设计缺陷），v2 = 16+8+5+5+4 = **38**。
> 硬上限从 35 → **42**（不是 40）；守门规则 `test_field_count_under_cap` 阈值同步改 42，余量 4 留给 P4 / M4.5 调研。

## 字段命名规范化

1. **`weighting` → `cross_section_weighting`**：避免与 `V4Config.weighting` 冲突（`config.py:71`）。
2. **`weight_compose` 拆为 `WeightComposeSpec`**：字符串协议仍受支持（`WeightComposeSpec.parse("rolling_ic:60d")`），但运行时是 dataclass。
3. **`conditional_factor_sets` 拆为 `ConditionalFactorSets`**：dataclass 强类型 + 单分支 `ConditionalBranch`。
4. **`regime_cash_gate` 拆为 `RegimeCashGate`**： emotionally same as v1 dict 但 key/value 校验。
5. **`universe_filter` 拆为 `UniverseFilter`**：subclass 而非 `dict[str, Any]`。

## 字段注册表（_runtime/fields.py）

```python
# analysis_v2/strategies/_runtime/fields.py
"""StrategyMeta 新字段注册表 + 校验。

** 每个 P-x 阶段新增字段必须在此登记 + 加单元测试 **.
"""
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class FieldSpec:
    name: str
    type: type  # 期望类型
    default: Any
    validator: Callable[[Any], None]  # 校验函数
    added_in_phase: str  # "P0" / "P1" / ...
    description: str


_FIELD_REGISTRY: list[FieldSpec] = []


def register_field(spec: FieldSpec) -> None:
    _FIELD_REGISTRY.append(spec)


def get_fields_in_phase(phase: str) -> list[FieldSpec]:
    return [f for f in _FIELD_REGISTRY if f.added_in_phase == phase]


def all_registered_fields() -> list[str]:
    return [f.name for f in _FIELD_REGISTRY]


# === P0 fields ===
register_field(FieldSpec(
    name="directional_weights", type=dict, default={},
    validator=lambda v: all(isinstance(k, str) and isinstance(val, (int, float))
                              for k, val in v.items()),
    added_in_phase="P0",
    description="因子 → 权重（含负值）"
))
register_field(FieldSpec(name="negate_factors", type=list, default=[],
    validator=lambda v: all(isinstance(x, str) for x in v),
    added_in_phase="P0", description="反向因子名列表"))
register_field(FieldSpec(name="cross_section_weighting", type=str, default="equal",
    validator=lambda v: v in ("equal", "zscore", "rank_pct"),
    added_in_phase="P0", description="横截面标准化方式"))
register_field(FieldSpec(name="standardize", type=str, default="raw",
    validator=lambda v: v in ("raw", "zscore", "rank_pct"),
    added_in_phase="P0", description="算子内标准化"))
register_field(FieldSpec(name="weight_compose", type=WeightComposeSpec,
    default=WeightComposeSpec(),
    validator=lambda v: isinstance(v, WeightComposeSpec),
    added_in_phase="P0", description="权重合成算子"))
register_field(FieldSpec(name="top_k", type=int, default=30,
    validator=lambda v: isinstance(v, int) and 1 <= v <= 1000,
    added_in_phase="P0", description="选股 top-k"))
register_field(FieldSpec(name="rebalance_days", type=int, default=5,
    validator=lambda v: isinstance(v, int) and 1 <= v <= 252,
    added_in_phase="P0", description="调仓间隔"))
register_field(FieldSpec(name="min_factors_required", type=int, default=2,
    validator=lambda v: isinstance(v, int) and v >= 1,
    added_in_phase="P0", description="最少可用因子数"))

# === P1 fields ===
# ...


def validate_meta(meta: StrategyMeta) -> list[str]:
    """对 StrategyMeta 跑所有字段 validator，返回错误清单."""
    errors = []
    for spec in _FIELD_REGISTRY:
        val = getattr(meta, spec.name, None)
        try:
            if not spec.validator(val):
                errors.append(f"{spec.name}: validator returned False (val={val})")
        except Exception as e:
            errors.append(f"{spec.name}: validator raised {e}")
    return errors
```

## 守门测试规则升级

`tests/strategies/test_strategy_shell_rules.py` 规则 3 改为：

```python
def test_strategy_meta_field_registration():
    """StrategyMeta 新增字段必须在 _runtime/fields.py 登记（rules 3 v2）"""
    from dataclasses import fields as dc_fields
    from analysis_v2.strategies.config import StrategyMeta
    from analysis_v2.strategies._runtime.fields import all_registered_fields
    
    meta_fields = {f.name for f in dc_fields(StrategyMeta)}
    registered = set(all_registered_fields())
    # P0-P3 字段必须全部 register
    missing = meta_fields - registered - _BASE_FIELDS  # _BASE_FIELDS 列表里有的不算
    assert not missing, f"以下 StrategyMeta 字段未在 _runtime/fields.py 登记: {missing}"
```

新增规则 9：

```python
def test_field_count_under_cap():
    """StrategyMeta 总字段数 <= 42（hard cap，I7 v2 修订）"""
    from dataclasses import fields as dc_fields
    from analysis_v2.strategies.config import StrategyMeta
    n = len(dc_fields(StrategyMeta))
    assert n <= 42, f"StrategyMeta 字段数 {n} 超 42 上限，按 I7 扩限需 PR（先弃用 1 才能加 1）"
```

新增规则 10：

```python
def test_no_dict_str_any_for_known_fields():
    """禁止在 StrategyMeta 第一级用 dict[str, Any] 表达已知 schema 字段"""
    from dataclasses import fields as dc_fields
    from analysis_v2.strategies.config import StrategyMeta
    forbidden = {
        "conditional_factor_sets", "regime_cash_gate",
        "universe_filter", "weight_compose", "dual_threshold",
    }
    for f in dc_fields(StrategyMeta):
        if f.name in forbidden:
            # 检查类型不是 dict[str, Any]
            assert not (f.type is dict or "dict" in str(f.type).lower()), (
                f"{f.name} 不得用 dict[str, Any]，按 I7 拆为独立 dataclass"
            )
```

## 兼容性

- `weight_compose="rolling_ic:60d"` **字符串形式仍受支持**（`__post_init__` 调用 `WeightComposeSpec.parse`）。
- `conditional_factor_sets={"condition_key": "regime", ...}` dict 形式仍受支持。
- 107 个现有 `StrategyMeta(...)` 调用零修改（所有新字段都有 default）。
- `analysis_v2/strategies/registry.py:79+` 等位置可继续用字符串形式声明。

## 风险与缓解

| 风险 | 缓解 |
|---|---|
| `__post_init__` 校验失败时退化为按 v1 字符串 silent path | `validate_meta()` 在守门规则运行 → 任何 silent 校验都会被 CI 抓 |
| 107 个现 `StrategyMeta` 调用中混用 dict 形 / str 形 | `__post_init__` 自动 coerce；测试规则 10 强校验新版本不回退到 `dict[str, Any]` |
| 拆出 5 个 dataclass 增加 import 复杂度 | 用 `StrategyMeta` 字面量时直接 import；改 import 不改用法 |
| `WeightComposeSpec.parse("rolling_ic:60d")` 解析逻辑错误 | 单测 `test_weight_compose_spec_parse` 覆盖 4 形态（"equal"/"ic_weighted"/"rolling_ic"/"rolling_ic:60d"） |
| 字段上限提到 40 还是会触顶 | 字段上限设计：每提升 1 PR 强写 ROI + 替代成本评估 |

## 取舍记录

- **不拆 `StrategyMeta` 为多个 dataclass**：v1 已说明分包会破坏 107 个 `_LEGACY_META` 兼容，本方案保留单 dataclass。
- **不强制 YAML/JSON schema**：策略声明继续用 Python 字面量，类型注解 + `__post_init__` 已经够强。
- **不补 `weight_compose_compatible_with_dynamic_weight_fn()` 互斥校验到 dataclass**：跨字段冲突在 `tests/strategies/test_field_conflicts.py` 测试集中处理，不在 `__post_init__` 中固化（避免策略组合灵活性丧失）。

## 阶段验收

- M0 commit 1 落 `_runtime/fields.py` 骨架 + `WeightComposeSpec.parse` 单测。
- M1 P0 commit 1 起所有新 dataclass（`ConditionalBranch`/`ConditionalFactorSets`/`UniverseFilter`/`RegimeCashGate`/`DualThreshold`）骨架到位、单测覆盖。
- M0 commit 起测试规则 9 / 10 开启。

> **基线修正（v2 起草时漏查）**：`StrategyMeta` 实际现有 16 字段（见 `config.py:36-57`），
> 字段清单：`name` / `display` / `group` / `weights` / `description` / `factors_needed` / `holding_periods` /
> `version` / `strategy_class` / `author` / `tags` / `config` / `created_at` / `updated_at` / `status` / `stop_loss_config`。
> v1 用 "13" 是早期口径（漏 `tags` / `config` / `stop_loss_config` 等），v2 接受此错误基线导致后续算式全错位。
> 修正后 v1 = 16+5+5+5+4 = **35**，v2 = 16+8+5+5+4 = **38**；硬上限从 35 → **42**。

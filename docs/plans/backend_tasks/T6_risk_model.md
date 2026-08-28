# T6 · 风险模型 (B, Σf, Δ)

> **依赖**: T5（行业分类） | **可并行**: 与 T7/T8/T9 并行 | **规模**: L | **层**: Layer 1
> **一句话**: 补上风险模型的生产端——消费端早就在了，产出物的形状被它的入参定死。

---

## 1. 问题

`analysis_v2/backtesting/risk_decomp.py:71` 定义了消费端：

```python
def factor_risk_decomposition(
    weights, factor_loadings, factor_cov, specific_risk
) -> dict:
    """Factor risk = w' B Σf B' w ；Specific risk = w' Δ w"""
```

三个入参里，**只有 `factor_loadings` 有生产者**（`factors/barra.py` 的十因子暴露）。`factor_cov` 与 `specific_risk` 全仓库无任何地方产出。

**连锁后果**：
- 无法预测跟踪误差 → 无法做 TE 约束（龙旗红利指增 TE ≤1.5%）；
- 无法把风格暴露标准化到 σ 口径 → 九家的 ±0.1σ ~ ±0.7σ 约束无法表达；
- 无法拆分风格收益与特异收益 → 算不出 Pure Alpha 占比；
- **T4 的大规模求解也依赖它**：n≈5000 的 QP 必须用 `Σ = BΣfBᵀ + Δ` 的因子结构展开，没有因子结构就没有可解的优化。

---

## 2. 目标与非目标

**目标**：产出 `RiskModel(exposures, factor_cov, specific_risk)` 三元组，形状与 `risk_decomp` 入参严格一致；支持多模型注册。

**非目标**
- 不做自研风格因子的研究（框架支持即可，具体因子另议）；
- 不做多市场（只做 A 股）；
- 不做分钟频风险模型。

---

## 3. 设计

完整算法见 `docs/design/alpha_backend_detailed_design_20260820.md` §3。此处给实施要点。

### 3.1 数据结构

```python
@dataclass(frozen=True)
class RiskModel:
    date: pd.Timestamp
    exposures: pd.DataFrame      # B: (n×k) index=symbol, columns=factor
    factor_cov: pd.DataFrame     # Σf: (k×k) 日频协方差
    specific_risk: pd.Series     # Δ 对角线，标准差口径，日频
    factor_returns: pd.Series | None = None
    meta: dict[str, Any] = field(default_factory=dict)
```

**口径写死在契约里**（避免歧义）：`specific_risk` 存**标准差**不是方差；`factor_cov` 存**日频**，年化在消费端做。

### 3.2 三步流水线

```
Step 1  B 矩阵
  因子集 = barra.py 十风格 + IndustryProvider 行业哑变量 + 国家因子 + 自建风险因子
  自建风险因子按 FactorBase 写、打 risk_factor 标签、走同一 FactorRegistry（不另起体系）
  标准化顺序（不可换）：去极值(MAD) → 行业内中位数填充 → 市值加权去均值 + 等权标准差
  行业哑变量不标准化
  共线性：保留国家因子 + 施加"行业因子市值加权和为 0"的约束

Step 2  因子收益 f_t（横截面 WLS）
  r_t = B_{t-1} · f_t + u_t
  ⚠ 用 t-1 的暴露配 t 日收益——这是全流程最容易写错、且错了很难发现的一处
  权重 = sqrt(市值)
  设计矩阵复用 evaluation/neutralization.py:145 _build_design_matrix
  输出：factor_returns 面板 + 残差面板 u

Step 3a  Σf
  ① EWMA 协方差（波动与相关分设半衰期：波动短、相关长）
  ② Newey-West 自相关调整（日频因子收益普遍有一阶自相关，不修正会低估长周期风险）
  ③ 特征值调整（蒙特卡洛偏误修正）—— 必需项，理由见 §3.3

Step 3b  Δ
  ① 残差波动 EWMA
  ② 结构化模型：log(σ_u) ~ 市值 + 流动性 + 行业，填补样本不足的股票
  ③ 贝叶斯收缩：向同市值分组均值收缩，强度与样本量反相关
```

### 3.3 为什么特征值调整是必需项

QP 优化器会系统性地在协方差矩阵**最小特征值方向上超配**——这是它"吃掉"估计误差的数学必然。不做修正的结果是：**优化出的组合预测 TE 稳定低于实际 TE**，衍复那种"跟踪误差控制在 1.5% 以内"的承诺根本无法兑现。

修正方法：用估计的 Σf 生成模拟因子收益 → 重新估计 → 比较特征值 → 得到偏误因子 → 放大被低估的特征值方向。

### 3.4 多模型注册

```python
class RiskModelRegistry(Registry):    # core/registry.py::Registry 子类，与 FactorRegistry 同款
    _items: dict[str, RiskModelSpec] = {}
```

注册项：`barra_cn`（标准风格 + 中信一级）、`inhouse_v1`（自研因子集）。

**口径折算**（衍复做法：自研模型控制，Barra 口径对外报告）不是新机制——同一组合用两个模型各算一次，输出一张对照表。

### 3.5 落位

`analysis_v2/factors/risk_model/` —— Layer 1 计算层，被 Layer 2 的 backtesting 消费，符合 ADR-0003 单向依赖。

---

## 4. 实施步骤

1. 定义 `RiskModel` 数据类 + 契约校验器；
2. Step 1 暴露矩阵组装与标准化 → 单测（标准化后市值加权组合暴露 ≈ 0）；
3. Step 2 WLS 回归 → 单测（合成数据下能还原已知因子收益）；
4. Step 3a Σf 三步 → 每步独立单测；
5. Step 3b Δ 三步 → 独立单测；
6. `RiskModelRegistry`；
7. 偏误检验（验收核心）。

---

## 5. 验收判据

| # | 检查 | 判据 |
|---|---|---|
| 1 | 契约对接 | 三元组直接喂进 `risk_decomp.factor_risk_decomposition` 不报错，输出各项非负 |
| 2 | **偏误检验** | 对历史组合序列计算 `实际收益 / 预测波动` 的标准化残差，**样本标准差 ∈ [0.9, 1.1]**（>1.1 说明低估风险，<0.9 说明高估） |
| 3 | 特征值调整有效性 | 关闭调整时判据 2 的标准差显著 > 1；开启后落入区间 |
| 4 | 无前视 | Step 2 用 t-1 暴露的单测：构造 t 日暴露跳变的数据，断言回归用的是跳变前的值 |
| 5 | 标准化正确 | 标准化后，市值加权组合在各风格因子上的暴露 ≈ 0（误差 < 1e-6） |
| 6 | 经济合理性 | 抽查市场大跌日，Beta 因子收益为负；小盘占优日，Size 因子收益为负 |

判据 2 是这个任务真正的通过线——其余都是过程检查。

---

## 6. 测试计划

- **合成数据测试**：用已知的 B、f、u 生成收益，跑完整流水线，断言能还原 f 与 σ_u；
- **前视测试**（判据 4）；
- **标准化不变量测试**（判据 5）；
- **偏误检验**（判据 2）作为一个可重复运行的评估脚本，不是一次性检查；
- **契约测试**：`RiskModel` 三元组形状与索引对齐。

---

## 7. 风险与回滚

| 风险 | 应对 |
|---|---|
| **Step 2 的前视错误** | 最危险的一处，且错了性能反而"更好"。判据 4 专门守它，且 code review 时重点看 |
| 特征值调整的蒙特卡洛开销大 | 可按周更新调整系数，不必每日重算 |
| 数据不足导致 Δ 估计不稳 | 结构化模型 + 收缩就是为此设计 |
| 偏误检验不通过 | 按顺序排查：先查前视 → 再查标准化 → 再调 EWMA 半衰期 → 最后调特征值修正强度 |

**回滚**：纯新增模块，不影响既有路径。

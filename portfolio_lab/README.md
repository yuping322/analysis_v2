# portfolio_lab

**本包即将迁出到独立项目。不要新增对它的依赖。**

## 这里是什么

按 [ADR-0014](../docs/adr/0014-single-strategy-scope.md)，`analysis_v2` 的定位收敛为
**单策略研究平台**（因子 → 分数 → 权重 → 收益）。组合构建层的能力——
约束求解、风险模型、因子归因、均值方差优化——属于产品化范畴，不在该定位内。

它们没有被删除，而是整体搬到这里等待迁出：

| 目录 | 原位置 | 内容 |
|---|---|---|
| `portfolio/` | `analysis_v2/backtesting/portfolio/` | ConstraintSet + PortfolioBuilder（QP 求解器） |
| `risk_model/` | `analysis_v2/factors/risk_model/` | B / Σf / Δ 三件套 |
| `optimization.py` | `analysis_v2/backtesting/optimization.py` | MVO / 风险平价 / Black-Litterman |
| `attribution.py` `attribution_report.py` | `analysis_v2/backtesting/` | 多期因子归因链 |
| `diagnostics.py` | `analysis_v2/backtesting/holdings_diagnostics.py` | 持仓结构诊断 |
| `ml_portfolio/` | `analysis_v2/ml/platform/components/portfolio/` | ml 侧 QP 组件包装 |

## 依赖规则

```
analysis_v2  ←──（允许）──  portfolio_lab
analysis_v2  ──✗ 禁止 ✗──→  portfolio_lab
```

反向依赖由 `tests/test_architecture.py::test_no_portfolio_lab_import` 强制。

## 测试

`portfolio_lab/tests/` 不在主 CI 的 `testpaths`（`pyproject.toml:149` 限定为 `tests`）内。
单独跑：

```bash
uv run python -m pytest portfolio_lab/tests -q -o addopts=""
```

## 设计背景

- `docs/adr/0014-single-strategy-scope.md` — 定位与范围
- `docs/design/single_strategy_consolidation_design_20260901.md` — 划分理由
- `docs/design/alpha_backend_detailed_design_20260820.md` — 这批代码原本的设计（§3/§4/§6）

# Admission-side Cascade Open Questions

> **状态**: 待回传 | **类别**: 调研 | **创建**: 2026-07-24
> **上游**: `docs/research/cascade_lr_v1_1_20260724.md`
> **消费方**: short-alpha-admission 侧 Cascade 维护者

## 背景

analysis_v2 侧按照 `docs/research/regime_activation_signal_ammo_20260723.md`
§5 复现了 Cascade LR 模型并做了一次 v1.1 迭代。v1.0 的 4 个 known deviation cause
中有两个无法在 analysis_v2 侧自行解决，需要 admission 侧回传信息：

1. **目标变量定义未知**
2. **上游特征口径未知**

## 1. 目标变量定义

当前在 analysis_v2 侧的做法（v1.0 和 v1.1 都如此）：`forward 20-day CSI1000
equal-weight return > 0 (binary)`。

v1.1 sweep 显示**目标定义从 20d 改为 5d 是最大的单杠杆改进**（v1.1d:
test AUC 从 0.434 跳到 0.546，gap 从 0.274 缩到 0.197）。

**需要 admission 侧回答的问题**：
- Cascade 在 admission 侧的真实目标变量：forward return horizon 是多少？
- 是 CSI1000（等权）还是沪深300 还是其他指数？
- 是 binary（>0）还是 ternary（>threshold / <threshold → on/off）还是 continuous？
- 目标窗口是否固定，还是按 regime 适配（例如高波动用短窗口）？

**建议**：如果 admission 侧内审发现目标变量确实是 5d（或更短），可以直接用
v1.1d 的系数而不用跑 full v1.1f sweep。v1.1d 只有 target 改动（L2 C=1.0，
完全不在 OOS 上调优），更适合做 production base。

## 2. 上游特征口径

v1.0/1.1 的 12 个特征中只有 2 个是 plan 明文指定的（CSI1000 替代 CSI300、
atr_ratio 用短/长波动率比值代理）。剩余 10 个特征（如 momentum_5d_minus_20d、
amount_change_ratio 等）是凭 JIA 猜测重建的。

L1 （v1.1f）自行把 12 个特征筛到了 3 个（atr_ratio、cross_asset_composite、
market_breadth_ad_ratio），说明 9 个特征在 A 股择时上几乎无用——但这可能是
"重建偏差"：我们重建的特征本来就没对。

**需要 admission 侧回答的问题**：
- 上游 12 个特征的完整列表和定义（最好是代码级的 link 或 docstring）？
- 特别是 `momentum_5d_minus_20d` 是用哪条序列的收益？我们的实现是
  CSI1000 伪代理。上游是否用的不同序列？
- `amount_change_ratio`：是否用全 A 成交额而非 CSI1000 成交额？
- 上游的 `self_reported_AUC = 0.82` 是在哪个样本内外算的？

## 3. Delivery 路径

| 制品 | 位置 | 状态 |
|---|---|---|
| v1.0 artifact | `data_cache/calibration/cascade_lr_v1.json` | FROZEN_WITH_OOS_FAILURE |
| v1.1f artifact | `data_cache/calibration/cascade_lr_v1.1.json` | **FROZEN** |
| v1.1d artifact | （未独立冻结，sweep report 可查） | 建议 admission 审阅后决定 |
| Sweep report | `.../p3v11_20260724_102112_34b02f/` | 含 7 变体对比表 |
| 上游计划 | `docs/research/cascade_lr_v1_1_20260724.md` | |

## 4. 诚实声明

- analysis_v2 侧**不部署到 short-alpha 仓库**（per plan §5）。产物全部留在
  data_cache/。admission 侧需要自行 review 系数后再落地。
- v1.1f 是 on-policy sweep 选出的：看了 test 集结果才选的组合。下游应该按
  plan §8 精神加注 "selection bias" flag。

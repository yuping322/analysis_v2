# Plugins 总览：为什么需要代码/模型，而非表达式

## 表达式能做什么

表达式引擎（如 `factors/expression/`）擅长**静态截面变换**：

```
factor = rank(-roc(close, 20))                              # 20 日反转
factor = rank(roe_ttm) + rank(gross_profit_margin)           # 质量组合
factor = rank(close / sma(close, 60))                        # 均线偏离
```

这些可以表达所有**已知公式的确定性组合**：算术运算、截面排名/标准化、行业中性化。够快、够简单。

## 表达式做不到的 5 类事

### 1. 参数依赖于数据的算法（统计/计量模型）

```
ARIMA/SARIMAX/GARCH 拟合 → 提取残差/系数作为信号
                   ↓
需要: 滚动窗口 MLE 估计, 收敛检查, fallback 逻辑
```

表达式没有"对每只股票滚动拟合一个模型并提取参数"的原语。`ts_boll_breakout.py` 的 ARIMA 标准化残差、`ts_ema_macd_combo.py` 的 SARIMAX 趋势-风险权衡，本质是：**用统计模型压缩时间序列信息为一个数值**，这没法写成 `roc(close,20)`。

### 2. 图结构 / 关系传播

```
股票间收益相关性 → 构图 → 随机游走 → 共现 SVD 嵌入
                        ↓
需要: networkx 图对象, 遍历, 矩阵分解
```

`gnn_industry_neighbor.py` 的 DeepWalk 嵌入和 `gnn_supply_chain_proxy.py` 的标签传播，核心是**"某只股票的值取决于它邻居的值"**。表达式引擎只处理 (date, symbol) 的独立计算，没有"邻居"概念。

### 3. 强化学习 / 序列决策

```
状态 (动量bin, 波动率bin) → Q 表迭代 → 最优动作值
                        ↓
需要: 离散化, ε-贪心, TD 更新, 多 episode 训练
```

`rl_q_weight_momentum.py` 的 Q-learning 输出的是**某状态下最优动作的预期累积收益**，是一个通过试错学习到的值函数。表达式没有"状态-动作-奖励"的循环概念。

### 4. 自监督 / 表征学习

```
滑动窗口收益 → 字典学习/对比增强 → 低维表征
                        ↓
需要: 矩阵分解, 随机增强, 重构误差
```

`ssl_ae_impute.py` 的稀疏编码重构残差和 `ssl_ts2vec_window.py` 的对比 PCA，本质是**从数据自身学习有用的压缩表征**，而非使用预定义公式。

### 5. 组合优化 / 因果推断

```
Black-Litterman: τΣ⁻¹ + P'Ω⁻¹P 的矩阵求逆
CVaR 优化:    scipy.optimize.minimize 带约束
HTE:          OLS 交互项系数的滚动估计
                        ↓
需要: 线性代数库, 约束优化器, 统计检验
```

`opt_black_litterman_proxy.py`、`opt_mean_cvar_proxy.py`、`causal_hte_xs_vol.py` 的输出依赖于**全局协方差矩阵求逆或约束规划**，表达式无法表达跨资产的联合优化。

## 总结

| 不能表达的原因 | 典型插件 | 替代方案 |
|---|---|---|
| 滚动拟合统计模型 | 01, 07, 10, 14 | 无（需 MLE） |
| 图遍历与传播 | 03 | 无（需图数据结构） |
| 试错学习（RL） | 04 | 无（需环境交互） |
| 自监督表征学习 | 05 | 无（需矩阵分解增强） |
| 组合优化 / 因果 | 06, 16 | 无（需约束求解/协方差阵） |
| LLM / 外部数据桥接 | 08 | CSV 桥接（已有） |
| 强度合成 / 符号回归 | 09, 11, 12 | 无（需随机模拟/演化算法） |
| 拓扑数据分析 | 13 | 无（需持久同调） |
| 频域分析 | 15 | 可用信号处理包（但表达式无 FFT 原语） |

这些插件覆盖了**表达式引擎的语义盲区**：时间序列模型、图结构学习、强化学习、自监督表征、组合优化、因果推断。每一个都需要**控制流（循环/条件/fallback）+ 第三方库（statsmodels/networkx/scipy.optimize/sklearn）**的组合能力，这是纯表达式 DSL 不可能实现的。

## 插件契约（Plugin Contract）

`plugins/` 是**因子插件目录**，不是随意实验区。`FactorRegistry.auto_discover()`
（`factors/base.py`）默认扫描本目录树，通过 `mining/plugin.py` 的扫描逻辑加载。

一个合法插件必须满足：

1. **注册装饰器**：用 `@register_plugin(name, direction=..., description=..., **default_params)`
   （来自 `analysis_v2.mining.plugin`）装饰一个产出函数。`name` 全局唯一，
   `direction` 建议使用所在编号目录名（如 `"01_time_series"`）。
2. **产出函数签名**：`fn(panel, **params) -> pd.DataFrame | None`。
   - `panel` 提供 `column_wide(col)` 等访问接口（date × symbol 宽表）；
   - 返回 date × symbol 的因子值宽表；数据不足时返回 `None`（不要抛异常）。
3. **无副作用**：不写文件、不改全局状态；数据只从 `panel` 参数获取。
4. **依赖自包含**：第三方库 import 放在函数内部或做好 ImportError 降级，
   缺依赖时插件跳过而不是让 auto_discover 崩溃。

不满足契约的实验代码请放 `plugins/_examples/` 或移出本目录。

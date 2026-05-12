# 代码问题报告（验证后精简版）

**检查时间**: 2026-05-12
**验证方式**: 源码交叉验证，仅保留确认真实的问题

---

## P0 — 运行时错误（必须立即修复）

### 1. `sharp_1` vs `sharpe_1` AttributeError

- **文件**: `timing_engine/signal_validator.py:481`
- **问题**: `CalibrationEntry` 数据类字段是 `sharp_1`（无 e），但 `print_calibration()` 格式化字符串使用了 `r.sharp_1`（有 e）。调用即 `AttributeError` 崩溃。
- **原因**: 两个数据类拼写不一致：`SignalForwardStats` 用 `sharpe_1`（有 e），`CalibrationEntry` 用 `sharp_1`（无 e）。交叉引用时出错。

### 2. TailRiskSignal 未来函数

- **文件**: `signals/volatility_signals.py:433-435`
- **问题**: 检测到尾部下跌后，用 `future_returns = daily_returns.iloc[i+1:lookahead]` 确认反转信号才生成，典型 look-ahead bias。
- **修复**: 去掉未来收益确认逻辑，仅凭当期 z-score 阈值生成信号。

---

## P1 — 影响结果准确性

### 3. GA 无随机种子

- **文件**: `mining/genetic.py`
- **问题**: 全场无 `random.seed()` 或 `np.random.seed()`，相同配置多次运行结果不同，研究不可复现。
- **修复**: 在 `run()` 入口设置 `random.seed(seed)` 和 `np.random.seed(seed)`。

### 4. `eval()` 安全风险

- **文件**: `mining/genetic.py:217,232`
- **问题**: `safe_dict` 包含 `pd` 和 `np`，`{"__builtins__": {}}` 无法阻止属性链访问（如 `pd.read_pickle(path)`）。
- **修复**: 使用 `ast.literal_eval` 或自定义 parser 替代 `eval`；或至少从 `safe_dict` 移除 `pd`/`np`，只保留具体函数引用。

### 5. `normalize_date_str` 静默回退当前日期

- **文件**: `core/utils.py:164-165`
- **问题**: 日期解析失败时返回 `datetime.now().strftime("%Y-%m-%d")`，不会报错，可能静默使用错误日期导致数据错位。
- **修复**: 解析失败应 raise 或返回 None，由调用方决定如何处理。

---

## P2 — 性能 / 代码质量

### 6. `_rate_limit` 锁内 sleep

- **文件**: `data_download/fetcher.py:71-76`
- **问题**: `time.sleep()` 在 `with _rate_lock:` 内，导致所有线程串行化等待，不必要地降低并发性能。
- **修复**: 在锁内只记录 `_rate_last`，sleep 移到锁外。

### 7. ThreadPoolExecutor 循环内反复创建

- **文件**: `data_download/fetcher.py:936-977`
- **问题**: 每次循环内新建 `ThreadPoolExecutor`，线程资源反复创建销毁。
- **修复**: 将 executor 移到循环外复用。

---

## 已验证为误报（非问题）

以下为原报告中的高优先级声明，经源码验证并非 bug：

| 原报告声称 | 验证结论 |
|-----------|----------|
| IchimokuSignal `close.shift(-26)` look-ahead | chikou 只在 metadata 中，信号决策全用当期数据，无泄露 |
| scan/live 模式映射颠倒 (`cli.py:662-665`) | 函数名起反了但逻辑正确：`run_once` 是一次性扫描，`run_scan` 是实时监控 |
| 佣金 double-counting (`engine.py:386-388`) | 手动计算只用于 `commission_to_return_ratio` 报表展示，不调整收益 |
| 因子标准化信息泄露 (`multi_factor.py:54-57`) | 函数设计为 per-window 使用，泄漏取决于调用方是否按窗口传入 |
| `train_test_split` 破坏时序 (`train_commercial_factors.py:277`) | 数据为单日截面（`factors_{date}.csv`），随机打乱股票有效 |
| `max_dd` 用 `-abs()` 错误 (`engine.py:359`) | 防御性编程，确保负值为负，异常正值也能修正 |
| RSI 全亏损返回 50 (`indicators.py:213`) | 源码正确返回 0；50 仅在 gain=loss=0（无波动）时返回 |
| IC_IR 公式错误 (`ic_stability.py:232`) | `IC_mean/IC_std * sqrt(n)` 是标准形式，报告建议的 `sqrt(252/n)` 不符合统计学 |
| `down_capture` 分母负数 (`risk_benchmark.py:100-107`) | 有明确注释说明是 intentional，反映逆相关性 |
| `load_dotenv(override=True)` (`config.py:172`) | 配置设计选择，并非错误 |

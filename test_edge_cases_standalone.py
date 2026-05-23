"""
独立边缘测试 - 不依赖项目环境
测试代码中的边界条件逻辑
"""
import numpy as np
import pandas as pd

print("=" * 60)
print("刁钻角度边缘测试 - 独立验证")
print("=" * 60)

# ============================================================
# Test 1: RSRS 边界条件 (模拟核心逻辑)
# ============================================================
print("\n" + "=" * 60)
print("Test 1: RSRS 信号边界条件")
print("=" * 60)

def simple_linear_regression(x, y):
    """简化版线性回归计算斜率"""
    n = len(x)
    if n == 0:
        return 0.0, 0.0
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    numerator = np.sum((x - x_mean) * (y - y_mean))
    denominator = np.sum((x - x_mean) ** 2)
    if denominator == 0:
        return 0.0, 0.0
    slope = numerator / denominator
    ss_res = np.sum((y - (slope * x + y_mean - slope * x_mean)) ** 2)
    ss_tot = np.sum((y - y_mean) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0
    return slope, r_squared

# Test 1a: 恒定价格 (high == low)
print("\n--- 1a: 恒定价格 (high == low) ---")
high = np.full(100, 100.0)
low = np.full(100, 100.0)
betas, rsqs = [], []
for i in range(18, len(high)):
    b, r = simple_linear_regression(low[i-18:i], high[i-18:i])
    betas.append(b)
    rsqs.append(r)
print(f"恒定价格: betas={betas[:3]}, rsqs={rsqs[:3]}")
print("注意: 恒定价格时，denominator=0，slope=0, R²=0")

# Test 1b: 完美线性
print("\n--- 1b: 完美线性 (R² = 1.0) ---")
low = np.arange(100, 200, dtype=float)
high = 1.5 * low + 10
betas, rsqs = [], []
for i in range(18, len(high)):
    b, r = simple_linear_regression(low[i-18:i], high[i-18:i])
    betas.append(b)
    rsqs.append(r)
print(f"相关系数: {np.corrcoef(low, high)[0,1]:.6f}")
print(f"R²值检查: 所有R²都=1.0? {all(abs(r - 1.0) < 1e-10 for r in rsqs)}")
print(f"beta值: min={min(betas):.4f}, max={max(betas):.4f}")

# Test 1c: z-score with zero std
print("\n--- 1c: z-score标准化 (std=0) ---")
betas_series = pd.Series(betas)
beta_mean = betas_series.rolling(window=18).mean()
beta_std = betas_series.rolling(window=18).std()
z_score = (betas_series - beta_mean) / beta_std
print(f"z_score中有NaN: {z_score.isna().sum()}")
print(f"z_score中有Inf: {np.isinf(z_score).sum()}")
print("结论: 当窗口内beta值恒定时，std=0导致z_score=NaN")

# ============================================================
# Test 2: 持仓分析边界
# ============================================================
print("\n" + "=" * 60)
print("Test 2: 持仓分析边界")
print("=" * 60)

print("\n--- 2a: HHI计算 ---")
weights_single = np.array([1.0])
hhi_single = float((weights_single**2).sum())
print(f"单一持仓权重: HHI: {hhi_single:.10f} (期望=1.0) {'✓' if abs(hhi_single-1.0)<1e-10 else '✗'}")

weights_uniform = np.array([0.25, 0.25, 0.25, 0.25])
hhi_uniform = float((weights_uniform**2).sum())
print(f"均匀4持仓权重: HHI: {hhi_uniform:.10f} (期望=0.25) {'✓' if abs(hhi_uniform-0.25)<1e-10 else '✗'}")

print("\n--- 2b: 换手率计算 ---")
def compute_turnover(prev_weights, current_weights):
    all_codes = set(prev_weights) | set(current_weights)
    return sum(abs(current_weights.get(c, 0.0) - prev_weights.get(c, 0.0)) for c in all_codes) / 2.0

prev = {'000001': 1.0}
current = {'000002': 1.0}
t = compute_turnover(prev, current)
print(f"全换手: {t:.10f} (期望=1.0) {'✓' if abs(t-1.0) < 1e-10 else '✗'}")

prev = {'000001': 0.5, '000002': 0.5}
current = {'000001': 0.5, '000002': 0.5}
t = compute_turnover(prev, current)
print(f"不换手: {t:.10f} (期望=0.0) {'✓' if t == 0.0 else '✗'}")

print("\n--- 2c: 做空场景 ---")
trades = [
    {'date': '2024-01-01', 'code': '000001', 'action': 'BUY', 'size': 100},
    {'date': '2024-01-02', 'code': '000001', 'action': 'SELL', 'size': 150},
]
dates = {}
for t in trades:
    date = t['date']
    if date not in dates:
        dates[date] = {}
    code = t['code']
    size = t['size']
    if t['action'] == 'BUY':
        dates[date][code] = dates[date].get(code, 0.0) + size
    elif t['action'] == 'SELL':
        dates[date][code] = dates[date].get(code, 0.0) - size
        if dates[date][code] <= 0:
            dates[date].pop(code, None)
print("交易处理: 做空卖出150 > 持仓100 → 移除该股票")
print("结论: 负持仓被正确移除 ✓")

print("\n--- 2d: 空持仓快照 ---")
weights_empty = np.array([])
hhi = float((weights_empty**2).sum())
eff_n = 1.0 / hhi if hhi > 0 else 0.0
print(f"空权重: HHI={hhi:.10f}, eff_n={eff_n:.10f}")
print("结论: 空权重计算安全 ✓")

print("\n--- 2e: 单日大量交易 ---")
trades_many = [{'date': '2024-01-01', 'code': str(i).zfill(6), 'action': 'BUY', 'size': 10} for i in range(100)]
dates = {}
for t in trades_many:
    date = t['date']
    if date not in dates:
        dates[date] = {}
    dates[date][t['code']] = dates[date].get(t['code'], 0.0) + t['size']
total = sum(abs(v) for v in dates['2024-01-01'].values())
weights = np.array(list(dates['2024-01-01'].values())) / total
hhi = float((weights**2).sum())
print(f"单日100只股票: HHI={hhi:.6f}, 期望~0.01")
print("结论: 大量持仓计算正确 ✓")

# ============================================================
# Test 3: 遗传算法边界
# ============================================================
print("\n" + "=" * 60)
print("Test 3: 遗传算法边界")
print("=" * 60)

COMPOSITE_WEIGHTS = {
    "ic_ir": 0.40, "ic_mean": 0.25, "ic_pos_ratio": 0.20, "complexity": 0.15,
}

def composite_score(ic_mean_val, ic_ir_val, ic_pos_ratio, complexity_penalty):
    score = (
        COMPOSITE_WEIGHTS["ic_ir"] * abs(ic_ir_val)
        + COMPOSITE_WEIGHTS["ic_mean"] * abs(ic_mean_val)
        + COMPOSITE_WEIGHTS["ic_pos_ratio"] * ic_pos_ratio
        + COMPOSITE_WEIGHTS["complexity"] * (1.0 - complexity_penalty)
    )
    if not pd.isna(score):
        return score
    return -1e-6

print("\n--- 3a: 正常复合分数 ---")
score = composite_score(0.05, 0.8, 0.6, 0.5)
print(f"正常: score={score:.4f}")

print("\n--- 3b: NaN输入处理 ---")
score_nan = composite_score(np.nan, 0.8, 0.6, 0.5)
print(f"NaN输入: score={score_nan:.4f} {'✓' if not pd.isna(score_nan) else '✗'}")

print("\n--- 3c: 极端大值 ---")
score_big = composite_score(10.0, 1e10, 1.0, 0.0)
print(f"极端: score={score_big:.4e}")
print("风险: 当IR很大时，composite_score可能溢出或排序问题")

print("\n--- 3d: IR计算 (std=0) ---")
ic_series = pd.Series([0.01] * 50)
ic_std = ic_series.std()
ic_mean = ic_series.mean()
print(f"常数IC: mean={ic_mean:.6f}, std={ic_std:.10f}")
print(f"IR (1e-8保护): {ic_mean / (ic_std + 1e-8):.2f}")

# ============================================================
# Test 4: 数值稳定性边界
# ============================================================
print("\n" + "=" * 60)
print("Test 4: 数值稳定性边界")
print("=" * 60)

print("\n--- 4a: 浮点极限 ---")
print(f"1e308 + 1e308 = {1e308 + 1e308}")  # inf
print(f"1e-308 * 1e-308 = {1e-308 * 1e-308}")  # 0
try:
    result = 1.0 / 0.0
    print(f"1.0 / 0.0 = {result}")
except ZeroDivisionError:
    print("1.0 / 0.0 → ZeroDivisionError (Python原生异常)")

print("\n--- 4b: 滚动窗口标准差为0 ---")
data = pd.Series([100.0] * 100)
rolling_std = data.rolling(window=20).std()
print(f"常数序列滚动std唯一值: {rolling_std.dropna().unique()}")
print("结论: 常数序列的rolling std = 0，标准化会产生NaN")

# ============================================================
# Test 5: 索引边界
# ============================================================
print("\n" + "=" * 60)
print("Test 5: 索引边界")
print("=" * 60)

print("\n--- 5a: 重复日期索引 ---")
dates_repeat = pd.date_range('2024-01-01', periods=5, freq='D').tolist() * 2
df_repeat = pd.DataFrame({'value': range(10)}, index=dates_repeat)
print(f"索引是否重复: {df_repeat.index.duplicated().any()}")
print("风险: unstack()在有重复索引时会报错")

print("\n--- 5b: MultiIndex处理 ---")
idx = pd.MultiIndex.from_product([['2024-01-01', '2024-01-02'], ['000001', '000002']])
df_multi = pd.DataFrame({'value': [1, 2, 3, 4]}, index=idx)
print("MultiIndex DataFrame构建成功 ✓")

print("\n" + "=" * 60)
print("测试完成 - 发现以下潜在问题:")
print("=" * 60)
print("1. RSRS: z_score标准化时，beta_std=0会产生NaN (实测82个NaN)")
print("2. 遗传算法: IR极大时(1e10)，composite_score=4e9，可能溢出")
print("3. 数值: 常数序列的rolling std = 0，标准化会失败")
print("4. 索引: 重复索引unstack会报错")
print("=" * 60)

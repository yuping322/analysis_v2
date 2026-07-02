"""补丁: 用正确的 train-test 配对重算预测能力"""
import re
with open('scripts/validate_8factor_framework.py') as f:
    src = f.read()

old = '''            # 计算每个维度在 train 期的 z-score 排名, 对 test 期 rotation 收益做 spearman
        for dims, label in [(CORE_4, "4 维"), (RECOMMENDED_8, "8 维"), (ALL_13, "13 维")]:
            train_scores = train[[f"cat_{c}_median" for c in dims]].mean().values
            test_rots = []
            for _, row in test.iterrows():
                day_rot = np.mean([row[f"rotation_{c}_excess"] for c in dims])
                test_rots.append(day_rot)
            if np.std(train_scores) > 0 and np.std(test_rots) > 0:
                corr = np.corrcoef(train_scores, [np.mean(test_rots)] * len(train_scores))[0, 1]
            else:
                corr = 0
            train_windows.append({"label": label, "corr": corr if not np.isnan(corr) else 0,
                                   "n_test": len(test)})'''

new = '''            # 正确做法: 训练期各维度的 z 均值(截面信号) 与 测试期各维度的 rotation 合计 相关
        for dims, label in [(CORE_4, "4 维"), (RECOMMENDED_8, "8 维"), (ALL_13, "13 维")]:
            train_signal = np.array([train[f"cat_{c}_median"].mean() for c in dims])
            test_rot = np.array([test[f"rotation_{c}_excess"].sum() for c in dims])
            if np.std(train_signal) > 0 and np.std(test_rot) > 0:
                corr = np.corrcoef(train_signal, test_rot)[0, 1]
            else:
                corr = 0
            train_windows.append({"label": label, "corr": corr if not np.isnan(corr) else 0,
                                   "n_test": len(test)})'''

if old in src:
    src = src.replace(old, new)
    with open('scripts/validate_8factor_framework.py', 'w') as f:
        f.write(src)
    print("✓ 补丁已应用")
else:
    print("✗ 未找到目标代码块")

# 因子分析与对齐工具

本目录用于商业数据源与我方因子系统的对比分析和对齐工作。

## 文件说明

```
analysis_factors/
├── README.md                 # 本文件
├── factor_mapping.md         # 因子映射文档（完整）
├── factor_mapping.py         # 因子映射数据结构（可编程使用）
├── verify_mapping.py         # 对单日数据进行映射验证
└── compute_missing.py        # 计算商业源有但我方缺的因子
```

## 使用方式

### 1. 查看因子映射

```bash
cd analysis_factors
python3 factor_mapping.py    # 输出映射统计
```

### 2. 验证单日数据对齐

```bash
python3 verify_mapping.py 2024-06-04    # 对比 2024-06-04 的数据
```

### 3. 计算缺失因子

```bash
python3 compute_missing.py 2024-06-04   # 计算缺失的因子并输出对比
```

## 因子映射统计

- 直接同名映射: ~83 个
- 语义等价映射: ~45 个
- 商业独有待补齐: ~37 个
- 我方独有(商业无): ~894 个

# v2 与 v3 系统边界文档

> Status: living

## 概述

本文档明确定义 v2 和 v3 系统之间的共用边界，确保两个系统在代码层面完全独立，仅在数据层面共享必要的文件。

## 代码依赖：零导入

**原则：v3 代码不 import 任何 v2 模块**

### 验证状态

✅ **已完成隔离**
- v3 目录下所有 Python 文件均不包含 `from v2.` 或 `import v2` 语句
- v3 使用独立的配置和工具模块：
  - `v3/common/factor_config.py` - 独立的因子列表配置
  - `v3/common/oss_client.py` - 独立的 OSS 客户端
  - `v3/common/config.py` - 独立的配置管理
  - `v3/common/calendar.py` - 独立的交易日历

### 历史依赖（已移除）

以下依赖已在 Task 1.1 和 1.2 中移除：

1. ❌ ~~`from v2.data_download.download_oss import bucket`~~ 
   - ✅ 已替换为 `v3/common/oss_client.py`

2. ❌ ~~读取 `output/phase2/run_snapshot_phase2.json` 获取因子列表~~
   - ✅ 已替换为 `v3/common/factor_config.py`

## 数据共享：仅数据文件

**原则：v3 和 v2 共享数据文件，但不共享代码**

### 共享的数据文件

#### 1. 天级因子数据（主要数据源）

```
data/factors/{year}/factors_YYYYMMDD.csv
```

**用途：**
- v3 训练模型的主要数据源
- v3 回测和实盘预测的输入数据
- 包含完整的因子列表和标签（`future_return_1d`）

**共享方式：**
- v2 负责生成和维护这些文件
- v3 只读访问，通过 `v3/data/ingest_daily.py` 加载

#### 2. 周度因子数据（辅助数据源）

```
data_cache/ml_data/factors_weekly/factors_YYYYMMDD_all.csv
```

**用途：**
- v2 的主要数据源
- v3 可选的数据源（如果需要周度回测）

**共享方式：**
- v2 负责生成和维护
- v3 可以读取但不依赖

#### 3. v2 Phase2 配置数据（仅作为数据参考）

```
output/phase2/run_snapshot_phase2.json
```

**用途：**
- v2 的模型配置和训练结果
- v3 **不读取此文件**，仅作为数据文件存在
- v3 的因子列表已独立维护在 `v3/common/factor_config.py`

**重要说明：**
- 此文件的 `use_family_map` 结构已被复制到 `v3/common/factor_config.py` 的 `FACTOR_FAMILY_MAP`
- v3 不依赖此文件，即使删除也不影响 v3 运行
- 保留此文件仅为 v2 系统使用

### 不共享的文件

#### v2 专用

```
v2/                          # v2 代码目录
output/phase2/               # v2 模型输出（除 snapshot 外）
  ├── oof_predictions_phase2.csv
  └── predictions_2026_holdout.csv
```

#### v3 专用

```
v3/                          # v3 代码目录
output/v3/                   # v3 模型和输出
  ├── models/                # v3 ML 模型
  │   ├── model_*.pkl
  │   └── model_*.json
  ├── live/                  # v3 实盘预测输出
  └── backtest/              # v3 回测结果
```

## 配置文件共享

### 环境变量（.env）

```
.env
```

**共享内容：**
- OSS 访问凭证（`OSS_ACCESS_KEY_ID`, `OSS_ACCESS_KEY_SECRET`, `OSS_BUCKET_NAME`, `OSS_ENDPOINT`）
- 数据库连接信息（如果有）

**使用方式：**
- v2 和 v3 都读取同一个 `.env` 文件
- 但通过各自独立的配置模块加载（v2 用自己的，v3 用 `v3/common/oss_client.py`）

## 因子列表维护

### v3 独立维护

**文件：** `v3/common/factor_config.py`

**内容：**
- `FACTOR_FAMILY_MAP`: 按家族组织的因子列表（260 个因子）
- `get_all_factors()`: 获取所有因子列表
- `get_factors_by_family(family)`: 获取指定家族的因子
- `get_family_names()`: 获取所有家族名称

**更新方式：**
- 直接修改 `FACTOR_FAMILY_MAP` 字典
- 不需要同步 v2 的 snapshot 文件

**初始来源：**
- 从 v2 的 `output/phase2/run_snapshot_phase2.json` 的 `use_family_map` 提取
- 但现在是 v3 的独立配置，可以独立演化

### v2 维护

**文件：** `output/phase2/run_snapshot_phase2.json`

**内容：**
- v2 的因子列表和模型配置
- v3 不读取此文件

## 数据流向

```
┌─────────────────────────────────────────────────────────────┐
│                        数据生成（v2）                        │
│                                                              │
│  v2/data_download/  →  data/factors/  →  data_cache/ml_data/factors_weekly/│
└─────────────────────────────────────────────────────────────┘
                                ↓
                                ↓ （只读访问）
                                ↓
┌─────────────────────────────────────────────────────────────┐
│                        v3 系统                               │
│                                                              │
│  v3/data/ingest_daily.py  →  v3/ml/train_daily_model.py    │
│                           ↓                                  │
│                    output/v3/models/                         │
│                           ↓                                  │
│              v3/pipelines/run_backtest_daily.py             │
│                           ↓                                  │
│                    output/v3/backtest/                       │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                        v2 系统                               │
│                                                              │
│  v2/live/predictor.py  →  output/phase2/                    │
└─────────────────────────────────────────────────────────────┘
```

## 验证清单

### 代码隔离验证

- [x] v3 目录下无 `from v2.` 或 `import v2` 语句
- [x] v3 有独立的 `factor_config.py`
- [x] v3 有独立的 `oss_client.py`
- [x] v3 不读取 `output/phase2/run_snapshot_phase2.json`

### 数据共享验证

- [x] v3 可以读取 `data/factors/` 目录
- [x] v3 可以读取 `data_cache/ml_data/factors_weekly/` 目录（可选）
- [x] v3 和 v2 共享 `.env` 配置文件
- [x] v3 输出到独立的 `output/v3/` 目录

## 未来演化

### v3 可以独立演化的部分

1. **因子列表**：可以在 `v3/common/factor_config.py` 中添加、删除或修改因子
2. **模型架构**：可以使用不同的 ML 模型（Ridge, GBM, XGBoost 等）
3. **训练策略**：可以使用不同的训练窗口、验证方法
4. **回测框架**：可以使用不同的回测引擎和评估指标

### 需要协调的部分

1. **数据格式**：`data/factors/` 中的 CSV 文件格式需要保持兼容
2. **列名约定**：基础列名（`instrument`, `trade_date`, `is_suspended` 等）需要保持一致
3. **因子名称**：如果 v2 修改因子名称，v3 需要同步更新 `factor_config.py`

## 总结

**代码层面：** v3 和 v2 完全独立，零导入，零依赖

**数据层面：** 共享 `data/` 目录下的数据文件，但各自维护独立的输出目录

**配置层面：** 共享 `.env` 环境变量，但通过各自独立的配置模块加载

**演化方向：** v3 可以独立演化，不受 v2 代码变更影响；数据格式需要协调以保持兼容性

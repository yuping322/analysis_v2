# ML模型层整合方案（精简版）

## TL;DR

> **Quick Summary**: 将远程项目 V2+V3 代码原样迁移到 `analysis_v2/ml/`，只做 import 路径修正 + 写一个 ~150 行的数据适配器将 FactorAPI 输出转为远程代码能消费的 CSV 格式。
>
> **Deliverables**:
> - `analysis_v2/ml/v2/` — V2 周度策略代码（原样迁移）
> - `analysis_v2/ml/v3/` — V3 日度策略代码（原样迁移）
> - `analysis_v2/ml/bridge.py` — FactorAPI → CSV 适配器（~150 行）
> - CLI 子命令：`ml-train`, `ml-backtest`, `ml-predict`
>
> **Estimated Effort**: Medium（6 个任务，2 波并行）

---

## Context

### 核心发现

远程代码的数据入口是**本地 CSV 文件**：

```
data/factors/{year}/factors_YYYYMMDD.csv
```

期望列：`trade_date, instrument, close, volume, is_suspended, is_st, risk_flag, future_return_1d, [factor_cols...]`

当前项目的 FactorAPI 已经能输出所有因子值。差距仅是：
- 列名不同（FactorAPI 输出列名为因子名，需映射）
- 缺少元数据字段（close/volume/is_st/is_suspended 需从数据源补上）
- 缺少 label（future_return_1d 需计算）
- 输出格式不同（FactorAPI 返回 DataFrame，远程代码读 CSV）

### 适配器设计（核心）

```
FactorAPI.get_factors(securities, factors, start, end)
       │
       ▼  bridge.py (~150 行)
       │  1. 重命名列：date→trade_date, symbol→instrument
       │  2. 从数据源补 close, volume, is_st, is_suspended
       │  3. 计算 future_return_1d（T+1 收益率）
       │  4. 截面 rank 标准化 → label（range [-0.5, +0.5]）
       │  5. 按年/日期分目录存储 CSV
       ▼
data/factors/{year}/factors_YYYYMMDD.csv  ← 远程代码直接读取
       │
       ▼
v3/train.py  /  v3/rolling_backtest.py  /  v2/pipeline.py
```

### 迁移策略

| 操作 | 内容 |
|------|------|
| **拷贝** | V2/V3 全部代码到 `analysis_v2/ml/v2/` 和 `analysis_v2/ml/v3/` |
| **修正 import** | 调整包路径，匹配当前项目结构 |
| **不修改业务逻辑** | 模型训练、回测、规则引擎原样保留 |
| **不修改现有代码** | `analysis_v2/factors/`、`analysis_v2/evaluation/` 零改动 |

---

## Work Objectives

### Core Objective
将远程项目代码迁移到当前项目，通过薄适配器连通 FactorAPI 数据源。

### Concrete Deliverables
- `analysis_v2/ml/v2/` — V2 全套代码（pipeline, family, synthesis, rules, live, portfolio）
- `analysis_v2/ml/v3/` — V3 全套代码（train, rolling_backtest, ml, signals, backtest, portfolio）
- `analysis_v2/ml/bridge.py` — FactorAPI → CSV 数据适配器
- `analysis_v2/ml/__init__.py` — 统一入口
- CLI 扩展：`ml-train`, `ml-backtest`, `ml-predict`

### Must NOT Have
- 不重写远程项目的任何业务逻辑
- 不修改 `analysis_v2/factors/` 下任何文件
- 不修改现有 FactorAPI/CLI
- 不引入新的 ML 框架依赖（远程项目已有的除外）

---

## Verification Strategy

- **Infrastructure exists**: YES（pytest + ruff + mypy + pre-commit）
- **Automated tests**: Tests-after（集成测试验证端到端流程）
- **QA**: 每个任务包含 Bash 可执行验证场景

---

## Execution Strategy

```
Wave 1（4 tasks，MAX PARALLEL）:
├── Task 1: 迁移 V2 代码（原样拷贝 + import 修正）
├── Task 2: 迁移 V3 代码（原样拷贝 + import 修正）
├── Task 3: 数据适配器 bridge.py（FactorAPI → CSV）
└── Task 4: 依赖对齐 + 配置对接

Wave 2（2 tasks，依赖 Wave 1）:
├── Task 5: CLI 扩展（ml-train / ml-backtest / ml-predict）
└── Task 6: 端到端集成验证
```

---

## TODOs

- [x] 1. 迁移 V2 代码

  **What to do**:
  - 将远程项目 `v2/` 下所有文件拷贝到 `analysis_v2/ml/v2/`
  - 修正 import 路径：远程项目内的相对 import 改为 `from analysis_v2.ml.v2.xxx import ...`
  - 修正对 `data/` 目录的引用路径为 `data_cache/ml_data/`
  - 保持 V2 业务逻辑完全不变

  **Must NOT do**:
  - 不要重写 V2 的任何算法逻辑
  - 不要修改 `pipeline.py` 的因子处理流程

  **Parallel**: YES（与 T2、T3、T4 并行）

  **Acceptance Criteria**:
  - [ ] `python -c "from analysis_v2.ml.v2.pipeline import WeakFactorPipelineV2; print('V2 OK')"` 无 ImportError
  - [ ] `python -c "from analysis_v2.ml.v2.rule_library import *; print('Rules OK')"` 无 ImportError

  **QA**:
  ```
  Scenario: V2 全量导入验证
    Tool: Bash
    Steps:
      1. python -c "
  from analysis_v2.ml.v2.pipeline import WeakFactorPipelineV2
  from analysis_v2.ml.v2.family import FamilyRegistry as V2Family
  from analysis_v2.ml.v2.synthesis import CrossFamilySynthesis
  from analysis_v2.ml.v2.live.predictor import load_latest_model
  print('ALL V2 IMPORTS OK')
  "
    Expected Result: "ALL V2 IMPORTS OK"
    Evidence: .sisyphus/evidence/task-1-v2-imports.txt
  ```

  **Commit**: YES
  - Message: `feat(ml): migrate V2 weekly strategy code from autoresearch_ml_joinquant_factor_v2`

---

- [x] 2. 迁移 V3 代码

  **What to do**:
  - 将远程项目 `v3/` 下所有文件拷贝到 `analysis_v2/ml/v3/`
  - 修正 import 路径：远程项目内的相对 import 改为 `from analysis_v2.ml.v3.xxx import ...`
  - 修正 `FACTORS_DIR` 常量指向 `data_cache/ml_data/factors/`
  - 保持 V3 业务逻辑完全不变

  **Must NOT do**:
  - 不要修改 V3 的模型训练算法
  - 不要修改滚动回测的 OOS 逻辑

  **Parallel**: YES（与 T1、T3、T4 并行）

  **Acceptance Criteria**:
  - [ ] `python -c "from analysis_v2.ml.v3.ml.model_training import train_model; print('V3 train OK')"` 无 ImportError
  - [ ] `python -c "from analysis_v2.ml.v3.pipelines.rolling_backtest import RollingBacktest; print('V3 backtest OK')"` 无 ImportError

  **QA**:
  ```
  Scenario: V3 全量导入验证
    Tool: Bash
    Steps:
      1. python -c "
  from analysis_v2.ml.v3.train import load_panel
  from analysis_v2.ml.v3.ml.model_training import train_model
  from analysis_v2.ml.v3.ml.model_inference import ModelInference
  from analysis_v2.ml.v3.pipelines.rolling_backtest import RollingBacktest
  from analysis_v2.ml.v3.rules.rule_engine import RuleEngine
  print('ALL V3 IMPORTS OK')
  "
    Expected Result: "ALL V3 IMPORTS OK"
    Evidence: .sisyphus/evidence/task-2-v3-imports.txt
  ```

  **Commit**: YES
  - Message: `feat(ml): migrate V3 daily strategy code from autoresearch_ml_joinquant_factor_v2`

---

- [x] 3. 数据适配器 bridge.py

  **What to do**:
  - 创建 `analysis_v2/ml/bridge.py`（~150 行），将 FactorAPI 输出转为远程代码能消费的 CSV
  - 流程：
    1. 调用 `FactorAPI.get_factors(securities, factors, start, end)` 获取因子值
    2. 从数据源获取 `close, volume, is_st, is_suspended` 元数据
    3. 列名映射：`date→trade_date`, `symbol→instrument`
    4. 计算 `future_return_1d` = (T+1 close - T close) / T close
    5. 计算 `label = cross-sectional rank(future_return_1d) - 0.5`（范围 [-0.5, +0.5]）
    6. 按年/日期保存到 `data_cache/ml_data/factors/{year}/factors_YYYYMMDD.csv`

  **核心函数签名**:
  ```python
  def export_factors_to_csv(
      symbols: list[str],
      factor_names: list[str],
      start_date: str,
      end_date: str,
      output_dir: str = "data_cache/ml_data/factors",
  ) -> list[str]:  # 返回生成的文件路径列表
  ```

  **Must NOT do**:
  - 不要修改 FactorAPI 的接口定义
  - 不要在 bridge 里做任何模型训练

  **Parallel**: YES（与 T1、T2、T4 并行）

  **References**:
  - `analysis_v2/factors/api/core.py:52` — FactorAPI.get_factors() 签名
  - `analysis_v2/data/joinquant_adapter.py` — 数据源获取 close/volume 的模式
  - 远程项目 V3: `train.py:39-80 load_panel()` — CSV 读取格式

  **Acceptance Criteria**:
  - [ ] `export_factors_to_csv(["000001.SZ","000002.SZ"], ["ma_5","rsi_14"], "2024-01-01", "2024-01-10")` 生成 CSV 文件
  - [ ] 生成的 CSV 包含列：`trade_date, instrument, close, volume, is_st, is_suspended, future_return_1d, label, ma_5, rsi_14`
  - [ ] label 值范围在 [-0.5, +0.5]
  - [ ] V3 的 `load_panel()` 能直接读取生成的 CSV

  **QA**:
  ```
  Scenario: 适配器输出 CSV 格式验证
    Tool: Bash
    Preconditions: FactorAPI 可用
    Steps:
      1. python -c "
  from analysis_v2.ml.bridge import export_factors_to_csv
  files = export_factors_to_csv(
      symbols=['000001.SZ', '000002.SZ'],
      factor_names=['ma_5', 'rsi_14'],
      start_date='2024-06-01',
      end_date='2024-06-20',
      output_dir='data_cache/ml_data/factors'
  )
  print('Generated files:', files)
  import pandas as pd
  df = pd.read_csv(files[0])
  required = ['trade_date', 'instrument', 'close', 'label', 'ma_5', 'rsi_14']
  for col in required:
      assert col in df.columns, f'Missing column: {col}'
  print('All columns present:', list(df.columns))
  print('Label range:', df['label'].min(), '-', df['label'].max())
  print('FORMAT OK')
  "
    Expected Result: 所有必需列存在，label 在 [-0.5, +0.5]
    Evidence: .sisyphus/evidence/task-3-bridge-csv.txt

  Scenario: V3 load_panel 读取适配器生成的 CSV
    Tool: Bash
    Steps:
      1. python -c "
  from analysis_v2.ml.bridge import export_factors_to_csv
  from analysis_v2.ml.v3.train import load_panel
  
  # 先生成数据
  export_factors_to_csv(
      ['000001.SZ', '000002.SZ'], ['ma_5', 'rsi_14'],
      '2024-06-01', '2024-06-20',
      output_dir='data_cache/ml_data/factors'
  )
  
  # V3 原版 load_panel 能读吗？
  df = load_panel('2024-06-01', '2024-06-20', ['ma_5', 'rsi_14'], factors_dir='data_cache/ml_data/factors')
  print('Shape:', df.shape)
  print('Columns loaded:', list(df.columns))
  assert 'ma_5' in df.columns
  assert 'instrument' in df.columns
  print('V3 LOAD PANEL OK')
  "
    Expected Result: load_panel 成功读取，shape > 0
    Evidence: .sisyphus/evidence/task-3-v3-load.txt
  ```

  **Commit**: YES
  - Message: `feat(ml): add FactorAPI-to-CSV bridge adapter for ML pipeline`
  - Files: `analysis_v2/ml/bridge.py`

---

- [x] 4. 依赖对齐 + 配置对接

  **What to do**:
  - 在 `pyproject.toml` 添加 `ml` 可选依赖组：`lightgbm>=4.0`, `xgboost>=2.0`, `scikit-learn>=1.5`, `duckdb>=1.0`
  - 在 `analysis_v2/ml/__init__.py` 统一导出 V2/V3 核心类
  - 创建 `analysis_v2/ml/ml_config.py`：统一配置模型路径、数据路径
  - 修正 V3 的 `FACTORS_DIR` 和 V2 的 `data/` 引用，通过配置集中管理

  **Must NOT do**:
  - 不要修改现有依赖的版本约束

  **Parallel**: YES（与 T1、T2、T3 并行）

  **Acceptance Criteria**:
  - [ ] `pip install -e ".[ml]"` 成功安装 lightgbm/xgboost
  - [ ] `python -c "from analysis_v2.ml import *; print('ML module loaded')"` 正常

  **QA**:
  ```
  Scenario: ML 依赖安装
    Tool: Bash
    Steps:
      1. pip install -e ".[ml]" 2>&1 | tail -3
      2. python -c "import lightgbm; import xgboost; print('ML deps OK')"
    Expected Result: "ML deps OK"
    Evidence: .sisyphus/evidence/task-4-deps.txt
  ```

  **Commit**: YES
  - Message: `chore(ml): add ML dependencies and config`
  - Files: `pyproject.toml`, `analysis_v2/ml/__init__.py`, `analysis_v2/ml/ml_config.py`

---

- [x] 5. CLI 扩展

  **What to do**:
  - 在 `analysis_v2/cli.py` 添加 3 个子命令：
    - `ml-train --model-type ridge|lgbm|xgb --start YYYY-MM-DD --end YYYY-MM-DD`
      调用 bridge.export_factors_to_csv() → V3 train 训练
    - `ml-backtest --model-type ridge --start YYYY-MM-DD --end YYYY-MM-DD --top-k 50`
      调用 bridge → V3 rolling_backtest
    - `ml-predict --date YYYY-MM-DD --model latest`
      调用 bridge → V3/V2 live predictor
  - 支持 `--json` 输出

  **Must NOT do**:
  - 不修改现有 list/cache/api/series 子命令

  **Acceptance Criteria**:
  - [ ] `python -m analysis_v2.cli ml-train --help` 显示帮助
  - [ ] `python -m analysis_v2.cli ml-backtest --help` 显示帮助
  - [ ] `python -m analysis_v2.cli ml-predict --help` 显示帮助

  **QA**:
  ```
  Scenario: CLI 子命令帮助
    Tool: Bash
    Steps:
      1. python -m analysis_v2.cli ml-train --help 2>&1 | grep -c 'model-type'
      2. python -m analysis_v2.cli ml-backtest --help 2>&1 | grep -c 'top-k'
      3. python -m analysis_v2.cli ml-predict --help 2>&1 | grep -c 'date'
    Expected Result: 每个 grep 返回 ≥ 1（参数存在）
    Evidence: .sisyphus/evidence/task-5-cli-help.txt
  ```

  **Commit**: YES
  - Message: `feat(ml): add ML CLI commands (ml-train, ml-backtest, ml-predict)`
  - Files: `analysis_v2/cli.py`

---

- [ ] 6. 端到端集成验证

  **What to do**:
  - 编写一个小规模集成测试验证整条链路：
    1. bridge 生成 CSV → 
    2. V3 train 训练模型 → 
    3. V3 rolling_backtest 回测 → 
    4. 检查输出文件存在 + IC 合理性
  - 使用少量符号（5 只）和短日期范围（3 个月）做快速验证
  - 测试文件放到 `tests/test_ml_integration.py`

  **Acceptance Criteria**:
  - [ ] `pytest tests/test_ml_integration.py -v` PASS
  - [ ] 回测输出 IC 序列存在（不要求 > 0.03，数据太少）

  **QA**:
  ```
  Scenario: 完整链路验证
    Tool: Bash
    Preconditions: T1-T5 全部完成
    Steps:
      1. python -c "
  from analysis_v2.ml.bridge import export_factors_to_csv
  # 生成训练数据
  export_factors_to_csv(
      ['000001.SZ', '000002.SZ', '000003.SZ', '000004.SZ', '000005.SZ'],
      ['ma_5', 'ma_10', 'ma_20', 'rsi_14', 'volume_ratio'],
      '2024-01-01', '2024-06-30',
      output_dir='data_cache/ml_data/factors'
  )
  print('DATA EXPORTED')
  "
      2. python -c "
  from analysis_v2.ml.v3.train import load_panel, preprocess
  from analysis_v2.ml.v3.ml.model_training import train_model
  factor_cols = ['ma_5', 'ma_10', 'ma_20', 'rsi_14', 'volume_ratio']
  df = load_panel('2024-01-01', '2024-06-30', factor_cols, factors_dir='data_cache/ml_data/factors')
  print('LOADED:', df.shape)
  df = preprocess(df, factor_cols)
  print('PREPROCESSED')
  model, result = train_model(df, factor_cols, label_col='label')
  print('IC mean:', result.get('ic_mean', 'N/A'))
  print('TRAIN OK')
  "
    Expected Result: 无报错，IC mean 有值
    Evidence: .sisyphus/evidence/task-6-e2e.txt
  ```

  **Commit**: YES
  - Message: `test(ml): add end-to-end integration test for ML pipeline`
  - Files: `tests/test_ml_integration.py`

---

## Commit Strategy

| Commit | Message | Files |
|--------|---------|-------|
| 1 | `feat(ml): migrate V2 weekly strategy code` | `analysis_v2/ml/v2/` |
| 2 | `feat(ml): migrate V3 daily strategy code` | `analysis_v2/ml/v3/` |
| 3 | `feat(ml): add FactorAPI-to-CSV bridge adapter` | `analysis_v2/ml/bridge.py` |
| 4 | `chore(ml): add ML dependencies and config` | `pyproject.toml`, `analysis_v2/ml/__init__.py`, `analysis_v2/ml/ml_config.py` |
| 5 | `feat(ml): add ML CLI commands` | `analysis_v2/cli.py` |
| 6 | `test(ml): add end-to-end integration test` | `tests/test_ml_integration.py` |

---

## Success Criteria

```bash
# 1. 模块导入无报错
python -c "from analysis_v2.ml.v2.pipeline import WeakFactorPipelineV2; from analysis_v2.ml.v3.ml.model_training import train_model; from analysis_v2.ml.bridge import export_factors_to_csv; print('ALL OK')"

# 2. 数据桥可用
python -m analysis_v2.cli ml-train --model-type ridge --start 2024-01-01 --end 2024-06-30

# 3. 回测可用
python -m analysis_v2.cli ml-backtest --model-type ridge --start 2024-01-01 --end 2024-06-30 --top-k 20

# 4. 现有功能不受影响
python -m analysis_v2.cli list --categories
python -m analysis_v2.cli cache --status

# 5. 测试全部通过
pytest tests/ -x --tb=short
```

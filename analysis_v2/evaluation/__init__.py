"""
analysis_v2.evaluation — 因子评估与分析模块

统一评估入口:
    UnifiedEvaluator    - 唯一评估主干 (FactorSpec → FactorCertificate)
    FactorSpec          - 统一输入描述
    FactorCertificate   - 统一输出证书
    Gate / GateRegistry - 可插拔 Gate 注册表
    见 evaluation.gates 子模块


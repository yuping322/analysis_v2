# 具体因子数值稳定性审计报告

**审计时间**: 2026-05-02 00:04:52

## 发现的问题

-   ❌ Normal division: Exception - 'int' object has no attribute 'where'
-   ❌ Divide by zero: Exception - 'int' object has no attribute 'where'
-   ❌ Divide by near zero: Exception - 'float' object has no attribute 'where'
-   ❌ Divide zero by number: Exception - 'int' object has no attribute 'where'
-   ❌ NaN numerator: Exception - 'int' object has no attribute 'where'
-   ❌ NaN denominator: Exception - 'float' object has no attribute 'where'
-   ❌ Inf numerator: Exception - 'int' object has no attribute 'where'
-   ❌ Inf denominator: Exception - 'float' object has no attribute 'where'
-   ❌ Both Inf: Exception - 'float' object has no attribute 'where'
## 测试的因子

1. _safe_divide 函数
2. Parkinson 波动率
3. Garman-Klass 波动率
4. CR20 因子
5. TRIX 因子

## 边界条件测试

- 零值处理
- 接近零值处理
- NaN/Inf 处理
- 极大值处理

# 因子缺依赖时：fail-fast 还是优雅降级？（待决策）

> 日期: 2026-08-18
> 状态: **待产品决策**，代码维持现状（fail-fast）
> 触发: lint/typing 债务清理中，mypy `Statement is unreachable` 指向的一处真问题

---

## 1. 事实

仓库里有 **72 处**这样的写法，分布在 **15 个文件**：

```python
dep = FactorRegistry.get("some_dep")
if dep is None:
    return pd.Series(dtype=float)   # 缺依赖就返回空
```

那个 `if dep is None` 分支**从来不会执行**。`FactorRegistry.get()`
（`factors/base.py`）对未知因子直接 `raise ValueError("Unknown factor: ...")`，
签名也是 `-> FactorBase`，根本不返回 `None`。

mypy 把这些分支报为 `Statement is unreachable`——全仓 299 条 unreachable 里
很大一部分是这个模式。

## 2. 为什么这不是纯粹的死代码

因子**确实会缺席**，本次清理中实测到两类：

| 缺席原因 | 例子 | 触发条件 |
|---|---|---|
| TA-Lib 未安装 | `CCI5`、`talib_*` 全家 | `technical_talib.py` 按 TA-Lib 函数表动态注册，没装就不注册 |
| 日内因子被跳过 | `price_impact` | `ANALYSIS_SKIP_INTRADAY` **默认为 1**，`factors/__init__.py` 直接跳过整个 intraday 模块组 |

也就是说：在默认安装（不带 `talib` extra）下，任何依赖这两类因子的上层因子，
`compute()` 会抛 `ValueError` 而不是走那个写好的降级分支。批量计算里这可能
让整批任务失败。

## 3. 为什么不能机械修复

一个直觉的修法是加 `get_or_none()` 并把这 72 处切过去，让守卫真正生效。
**实测这么做会破坏既有契约**：

`tests/test_compound_extra.py` 明确固化了「缺依赖必须抛异常」：

```python
def test_factor_not_registered(self, factor):
    """Factor removed from registry → ValueError from FactorRegistry.get()."""
    _unregister_factor(self.DEP_GROWTH)
    with pytest.raises(ValueError, match="Unknown factor"):
        factor.compute("TEST.SZ")
```

同时 `compound.py` 里**也有** `if growth_factor is None: return ...` 的守卫。
守卫和测试互相矛盾——而测试是意图的权威来源。

结论：**不能从"有守卫"反推"作者想降级"**。每个因子该 fail-fast 还是该降级，
是逐个判断的产品决策。已尝试的机械转换（72 处）因为撞上上述测试而整批回退。

## 4. 需要决策的问题

1. **默认策略是什么**：依赖缺失时应该炸掉（暴露环境配置问题），还是返回空
   （让其余因子照常算完）？
2. **是否分类**：可选依赖（talib/intraday）缺失 → 降级；核心依赖缺失 → 炸掉？
3. **降级要不要留痕**：如果选降级，是否必须 `logger.warning` 记录哪个因子被
   跳过，避免"安静地少算了一批因子"而无人察觉。

## 5. 决策后的落地清单

- 若选 **fail-fast（维持现状）**：删掉那 72 处死守卫，让 mypy 的 unreachable
  归零；并在 `FactorBase` 文档里写明「依赖缺失会抛 ValueError」。
- 若选 **降级**：为 `FactorRegistry` 增补 `get_or_none()`，逐个文件评估后切换，
  同步修改 `tests/test_compound_extra.py` 等固化了抛异常契约的测试，并补
  warning 日志。
- 无论哪种，`ANALYSIS_SKIP_INTRADAY` 默认为 1 这件事值得单独确认——它意味着
  默认安装下有一整组因子静默不可用。

## 6. 相关

- 本次清理的整体记录见 git log（`fix(typing)` / `test(D)` 系列提交）
- 被回退的尝试：`fix: 让因子缺失时的优雅降级真正生效` 及其 revert

"""P5 读取切换验收：`View` 装配全部 TableDef + OperationDef + domain mixin
后，方法表面覆盖率的不变量测试，防止后续改动悄悄退化。

见 docs/plans/data_v2_migration_plan_20260803.md P5。离线测试，不碰真实
`data_cache/`：用 `_load_all_table_defs()`/`_load_all_operation_defs()` +
`ALL_MIXINS` 但 `base_dir` 指向 `tmp_path`。

P6-B1（2026-08-07）：原本跟旧 `StorageDataSource`（`analysis_v2/data/
storage.py`）的 `get_*` 方法表面做覆盖率对拍的
`test_coverage_matches_legacy_storage_data_source_surface` 已随 storage.py
物理删除而移除——对拍基线不存在之后，这条不变量不再可测；View 的方法
覆盖率改由 `test_production_view_assembles_all_tables_and_mixins`（装配数量
断言）继续兜底。
"""

from __future__ import annotations

from analysis_v2.data import build_view
from analysis_v2.data.production import ALL_MIXINS
from analysis_v2.schemas import _load_all_operation_defs, _load_all_table_defs


def _build_offline_production_view(tmp_path):
    return build_view(
        _load_all_table_defs(),
        base_dir=tmp_path,
        mixins=ALL_MIXINS,
        operation_defs=_load_all_operation_defs(),
    )


def test_production_view_assembles_all_tables_and_mixins(tmp_path):
    view = _build_offline_production_view(tmp_path)
    expected_overrides = sum(
        1 for cls in ALL_MIXINS for k in cls.__dict__ if k.startswith("get_")
    )
    assert len(view._table_defs) == 107
    assert len(view._overrides) == expected_overrides
    assert len(view._operation_defs) > 0


def _live_network_method_names(view) -> set[str]:
    """会真的发起网络请求的方法名——OperationDef 转发的方法，加上
    `access` 是 `live`/`live_cached` 的表（这些在本地 miss 时也会尝试
    真实请求）。离线冒烟测试要跳过这些，不然会意外发起真实网络请求。"""
    names = set(view._operation_defs.keys())
    for td in view._table_defs.values():
        if td.access != "local":
            names.add(f"get_{td.name}")
            pm = None
            for pm_name, pm_td in view._provider_method_index.items():
                if pm_td is td:
                    pm = pm_name
                    break
            if pm:
                names.add(pm)
    return names


def test_resolved_methods_execute_without_crashing_on_empty_store(tmp_path):
    """对每个能解析的方法，用几组常见调用形状分别尝试，只要有一组不抛出
    "调用形状错误"以外的异常就算过（空本地数据源应返回空结果/走空数据
    提示，而不是崩溃）。已知会抛 `NotImplementedError` 的方法（旧栈本来
    就没实现）单独允许；会真的发起网络请求的方法（见
    `_live_network_method_names`）跳过，不在离线测试里调用。"""
    view = _build_offline_production_view(tmp_path)

    names: set[str] = {f"get_{n}" for n in view._table_defs}
    names |= set(view._overrides)
    names |= set(view._provider_method_index.keys())
    names |= set(view._operation_defs.keys())

    call_shapes = (
        {},
        {"symbol": "000001.SZ", "count": 3},
        {"symbol": "000001.SZ", "date": "2026-01-01"},
        {"date": "2026-01-01"},
        {"symbol": "000001.SZ", "start_date": "2026-01-01", "end_date": "2026-01-05"},
    )

    crashed: list[tuple[str, str]] = []
    for name in sorted(names - _live_network_method_names(view)):
        fn = getattr(view, name, None)
        if fn is None:
            continue
        resolved = False
        for kwargs in call_shapes:
            try:
                fn(**kwargs)
                resolved = True
                break
            except TypeError:
                continue
            except NotImplementedError:
                resolved = True
                break
            except Exception as e:
                crashed.append((name, f"{type(e).__name__}: {e}"))
                resolved = True
                break
        if not resolved:
            # 5 组通用形状都因签名不兼容跳过——不是崩溃，只是这个方法需要
            # 更专门的参数（如 concept_code/indicator_type/symbols 列表），
            # 已在 test_view_read_extensions.py 等专项测试里单独覆盖。
            continue

    assert not crashed, f"以下方法在空本地存储上执行时抛出了非预期异常：{crashed}"

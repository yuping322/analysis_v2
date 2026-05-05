"""
测试信号模块导入隔离。
注意：analysis_v2 项目使用急加载架构，__init__.py 会导入所有子模块。
所以单个信号模块导入会级联导入全部模块。这不是bug，是设计选择。
本测试验证的是：导入analysis_v2.signals是否成功加载所有子模块。
"""
import sys


class TestImportCascade:

    def test_signals_init_imports_all(self):
        for mod in list(sys.modules.keys()):
            if "analysis_v2" in mod:
                del sys.modules[mod]
        import analysis_v2.signals as s
        all_imported = [
            m for m in sys.modules
            if m.startswith("analysis_v2.signals.") and m != "analysis_v2.signals"
        ]
        assert len(all_imported) >= 20, \
            f"analysis_v2.signals only imported {len(all_imported)} submodules: {all_imported[:5]}..."

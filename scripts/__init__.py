"""scripts/ — one-off standalone scripts, never imported by analysis_v2/*.

Policies
--------
1. scripts/ 下的脚本从不被 analysis_v2/* 模块 import。
   如有复用需求，将逻辑提升为 Layer 1-2 模块，脚本仅调用。
2. 长期脚本应评估是否合入 cli_commands/ 作为正式子命令。
3. 日志写入 logs/，不要写项目根目录。
4. 根目录写入需确认（用户同意）。

Directory layout
----------------
scripts/data/     — 数据维护 / 回填 / 迁移
scripts/debug/    — 调查 / 调试 / 临时验证
scripts/migrate/   — 一次性格式迁移
"""

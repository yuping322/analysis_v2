# 边缘用例测试报告：缓存一致性

**分支**: `edge-case-tests-2026-04-26-1106`
**日期**: 2026-04-26 11:06
**测试角度**: 缓存一致性 — 修改底层数据后缓存是否过期

## 选择的测试角度及原因

本次选择"缓存一致性"角度，聚焦 `analysis_v2/core/cache/` 目录下的三个模块（`store.py`、`memory.py`、`manager.py`）。该模块负责因子数据的持久化存储、内存缓存和跨进程合并，是系统的关键基础设施。缓存一致性问题在生产环境中可能导致隐蔽的数据损坏：文件被意外截断、schema 变更未被检测、锁文件残留导致合并阻塞等。此类 bug 在正常测试路径下难以暴露，需要刻意构造异常状态才能触发。

该角度还关联到 `docs/test_quality_coverage_audit.md` 中识别的模块级空白 — cache 相关测试（`test_cache_store.py`、`test_cache_memory.py`）主要覆盖正常路径，缺乏对损坏、竞态、schema 不一致等异常场景的测试。

## 测试用例摘要

### 测试组 1：TestCorruptedCacheRead — 缓存文件损坏后读取行为

包含 3 个子测试，验证当 parquet 缓存文件在写入后被损坏时的读取行为。

**test_truncated_cache_returns_empty**: 写入有效缓存后，将 parquet 文件截断至原始大小的一半。预期行为是 `read()` 返回空 DataFrame 而非抛出异常。静态分析确认 `store.py` 的 `read()` 方法在 `conn.execute().fetchdf()` 失败时会 catch 异常并返回空 DataFrame，但该行为掩盖了底层文件损坏的事实。

**test_empty_cache_file_returns_empty**: 创建 0 字节的缓存文件。预期应优雅处理。分析发现 `read()` 依赖文件存在性检查（`exists()` 方法），对空文件的处理取决于 DuckDB 的 `read_parquet()` 行为。

**test_random_bytes_in_cache_returns_empty**: 用随机字节替换缓存内容。与截断测试类似，验证错误处理路径。

### 测试组 2：TestCacheSchemaMismatch — 缓存 Schema 变更后的一致性

包含 4 个子测试，验证当缓存的 schema 发生变化时系统的一致性保障。

**test_write_different_schema_overwrites_cleanly**: 用不同列集覆盖写入缓存。验证旧列是否被完全替换。静态分析确认 `put()` 方法直接覆盖 parquet 文件（先写临时文件再 rename），旧数据会被完整替换。

**test_meta_mismatch_with_data**: 手动修改 `_meta.json` 使其声明的列与实际 parquet 文件不一致。预期读取时不会因 meta 与实际数据不匹配而崩溃。分析确认 `read()` 直接查询 parquet 而不依赖 meta，但 `is_ready()` 检查可能返回错误的就绪状态。

### 测试组 3：TestFileLockContention — 文件锁竞争与异常

包含 5 个子测试，验证文件锁和 merge 操作在异常场景下的行为。

**test_stale_lock_file_does_not_prevent_acquire**: 模拟残留锁文件（旧进程 PID）。在 Linux 上 `fcntl.flock()` 基于文件描述符而非 PID，因此残留锁文件不会阻塞新进程获取。但 Windows 上 `msvcrt.locking()` 的行为可能不同。

**test_lock_timeout_on_held_lock**: 验证同一进程内递归获取锁的行为。`fcntl.flock()` 允许同一进程递归获取，因此此测试在同一进程内不会触发超时。

**test_merge_without_temp_files_raises_or_returns_empty**: 调用 `merge()` 但不存在任何临时文件。分析发现 `store.py` 第 168-171 行：当 `tmp_files` 为空时返回 `Path("")`，这是一个空路径字符串，调用方可能误判为有效结果。

**test_merge_with_partial_done_markers**: 部分临时文件缺少 `.done` 标记。`merge()` 方法会跳过没有 `.done` 标记的文件，但如果所有文件都缺少 `.done` 标记，将抛出 `RuntimeError("No completed temp files...")`。

**test_merge_with_empty_temp_file**: 临时文件包含空 DataFrame。DuckDB 的 `union_by_name=true` 可以处理空文件，但合并后的行顺序可能受影响。

## 发现的 Bug 列表

**Bug 1（中等严重）**: `FactorStore.merge()` 在无临时文件时返回 `Path("")` 而非抛出明确异常。调用方如果检查 `result.exists()`，空路径的行为取决于操作系统，可能导致静默失败。位于 `store.py` 第 168-171 行。

**Bug 2（中等严重）**: `FactorStore.read()` 对损坏的 parquet 文件返回空 DataFrame，但 `FactorStore.exists()` 仍返回 `True`。这导致调用方无法区分"数据不存在"和"数据已损坏"两种情况。位于 `store.py` 第 253-262 行和 第 312 行。

**Bug 3（低严重）**: `DataCache._evict_oldest()` 在缓存为空时调用 `min()` 会抛出 `ValueError`。如果 `max_items` 被设置为 0 或负数，`put()` 会立即触发此崩溃。位于 `memory.py` 第 72-74 行。

**Bug 4（低严重）**: `FactorStore.write()` 使用 `index=False` 写入 parquet（第 218 行），但 `read()` 期望数据有索引列。单进程写入模式创建的数据在读取时索引信息丢失。

**Bug 5（低严重）**: `FactorStore.merge()` 的 SQL 查询直接使用文件路径字符串拼接（第 195 行），如果路径中包含单引号字符会导致 SQL 语法错误。虽然实际路径不太可能包含引号，但缺乏参数化或转义是潜在的安全问题。

## 代码薄弱环节分析

**最薄弱环节**: `FactorStore.merge()` 方法是本次测试中最脆弱的代码路径。它涉及多个协作步骤：扫描临时文件、检查 `.done` 标记、获取文件锁、构建 SQL 查询、执行合并、清理临时文件。其中任何一步的异常都可能导致不一致状态。特别是当合并过程中进程崩溃时，可能残留 `.lock` 文件和部分清理的临时文件。

**次薄弱环节**: `DataCache` 的逐出逻辑（`_evict_oldest`）缺少对空缓存的防护，虽然正常配置下不会触发，但在边界配置（`max_items=0`）或竞态条件下可能崩溃。

**测试建议**: 后续应补充以下测试方向：(1) 大文件（>1GB）的缓存写入和读取性能，(2) 跨进程并发写入时的锁竞争压力测试，(3) 文件系统权限异常（只读目录、磁盘满）下的降级行为。

## 环境说明

由于 VM 环境中缺少 `duckdb` 和 `akshare` 依赖，pytest 测试无法直接运行。测试文件已使用 `HAS_DUCKDB` 标志实现 pyarrow/csv 回退逻辑，可在完整环境中运行。本报告中的 bug 发现基于静态代码分析。

测试文件: `tests/test_edge_case_20260426.py`

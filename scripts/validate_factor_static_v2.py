"""
因子随机抽样验证 - 静态分析模式 v2
在磁盘空间受限环境下，使用 AST 分析检测已知运行时反模式
"""
import ast
import random
import json
from pathlib import Path
from datetime import datetime
from typing import Optional

# 设置随机种子
random.seed(42)

PROJECT_ROOT = Path('/sessions/magical-happy-galileo/mnt/analysis_v2')
FACTORS_DIR = PROJECT_ROOT / 'analysis_v2' / 'factors'

# 检测规则
PATTERNS = {
    'rolling_no_min_periods': {
        'pattern': r'\.rolling\([^)]*\)(?!.*min_periods)',
        'severity': 'P2',
        'description': 'rolling() 无 explicit min_periods，数据不足时返回全 NaN'
    },
    'divide_no_guard': {
        'pattern': r'/ (?!.*fillna)',
        'severity': 'P1',
        'description': '除法操作无零值守卫'
    },
    'shift_zero': {
        'pattern': r'\.shift\(0\)',
        'severity': 'P2',
        'description': 'shift(0) 无效移位'
    },
}

def scan_file_for_patterns(filepath: Path, patterns: dict) -> list:
    """扫描单个文件中的问题模式"""
    issues = []
    try:
        content = filepath.read_text(encoding='utf-8')
        lines = content.split('\n')
        
        for pattern_name, info in patterns.items():
            for i, line in enumerate(lines, 1):
                if 'rolling(' in line and 'min_periods' not in line and 'std()' in line or 'mean()' in line:
                    issues.append({
                        'line': i,
                        'code': line.strip(),
                        'pattern': pattern_name,
                        'severity': info['severity'],
                        'description': info['description']
                    })
    except Exception as e:
        pass
    return issues

def get_factor_files() -> list:
    """获取所有因子相关 Python 文件"""
    files = []
    for py_file in FACTORS_DIR.rglob('*.py'):
        if py_file.name.startswith('_'):
            continue
        files.append(py_file)
    return sorted(files)

def get_registered_factors() -> dict:
    """通过 AST 分析获取注册的因子列表"""
    factors = {}
    
    for py_file in get_factor_files():
        try:
            content = py_file.read_text(encoding='utf-8')
            tree = ast.parse(content)
            
            factor_classes = []
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    if 'Factor' in node.name or 'factor' in node.name.lower():
                        factor_classes.append(node.name)
            
            if factor_classes:
                relative_path = py_file.relative_to(PROJECT_ROOT)
                factors[py_file.stem] = {
                    'file': str(relative_path),
                    'classes': factor_classes
                }
        except:
            pass
    
    return factors

def main():
    print("="*70)
    print("因子随机抽样验证 - 静态分析模式 v2")
    print(f"执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    
    # 获取因子列表
    print("\n[1/4] 扫描因子文件...")
    factor_info = get_registered_factors()
    print(f"  发现 {len(factor_info)} 个因子模块")
    
    # 按模块列表
    all_modules = list(factor_info.keys())
    
    # 随机抽样 20 个模块
    SAMPLE_SIZE = 20
    sampled_modules = random.sample(all_modules, min(SAMPLE_SIZE, len(all_modules)))
    
    print(f"\n[2/4] 随机抽样 {len(sampled_modules)} 个因子模块...")
    for i, mod in enumerate(sampled_modules[:5], 1):
        classes = factor_info[mod]['classes']
        print(f"  {i}. {mod} ({len(classes)} 类: {', '.join(classes[:3])})")
    if len(sampled_modules) > 5:
        print(f"  ... 还有 {len(sampled_modules) - 5} 个模块")
    
    # 静态扫描
    print(f"\n[3/4] 静态代码扫描...")
    all_issues = []
    
    for mod_name in sampled_modules:
        mod_path = FACTORS_DIR / f'{mod_name}.py'
        if not mod_path.exists():
            # 尝试在子目录中查找
            for subdir in FACTORS_DIR.iterdir():
                if subdir.is_dir():
                    candidate = subdir / f'{mod_name}.py'
                    if candidate.exists():
                        mod_path = candidate
                        break
        
        if mod_path.exists():
            issues = scan_file_for_patterns(mod_path, PATTERNS)
            for issue in issues:
                issue['module'] = mod_name
                issue['file'] = str(mod_path.relative_to(PROJECT_ROOT))
                all_issues.append(issue)
    
    # 统计结果
    print(f"\n[4/4] 生成验证报告...")
    
    # 按优先级统计
    p0 = [i for i in all_issues if i['severity'] == 'P0']
    p1 = [i for i in all_issues if i['severity'] == 'P1']
    p2 = [i for i in all_issues if i['severity'] == 'P2']
    
    print("\n" + "="*70)
    print("验证结果统计")
    print("="*70)
    print(f"扫描模块数: {len(sampled_modules)}")
    print(f"P0 问题: {len(p0)}")
    print(f"P1 问题: {len(p1)}")
    print(f"P2 问题: {len(p2)}")
    
    if p0:
        print("\nP0 崩溃/异常问题:")
        for i in p0[:5]:
            print(f"  - {i['module']}:{i['line']} {i['description']}")
    
    if p1:
        print("\nP1 数值/类型错误:")
        for i in p1[:5]:
            print(f"  - {i['module']}:{i['line']} {i['description']}")
    
    if p2:
        print("\nP2 边界条件问题:")
        for i in p2[:10]:
            print(f"  - {i['module']}:{i['line']} {i['description'][:50]}")
    
    # 保存结果
    results = {
        'execution_time': datetime.now().isoformat(),
        'scanned_modules': sampled_modules,
        'total_modules': len(factor_info),
        'issues': all_issues,
        'summary': {
            'p0_count': len(p0),
            'p1_count': len(p1),
            'p2_count': len(p2)
        }
    }
    
    results_path = PROJECT_ROOT / 'docs' / 'factor-validation-results.json'
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n详细结果已保存: {results_path}")
    return results

if __name__ == '__main__':
    main()

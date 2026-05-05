import sys
import subprocess

test_file = "tests/test_edge_case_cross_market_20260502.py"
result = subprocess.run([sys.executable, "-m", "pytest", test_file, "-v"], capture_output=True, text=True)
print("STDOUT:", result.stdout)
print("STDERR:", result.stderr)

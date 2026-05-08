"""
只算 CSV 里 900 只股票的因子，与主进程互补运行
使用 FileLock 保证不相互覆盖
"""
import os, sys, time, subprocess

PROJECT = "/Users/fengzhi/Downloads/git2/analysis_v2"
os.chdir(PROJECT)

symbols = []
with open("data_cache/ml_data/factors/2024/factors_20240102.csv") as f:
    next(f)
    for line in f:
        sym = line.split(",")[0].strip().replace(".XSHE", ".SZ").replace(".XSHG", ".SH")
        symbols.append(sym)

print(f"Symbols: {len(symbols)}")
print(f"Range: 2024-01-02 ~ 2025-12-31")
print(f"Log: factor_900.log")

env = os.environ.copy()
for k in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    env.pop(k, None)
env["MPLBACKEND"] = "Agg"
env["PYTHONUNBUFFERED"] = "1"

PYTHON = f"{PROJECT}/.venv312/bin/python"
cmd = [PYTHON, "-m", "analysis_v2.factor_compute.runner",
       "--start-date", "2024-01-02", "--end-date", "2025-12-31",
       "--symbols"] + symbols

with open("factor_900.log", "w") as log:
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
    print(f"PID: {proc.pid}")
    proc.wait()

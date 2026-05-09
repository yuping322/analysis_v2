# -*- coding: utf-8 -*-
import pandas as pd
import datetime
import requests
import os
import time
import hmac
import hashlib
import base64
import urllib.parse

from analysis_v2.data.router import AutoDataSource

ds = AutoDataSource()

DINGTALK_SECRET = os.environ.get("DINGTALK_SECRET", "")
DINGTALK_TOKEN = os.environ.get("DINGTALK_TOKEN", "")
from pathlib import Path
proj_root = Path(__file__).resolve().parent
SAVE_PATH = os.environ.get("REPURCHASE_SAVE_PATH", str(proj_root / "data_cache" / "commercial" / "repurchase"))

if not DINGTALK_SECRET or not DINGTALK_TOKEN:
    print("[错误] 缺少环境变量 DINGTALK_SECRET / DINGTALK_TOKEN")
    import sys
    sys.exit(1)

timestamp = str(round(time.time() * 1000))
secret_enc = DINGTALK_SECRET.encode('utf-8')
string_to_sign = '{}\n{}'.format(timestamp, DINGTALK_SECRET)
string_to_sign_enc = string_to_sign.encode('utf-8')
hmac_code = hmac.new(secret_enc, string_to_sign_enc, digestmod=hashlib.sha256).digest()
sign = urllib.parse.quote_plus(base64.b64encode(hmac_code))
DINGTALK_WEBHOOK = f"https://oapi.dingtalk.com/robot/send?access_token={DINGTALK_TOKEN}&timestamp={timestamp}&sign={sign}"

# ====== 钉钉发送 Markdown ======
def send_dingtalk_md(content):
    headers = {"Content-Type": "application/json"}
    payload = {
        "msgtype": "text",
        "text": {"content": content}
    }
    try:
        response = requests.post(DINGTALK_WEBHOOK, json=payload, headers=headers, timeout=5)
        print(f"[通知结果] 状态码: {response.status_code}, 响应: {response.text}")
    except Exception as e:
        print(f"[错误] 发送钉钉通知失败: {e}")


# ====== 涨跌幅计算 ======
def get_pct(code, start, end):
    try:
        df = ds.get_stock_daily(code, start_date=start, end_date=end, adjust="qfq")
        if df.empty:
            return 0
        open_price = df["open"].iloc[0]
        close_price = df["close"].iloc[-1]
        return (close_price - open_price) / open_price
    except Exception:
        return 0


# ====== 获取回购数据并计算占比 ======
def get_repurchase(days):
    cutoff = datetime.datetime.now() - datetime.timedelta(days=days)
    cutoff_str = cutoff.strftime("%Y%m%d")
    df = ds.get_repurchase_data(symbol=None, start_date=cutoff_str)
    df["回购起始时间"] = pd.to_datetime(df["回购起始时间"], errors="coerce")
    df2 = df[df["回购起始时间"] >= cutoff].copy()

    # 回购金额(亿)
    def compute_amount(row):
        if pd.notnull(row.get("已回购金额")):
            return float(row["已回购金额"]) / 1e8
        elif pd.notnull(row.get("计划回购金额区间-上限")):
            return float(row["计划回购金额区间-上限"]) / 1e8
        else:
            return 0.0

    df2["回购金额(亿)"] = df2.apply(compute_amount, axis=1)

    # 总市值(亿) - 使用成交额近似
    total_values = []
    for code in df2["股票代码"]:
        try:
            daily_df = ds.get_stock_daily(code, count=1, adjust="qfq")
            total_value = daily_df["amount"].iloc[-1] / 1e8
        except:
            total_value = 1
        total_values.append(total_value)
    df2["总市值(亿)"] = total_values

    # 回购占比
    df2["回购占比(%)"] = df2["回购金额(亿)"] / df2["总市值(亿)"] * 100

    # 窗口期涨跌幅
    start = (datetime.datetime.now() - datetime.timedelta(days=days)).strftime("%Y%m%d")
    end = datetime.datetime.now().strftime("%Y%m%d")
    df2["涨跌幅"] = [get_pct(code, start, end) * 100 for code in df2["股票代码"]]

    return df2


# ====== 生成交易信号 ======
def generate_signals(df, max_stocks=10):
    """
    信号过滤逻辑：
    - min 0.05亿
    - 排除已完成
    - 按回购金额排序取前 max_stocks 只
    """
    df = df.copy()

    # 最小金额过滤
    df = df[df["回购金额(亿)"] >= 0.05]
    if df.empty:
        return df

    # 排除已完成的
    if "实施进度" in df.columns:
        df = df[~df["实施进度"].astype(str).str.contains("已完成", na=False)]

    # 按金额排序，取前 max_stocks 只
    df = df.sort_values("回购金额(亿)", ascending=False)
    df = df.head(max_stocks)

    return df


# ====== 主 handler ======
def handler(event, context):
    today_str = datetime.datetime.now().strftime("%Y-%m-%d")

    # 获取各窗口回购数据
    df_2 = get_repurchase(2)
    df_7 = get_repurchase(7)
    df_30 = get_repurchase(30)
    df_90 = get_repurchase(90)

    # 保存 CSV
    save_path = SAVE_PATH
    os.makedirs(save_path, exist_ok=True)
    df_2.to_csv(f"{save_path}/repurchase_2d_{today_str}.csv", index=False)
    df_7.to_csv(f"{save_path}/repurchase_7d_{today_str}.csv", index=False)
    df_30.to_csv(f"{save_path}/repurchase_30d_{today_str}.csv", index=False)
    df_90.to_csv(f"{save_path}/repurchase_90d_{today_str}.csv", index=False)

    # 生成交易信号（最近2天发布 + 限制 top 10）
    signals = generate_signals(df_2, max_stocks=10)

    # 构建消息
    md_lines = [f"【回购交易信号 - {today_str}】\n"]
    md_lines.append(f"策略：最近2天发布 | 最小0.05亿 | 取前10只 | 建议持仓3-5天")
    md_lines.append(f"今日信号：{len(signals)} 只\n")

    if not signals.empty:
        md_lines.append("（按回购金额排序）\n")
        for i, row in signals.iterrows():
            name = row.get('股票简称', row.get('股票代码', '未知'))
            code = row.get('股票代码', '')
            amount = row.get('回购金额(亿)', 0)
            ratio = row.get('回购占比(%)', 0)
            progress = row.get('实施进度', '未知')
            chg = row.get('涨跌幅', 0)

            md_lines.append(f"{name} ({code})")
            md_lines.append(f"  回购金额: {amount:.2f}亿 | 占比: {ratio:.3f}% | 进度: {progress} | 涨跌幅: {chg:+.2f}%")
            md_lines.append("")

        md_lines.append("操作建议：收盘前买入，持有3-5个交易日")
    else:
        md_lines.append("今日无交易信号")

    md_content = "\n".join(md_lines)
    send_dingtalk_md(md_content)

    return "ok"


# ====== 本地调试 ======
if __name__ == "__main__":
    handler({}, {})
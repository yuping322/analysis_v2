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
        df = ds.get_stock_daily(symbol=code, start_date=start, end_date=end, adjust="qfq")
        if df.empty:
            return 0
        open_price = df["开盘"].iloc[0]
        close_price = df["收盘"].iloc[-1]
        return (close_price - open_price) / open_price
    except:
        return 0


# ====== 获取回购数据并计算占比 ======
def get_repurchase(days):
    df = ds.get_repurchase_data(symbol=None)
    df["回购起始时间"] = pd.to_datetime(df["回购起始时间"], errors="coerce")
    cutoff = datetime.datetime.now() - datetime.timedelta(days=days)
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

    # 尝试获取最新总市值（亿）
    total_values = []
    for code in df2["股票代码"]:
        try:
            daily_df = ds.get_stock_daily(symbol=code, adjust="qfq")
            total_value = daily_df["成交额"].iloc[-1] / 1e8  # 简化使用成交额近似市值
        except:
            total_value = 1  # 防止除0
        total_values.append(total_value)
    df2["总市值(亿)"] = total_values

    # 回购占比
    df2["回购占比(%)"] = df2["回购金额(亿)"] / df2["总市值(亿)"] * 100

    # 涨跌幅
    start = (datetime.datetime.now() - datetime.timedelta(days=days)).strftime("%Y%m%d")
    end = datetime.datetime.now().strftime("%Y%m%d")
    df2["涨跌幅"] = [get_pct(code, start, end) * 100 for code in df2["股票代码"]]

    return df2


# ====== 主 handler ======
def handler(event, context):
    today_str = datetime.datetime.now().strftime("%Y-%m-%d")
    
    df_7 = get_repurchase(7)
    df_30 = get_repurchase(30)
    df_90 = get_repurchase(90)

    # 保存 CSV
    save_path = "./data/"
    os.makedirs(save_path, exist_ok=True)
    df_7.to_csv(f"{save_path}/repurchase_7d_{today_str}.csv", index=False)
    df_30.to_csv(f"{save_path}/repurchase_30d_{today_str}.csv", index=False)
    df_90.to_csv(f"{save_path}/repurchase_90d_{today_str}.csv", index=False)

    # 构建 Markdown
    md_lines = [f"**【回购监控 - {today_str}】**\n"]
    md_lines.append(f"- 最近 7 天回购：{len(df_7)} 家")
    md_lines.append(f"- 最近 30 天回购：{len(df_30)} 家")
    md_lines.append(f"- 最近 90 天回购：{len(df_90)} 家\n")

    # 最近7天 → 全部
    if not df_7.empty:
        md_lines.append("**（最近 7 日回购 - 全部）**")
        for _, row in df_7.iterrows():
            line = f"- {row['股票简称']} ({row['股票代码']})  \n"
            line += f"  - 回购金额: {row.get('回购金额(亿)',0):.2f} 亿，回购占比: {row.get('回购占比(%)',0):.2f}%  \n"
            line += f"  - 涨跌幅(7日): {row.get('涨跌幅',0):.2f}%"
            md_lines.append(line)

    # 最近30天 → 回购占比 Top 10
    if not df_30.empty:
        md_lines.append("**（最近 30 日回购 - 回购占比 Top 10）**")
        for _, row in df_30.sort_values(by="回购占比(%)", ascending=False).head(10).iterrows():
            line = f"- {row['股票简称']} ({row['股票代码']})  \n"
            line += f"  - 回购金额: {row.get('回购金额(亿)',0):.2f} 亿，回购占比: {row.get('回购占比(%)',0):.2f}%  \n"
            line += f"  - 涨跌幅(30日): {row.get('涨跌幅',0):.2f}%"
            md_lines.append(line)

    # 最近90天 → 回购占比 Top 10
    if not df_90.empty:
        md_lines.append("**（最近 90 日回购 - 回购占比 Top 10）**")
        for _, row in df_90.sort_values(by="回购占比(%)", ascending=False).head(10).iterrows():
            line = f"- {row['股票简称']} ({row['股票代码']})  \n"
            line += f"  - 回购金额: {row.get('回购金额(亿)',0):.2f} 亿，回购占比: {row.get('回购占比(%)',0):.2f}%  \n"
            line += f"  - 涨跌幅(90日): {row.get('涨跌幅',0):.2f}%"
            md_lines.append(line)

    md_content = "\n\n".join(md_lines)
    send_dingtalk_md(md_content)

    return "ok"


# ====== 本地调试 ======
if __name__ == "__main__":
    handler({}, {})

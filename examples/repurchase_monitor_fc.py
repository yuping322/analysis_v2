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


# ====== 生成交易信号（只取今日新增） ======
def generate_signals(df):
    """
    只取最近2天内新公告的回购信号：
    - 最新公告日期在2天内
    - 回购金额 >= 0.05亿
    - 排除已完成的
    - 按金额排序，取前5只
    """
    df = df.copy()
    
    # 只取最近2天内公告的
    df["最新公告日期"] = pd.to_datetime(df["最新公告日期"], errors="coerce")
    today = pd.Timestamp.now().normalize()
    df = df[df["最新公告日期"] >= (today - pd.Timedelta(days=1))]
    
    if df.empty:
        return df
    
    # 最小金额过滤
    df = df[df["回购金额(亿)"] >= 0.05]
    if df.empty:
        return df
    
    # 排除已完成的
    df = df[~df.get("实施进度", "").astype(str).str.contains("已完成", na=False)]
    
    # 按金额排序，只取前5只
    df = df.sort_values("回购金额(亿)", ascending=False).head(5)
    
    return df


# ====== 主 handler ======
def handler(event, context):
    today_str = datetime.datetime.now().strftime("%Y-%m-%d")
    
    df_7 = get_repurchase(7)
    df_30 = get_repurchase(30)
    df_90 = get_repurchase(90)

    # 保存 CSV（原版格式不变）
    save_path = "./data/"
    os.makedirs(save_path, exist_ok=True)
    df_7.to_csv(f"{save_path}/repurchase_7d_{today_str}.csv", index=False)
    df_30.to_csv(f"{save_path}/repurchase_30d_{today_str}.csv", index=False)
    df_90.to_csv(f"{save_path}/repurchase_90d_{today_str}.csv", index=False)

    # 生成交易信号（30d + top30% + min 0.05亿）
    signals = generate_signals(df_30)

    # 构建 Markdown（只返回信号）
    md_lines = [f"**【回购交易信号 - {today_str}】**\n"]
    md_lines.append(f"策略：30天窗口 | top30%金额 | 最小0.05亿 | 建议持仓3-5天")
    md_lines.append(f"今日信号：{len(signals)} 只\n")

    if not signals.empty:
        md_lines.append("**（按回购金额排序）**")
        for _, row in signals.iterrows():
            line = f"- {row['股票简称']} ({row['股票代码']})  \n"
            line += f"  - 回购金额: {row.get('回购金额(亿)',0):.2f} 亿，回购占比: {row.get('回购占比(%)',0):.2f}%  \n"
            line += f"  - 实施进度: {row.get('实施进度','未知')}，涨跌幅: {row.get('涨跌幅',0):.2f}%"
            md_lines.append(line)
        md_lines.append("")
        md_lines.append("💡 操作建议：收盘前买入，持有3-5个交易日观察")
    else:
        md_lines.append("今日无交易信号")

    md_content = "\n\n".join(md_lines)
    send_dingtalk_md(md_content)

    return "ok"


# ====== 本地调试 ======
if __name__ == "__main__":
    handler({}, {})

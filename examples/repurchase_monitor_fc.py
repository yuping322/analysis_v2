# -*- coding: utf-8 -*-
"""
回购信号监控 - 阿里云 FC 版（最小改动）
在原版基础上：
  1. 保留原版数据格式和目录 /home/data/
  2. 新增 signals_*.csv 交易信号文件
  3. 钉钉只返回 signals 信号（可执行）
"""
import akshare as ak
import pandas as pd
import datetime
import requests
import os
import time
import hmac
import hashlib
import base64
import urllib.parse

import oss2

# ====== 钉钉 webhook 签名（原版） ======
timestamp = str(round(time.time() * 1000))
secret = 'SECa6fcfa682656a9cac4291a47b220d6d4b3a1afd66f1f33d8cd458d4aa7ae305d'
secret_enc = secret.encode('utf-8')
string_to_sign = '{}\n{}'.format(timestamp, secret)
string_to_sign_enc = string_to_sign.encode('utf-8')
hmac_code = hmac.new(secret_enc, string_to_sign_enc, digestmod=hashlib.sha256).digest()
sign = urllib.parse.quote_plus(base64.b64encode(hmac_code))
DINGTALK_WEBHOOK = "https://oapi.dingtalk.com/robot/send?access_token=d3e2769e9e19d7d9e8c1596430225873aa78603e2f854c83053ce8bb27ff6546"
DINGTALK_WEBHOOK = DINGTALK_WEBHOOK + "&timestamp=" + timestamp + "&sign=" + sign

# ====== OSS 配置 ======
OSS_ACCESS_KEY_ID = 'LTAI5tFiwjo85piXWPyzpLnM'
OSS_ACCESS_KEY_SECRET = 'LYzMDOa1VxXmiZ7GGZo2mGjg6VSGgD'
OSS_ENDPOINT = 'https://oss-cn-hangzhou.aliyuncs.com'
OSS_BUCKET_NAME = 'test123432'
OSS_PREFIX = 'stock_announcement/'

# ====== 信号参数（回测验证） ======
SIGNAL_LOOKBACK = 30      # 30天窗口
SIGNAL_MIN_AMOUNT = 0.05  # 最小0.05亿
SIGNAL_TOP_PCT = 0.30     # top30%
SIGNAL_HOLD_DAYS = 5      # 建议持仓5天


# ====== 钉钉发送（原版） ======
def send_dingtalk_md(content):
    headers = {"Content-Type": "application/json"}
    payload = {
        "msgtype": "markdown",
        "markdown": {
            "title": "回购交易信号",
            "text": content
        }
    }
    try:
        response = requests.post(DINGTALK_WEBHOOK, json=payload, headers=headers, timeout=5)
        print(f"[通知结果] 状态码: {response.status_code}, 响应: {response.text}")
    except Exception as e:
        print(f"[错误] 发送钉钉通知失败: {e}")


# ====== OSS 上传 ======
def upload_oss(local_path, oss_key):
    try:
        auth = oss2.Auth(OSS_ACCESS_KEY_ID, OSS_ACCESS_KEY_SECRET)
        bucket = oss2.Bucket(auth, OSS_ENDPOINT, OSS_BUCKET_NAME)
        bucket.put_object_from_file(oss_key, local_path)
        print(f"[OSS] 上传成功: {oss_key}")
    except Exception as e:
        print(f"[OSS] 上传失败: {e}")


# ====== 涨跌幅计算（原版） ======
def get_pct(code, start, end):
    try:
        df = ak.stock_zh_a_hist(symbol=code, period="daily", start_date=start, end_date=end, adjust="qfq")
        if df.empty:
            return 0
        open_price = df["开盘"].iloc[0]
        close_price = df["收盘"].iloc[-1]
        return (close_price - open_price) / open_price
    except:
        return 0


# ====== 获取回购数据（原版逻辑） ======
def get_repurchase(days):
    df = ak.stock_repurchase_em()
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

    # 总市值（亿）
    total_values = []
    for code in df2["股票代码"]:
        try:
            daily_df = ak.stock_zh_a_daily(symbol=code, adjust="qfq")
            total_value = daily_df["成交额"].iloc[-1] / 1e8
        except:
            total_value = 1
        total_values.append(total_value)
    df2["总市值(亿)"] = total_values

    # 回购占比
    df2["回购占比(%)"] = df2["回购金额(亿)"] / df2["总市值(亿)"] * 100

    # 涨跌幅
    start = (datetime.datetime.now() - datetime.timedelta(days=days)).strftime("%Y%m%d")
    end = datetime.datetime.now().strftime("%Y%m%d")
    df2["涨跌幅"] = [get_pct(code, start, end) * 100 for code in df2["股票代码"]]

    return df2


# ====== 生成交易信号（新增） ======
def generate_signals(df_30d):
    """基于30天数据生成交易信号"""
    df = df_30d.copy()
    
    # 过滤：最小金额
    df = df[df["回购金额(亿)"] >= SIGNAL_MIN_AMOUNT]
    if df.empty:
        return df
    
    # 过滤：top30%金额
    thresh = df["回购金额(亿)"].quantile(1 - SIGNAL_TOP_PCT)
    df = df[df["回购金额(亿)"] >= thresh]
    
    # 过滤：排除已完成
    df = df[~df.get("实施进度", "").astype(str).str.contains("已完成", na=False)]
    
    # 排序
    df = df.sort_values("回购金额(亿)", ascending=False)
    
    # 标记置信度
    df["signal_confidence"] = "中"
    high = (df["回购占比(%)"].fillna(0) > 1.0) & (df["回购金额(亿)"] > 1.0)
    df.loc[high, "signal_confidence"] = "高"
    
    # 标记是否新信号（3天内公告）
    today = pd.Timestamp.now().normalize()
    df["最新公告日期"] = pd.to_datetime(df["最新公告日期"], errors="coerce")
    df["is_new_signal"] = (today - df["最新公告日期"]).dt.days <= 3
    
    return df


# ====== 主 handler ======
def handler(event, context):
    today_str = datetime.datetime.now().strftime("%Y-%m-%d")
    print(f"========== 回购监控: {today_str} ==========")
    
    df_7 = get_repurchase(7)
    df_30 = get_repurchase(30)
    df_90 = get_repurchase(90)

    # 保存 CSV（原版目录 /home/data/）
    save_path = "/home/data/"
    os.makedirs(save_path, exist_ok=True)
    
    file_7d = f"{save_path}/repurchase_7d_{today_str}.csv"
    file_30d = f"{save_path}/repurchase_30d_{today_str}.csv"
    file_90d = f"{save_path}/repurchase_90d_{today_str}.csv"
    
    df_7.to_csv(file_7d, index=False)
    df_30.to_csv(file_30d, index=False)
    df_90.to_csv(file_90d, index=False)
    
    print(f"[保存] 7d={len(df_7)} 30d={len(df_30)} 90d={len(df_90)}")
    
    # 上传 OSS
    upload_oss(file_7d, f"{OSS_PREFIX}repurchase_7d_{today_str}.csv")
    upload_oss(file_30d, f"{OSS_PREFIX}repurchase_30d_{today_str}.csv")
    upload_oss(file_90d, f"{OSS_PREFIX}repurchase_90d_{today_str}.csv")
    
    # ====== 生成交易信号（新增）======
    signals = generate_signals(df_30)
    file_signals = f"{save_path}/signals_{today_str}.csv"
    signals.to_csv(file_signals, index=False)
    upload_oss(file_signals, f"{OSS_PREFIX}signals_{today_str}.csv")
    print(f"[信号] 生成 {len(signals)} 只 -> {file_signals}")
    
    # ====== 钉钉通知（只发信号）======
    md_lines = [f"**【回购交易信号 - {today_str}】**\n"]
    md_lines.append(f"参数：30天窗口 | top30%金额 | 最小{SIGNAL_MIN_AMOUNT}亿 | 建议持仓{SIGNAL_HOLD_DAYS}天\n")
    md_lines.append(f"**今日信号：{len(signals)} 只**\n")
    
    # 高置信度
    high_df = signals[signals["signal_confidence"] == "高"]
    if not high_df.empty:
        md_lines.append("**🔥 高置信度（优先关注）**")
        for _, row in high_df.head(5).iterrows():
            md_lines.append(
                f"- **{row['股票简称']}** ({row['股票代码']}) | "
                f"{row['回购金额(亿)']:.2f}亿 | "
                f"占比 {row.get('回购占比(%)', 0):.2f}% | "
                f"{row.get('实施进度', '')}"
            )
        md_lines.append("")
    
    # 全部信号 TOP10
    md_lines.append("**📋 全部信号 TOP10**")
    for _, row in signals.head(10).iterrows():
        new_tag = "【新】" if row.get("is_new_signal", False) else ""
        md_lines.append(
            f"- {new_tag}{row['股票简称']} ({row['股票代码']}) | "
            f"{row['回购金额(亿)']:.2f}亿 | "
            f"{row.get('回购占比(%)', 0):.2f}% | "
            f"{row['signal_confidence']}置信"
        )
    
    md_lines.append(f"\n💡 **操作建议**：收盘前买入，持有 {SIGNAL_HOLD_DAYS} 个交易日观察")
    
    send_dingtalk_md("\n".join(md_lines))
    
    print("========== 完成 ==========")
    return "ok"


# ====== 本地调试 ======
if __name__ == "__main__":
    handler({}, {})

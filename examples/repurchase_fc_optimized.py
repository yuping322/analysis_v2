# -*- coding: utf-8 -*-
"""
回购信号监控 - 阿里云 FC 优化版

功能：
  1. 保留原版数据格式，生成 repurchase_7d/30d/90d CSV（兼容现有回测框架）
  2. 新增 signals_*.csv 交易信号文件（应用回测验证的最优参数）
  3. 钉钉只返回 signals 内容（可执行信号，简洁明了）
  4. OSS 上传全部文件

运行环境：阿里云函数计算（FC）
"""
import akshare as ak
import pandas as pd
import numpy as np
import datetime
import requests
import os
import time
import hmac
import hashlib
import base64
import urllib.parse
import logging

# 阿里云 OSS
import oss2

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# ====== 配置 ======
OSS_ACCESS_KEY_ID = os.environ.get('OSS_ACCESS_KEY_ID', 'LTAI5tFiwjo85piXWPyzpLnM')
OSS_ACCESS_KEY_SECRET = os.environ.get('OSS_ACCESS_KEY_SECRET', 'LYzMDOa1VxXmiZ7GGZo2mGjg6VSGgD')
OSS_ENDPOINT = os.environ.get('OSS_ENDPOINT', 'https://oss-cn-hangzhou.aliyuncs.com')
OSS_BUCKET_NAME = os.environ.get('OSS_BUCKET_NAME', 'test123432')
OSS_PREFIX = "stock_announcement/"

SAVE_PATH = "/home/data/"

DINGTALK_SECRET = os.environ.get('DINGTALK_SECRET', 'SECa6fcfa682656a9cac4291a47b220d6d4b3a1afd66f1f33d8cd458d4aa7ae305d')
DINGTALK_TOKEN = os.environ.get('DINGTALK_TOKEN', 'd3e2769e9e19d7d9e8c1596430225873aa78603e2f854c83053ce8bb27ff6546')

# 回测验证的最优参数（30d + top30% + min 0.05亿）
OPTIMAL_PARAMS = {
    "lookback_days": 30,
    "amount_filter": "top30pct",
    "min_amount": 0.05,
    "holding_days": 5,
}


# ====== 钉钉通知（只发信号）======
def get_dingtalk_webhook():
    timestamp = str(round(time.time() * 1000))
    secret_enc = DINGTALK_SECRET.encode('utf-8')
    string_to_sign = f"{timestamp}\n{DINGTALK_SECRET}"
    string_to_sign_enc = string_to_sign.encode('utf-8')
    hmac_code = hmac.new(secret_enc, string_to_sign_enc, digestmod=hashlib.sha256).digest()
    sign = urllib.parse.quote_plus(base64.b64encode(hmac_code))
    return f"https://oapi.dingtalk.com/robot/send?access_token={DINGTALK_TOKEN}&timestamp={timestamp}&sign={sign}"


def send_dingtalk_signals(title: str, signals_df: pd.DataFrame):
    """只发送交易信号（简洁版）"""
    if signals_df.empty:
        logger.info("无信号，跳过钉钉通知")
        return
    
    webhook = get_dingtalk_webhook()
    headers = {"Content-Type": "application/json"}
    
    # 构建 Markdown
    lines = [f"## {title}\n"]
    lines.append(f"**今日信号数：{len(signals_df)} 只** | 持仓建议：{OPTIMAL_PARAMS['holding_days']} 天\n")
    
    # 按置信度分组
    high_conf = signals_df[signals_df.get("confidence", "") == "高"]
    normal = signals_df[signals_df.get("confidence", "") != "高"]
    
    if not high_conf.empty:
        lines.append("**🔥 高置信度（推荐优先关注）**")
        for _, row in high_conf.head(5).iterrows():
            lines.append(
                f"- **{row['股票简称']}** ({row['股票代码']})  "
                f"回购 {row['回购金额(亿)']:.2f}亿  "
                f"占比 {row.get('回购占比(%)', 0):.2f}%  "
                f"进度：{row.get('实施进度', '未知')}"
            )
        lines.append("")
    
    if not normal.empty:
        lines.append("**📋 其他信号**")
        for _, row in normal.head(10).iterrows():
            lines.append(
                f"- {row['股票简称']} ({row['股票代码']})  "
                f"{row['回购金额(亿)']:.2f}亿  "
                f"占比 {row.get('回购占比(%)', 0):.2f}%"
            )
        lines.append("")
    
    lines.append("💡 **操作提示**：收盘前买入，持有 5 个交易日观察")
    
    payload = {
        "msgtype": "markdown",
        "markdown": {
            "title": title,
            "text": "\n".join(lines)
        }
    }
    
    try:
        resp = requests.post(webhook, json=payload, headers=headers, timeout=10)
        logger.info(f"钉钉通知发送成功: {resp.status_code}")
    except Exception as e:
        logger.error(f"钉钉通知发送失败: {e}")


# ====== OSS 上传 ======
def upload_to_oss(local_path: str, oss_key: str):
    try:
        auth = oss2.Auth(OSS_ACCESS_KEY_ID, OSS_ACCESS_KEY_SECRET)
        bucket = oss2.Bucket(auth, OSS_ENDPOINT, OSS_BUCKET_NAME)
        bucket.put_object_from_file(oss_key, local_path)
        logger.info(f"OSS 上传成功: {oss_key}")
        return True
    except Exception as e:
        logger.error(f"OSS 上传失败: {e}")
        return False


# ====== 数据获取（保留原版逻辑）======
def get_pct(code, start, end):
    """保留原版涨跌幅计算"""
    try:
        df = ak.stock_zh_a_hist(symbol=code, period="daily", start_date=start, end_date=end, adjust="qfq")
        if df.empty:
            return 0
        open_price = df["开盘"].iloc[0]
        close_price = df["收盘"].iloc[-1]
        return (close_price - open_price) / open_price
    except Exception:
        return 0


def get_repurchase(days):
    """保留原版回购数据处理逻辑"""
    df = ak.stock_repurchase_em()
    df["回购起始时间"] = pd.to_datetime(df["回购起始时间"], errors="coerce")
    cutoff = datetime.datetime.now() - datetime.timedelta(days=days)
    df2 = df[df["回购起始时间"] >= cutoff].copy()

    # 回购金额(亿)
    def compute_amount(row):
        if pd.notnull(row.get("已回购金额")) and float(row["已回购金额"]) > 0:
            return float(row["已回购金额"]) / 1e8
        elif pd.notnull(row.get("计划回购金额区间-上限")) and float(row["计划回购金额区间-上限"]) > 0:
            return float(row["计划回购金额区间-上限"]) / 1e8
        return 0.0

    df2["回购金额(亿)"] = df2.apply(compute_amount, axis=1)

    # 市值计算（优化：先批量获取全市场市值）
    try:
        spot_df = ak.stock_zh_a_spot_em()
        spot_df = spot_df.rename(columns={"代码": "股票代码", "总市值": "总市值_元"})
        spot_df["总市值(亿)"] = pd.to_numeric(spot_df["总市值_元"], errors="coerce") / 1e8
        df2 = df2.merge(spot_df[["股票代码", "总市值(亿)"]], on="股票代码", how="left")
    except Exception:
        # fallback: 逐只获取（保留原版兼容逻辑）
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


# ====== 信号生成（新增）======
def generate_signals(df_30d: pd.DataFrame) -> pd.DataFrame:
    """
    基于回测最优参数生成交易信号
    参数：30d窗口 + top30%金额 + min 0.05亿
    """
    df = df_30d.copy()
    
    # 最小金额过滤
    df = df[df["回购金额(亿)"] >= OPTIMAL_PARAMS["min_amount"]]
    if df.empty:
        return df
    
    # top30% 金额过滤
    thresh = df["回购金额(亿)"].quantile(0.7)
    df = df[df["回购金额(亿)"] >= thresh]
    
    # 排除已完成的
    df = df[~df.get("实施进度", "").astype(str).str.contains("已完成", na=False)]
    
    # 按金额排序
    df = df.sort_values("回购金额(亿)", ascending=False)
    
    # 标记置信度
    df["confidence"] = "中"
    high_conf = (df["回购占比(%)"].fillna(0) > 1.0) & (df["回购金额(亿)"] > 1.0)
    df.loc[high_conf, "confidence"] = "高"
    
    # 标记是否为新信号（3天内公告）
    today = pd.Timestamp.now().normalize()
    df["最新公告日期"] = pd.to_datetime(df["最新公告日期"], errors="coerce")
    df["is_new"] = (today - df["最新公告日期"]).dt.days <= 3
    
    return df


# ====== FC Handler ======
def handler(event, context):
    today_str = datetime.datetime.now().strftime("%Y-%m-%d")
    logger.info(f"========== 回购监控开始: {today_str} ==========")
    
    os.makedirs(SAVE_PATH, exist_ok=True)
    
    try:
        # 1. 获取数据（保留原版格式）
        logger.info("获取回购数据...")
        df_7 = get_repurchase(7)
        df_30 = get_repurchase(30)
        df_90 = get_repurchase(90)
        
        # 2. 保存原版 CSV（格式与原来完全一致）
        file_7d = f"{SAVE_PATH}/repurchase_7d_{today_str}.csv"
        file_30d = f"{SAVE_PATH}/repurchase_30d_{today_str}.csv"
        file_90d = f"{SAVE_PATH}/repurchase_90d_{today_str}.csv"
        
        df_7.to_csv(file_7d, index=False, encoding='utf-8-sig')
        df_30.to_csv(file_30d, index=False, encoding='utf-8-sig')
        df_90.to_csv(file_90d, index=False, encoding='utf-8-sig')
        
        logger.info(f"保存 CSV: 7d={len(df_7)} 30d={len(df_30)} 90d={len(df_90)}")
        
        # 3. 生成交易信号（新增）
        signals = generate_signals(df_30)
        file_signals = f"{SAVE_PATH}/signals_{today_str}.csv"
        signals.to_csv(file_signals, index=False, encoding='utf-8-sig')
        logger.info(f"生成信号: {len(signals)} 只 -> {file_signals}")
        
        # 4. 上传 OSS
        upload_to_oss(file_7d, f"{OSS_PREFIX}repurchase_7d_{today_str}.csv")
        upload_to_oss(file_30d, f"{OSS_PREFIX}repurchase_30d_{today_str}.csv")
        upload_to_oss(file_90d, f"{OSS_PREFIX}repurchase_90d_{today_str}.csv")
        upload_to_oss(file_signals, f"{OSS_PREFIX}signals_{today_str}.csv")
        
        # 5. 钉钉通知（只发信号）
        send_dingtalk_signals(f"回购信号 {today_str}", signals)
        
        logger.info("========== 回购监控完成 ==========")
        
        return {
            "status": "ok",
            "date": today_str,
            "repurchase_7d": len(df_7),
            "repurchase_30d": len(df_30),
            "repurchase_90d": len(df_90),
            "signals": len(signals),
        }
        
    except Exception as e:
        logger.exception("回购监控执行失败")
        # 发送错误通知
        try:
            webhook = get_dingtalk_webhook()
            requests.post(webhook, json={
                "msgtype": "text",
                "text": {"content": f"【错误】回购监控执行失败: {str(e)}"}
            }, headers={"Content-Type": "application/json"}, timeout=5)
        except:
            pass
        return {
            "status": "error",
            "message": str(e),
        }


# ====== 本地调试 ======
if __name__ == "__main__":
    result = handler({}, {})
    print(f"\n结果: {result}")

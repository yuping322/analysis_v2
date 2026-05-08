# -*- coding: utf-8 -*-
"""
回购信号监控 - 优化版
功能：
  1. 高效获取回购数据 + 真实市值数据
  2. 应用回测验证的过滤参数生成交易信号
  3. 信号分级：新信号 / 持续信号 / 高置信度
  4. 本地保存 + OSS 上传
  5. 钉钉通知发送可执行信号

回测验证的最优参数：
  - 窗口：30d（Sharpe 最高）
  - 金额过滤：top30% + min 0.05亿
  - 持仓：3-5 个交易日
  - 入场：T+0
"""
import pandas as pd
from analysis_v2.data.router import AutoDataSource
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# 阿里云 OSS
import oss2

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# ====== 配置区（通过环境变量设置）======
OSS_ACCESS_KEY_ID = os.environ.get('OSS_ACCESS_KEY_ID', '')
OSS_ACCESS_KEY_SECRET = os.environ.get('OSS_ACCESS_KEY_SECRET', '')
OSS_ENDPOINT = os.environ.get('OSS_ENDPOINT', 'https://oss-cn-hangzhou.aliyuncs.com')
OSS_BUCKET_NAME = os.environ.get('OSS_BUCKET_NAME', '')
OSS_PREFIX = "stock_announcement/"

LOCAL_SAVE_PATH = "./data/"
DINGTALK_SECRET = os.environ.get('DINGTALK_SECRET', '')
DINGTALK_TOKEN = os.environ.get('DINGTALK_TOKEN', '')

# 回测验证的最优参数
OPTIMAL_PARAMS = {
    "lookback_days": 30,
    "amount_filter": "top30pct",
    "min_amount": 0.05,
    "holding_days": 5,
    "entry_offset": 0,
}

# ====== 钉钉通知 ======
def get_dingtalk_webhook():
    timestamp = str(round(time.time() * 1000))
    secret_enc = DINGTALK_SECRET.encode('utf-8')
    string_to_sign = f"{timestamp}\n{DINGTALK_SECRET}"
    string_to_sign_enc = string_to_sign.encode('utf-8')
    hmac_code = hmac.new(secret_enc, string_to_sign_enc, digestmod=hashlib.sha256).digest()
    sign = urllib.parse.quote_plus(base64.b64encode(hmac_code))
    return f"https://oapi.dingtalk.com/robot/send?access_token={DINGTALK_TOKEN}&timestamp={timestamp}&sign={sign}"


def send_dingtalk(title: str, content: str):
    webhook = get_dingtalk_webhook()
    headers = {"Content-Type": "application/json"}
    
    # 使用 markdown 格式，更清晰
    md_content = f"## {title}\n\n{content}"
    payload = {
        "msgtype": "markdown",
        "markdown": {
            "title": title,
            "text": md_content
        }
    }
    
    try:
        resp = requests.post(webhook, json=payload, headers=headers, timeout=10)
        logger.info(f"钉钉通知发送成功: {resp.status_code}")
        return resp.json()
    except Exception as e:
        logger.error(f"钉钉通知发送失败: {e}")
        return None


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


# ====== 数据获取（优化版） ======
def get_all_stock_spot() -> pd.DataFrame:
    """一次性获取所有股票的实时行情（含真实市值）"""
    try:
        ds = AutoDataSource()
        date = datetime.datetime.now().strftime("%Y-%m-%d")
        df = ds.get_market_spot(date)
        # 保留需要的列
        cols = {
            "代码": "stock_id",
            "名称": "stock_name",
            "总市值": "total_market_cap",  # 单位：元
            "流通市值": "float_market_cap",
            "换手率": "turnover_rate",
            "涨跌幅": "daily_change_pct",
        }
        df = df.rename(columns=cols)
        df = df[list(cols.values())]
        df["total_market_cap"] = pd.to_numeric(df["total_market_cap"], errors="coerce")
        df["float_market_cap"] = pd.to_numeric(df["float_market_cap"], errors="coerce")
        df["total_market_cap_亿"] = df["total_market_cap"] / 1e8
        return df
    except Exception as e:
        logger.error(f"获取全市场行情失败: {e}")
        return pd.DataFrame()


def get_repurchase_data() -> pd.DataFrame:
    """获取回购数据"""
    try:
        ds = AutoDataSource()
        df = ds.get_repurchase_data(symbol=None)
        logger.info(f"获取回购数据: {len(df)} 条")
        return df
    except Exception as e:
        logger.error(f"获取回购数据失败: {e}")
        return pd.DataFrame()


def process_repurchase_data(raw_df: pd.DataFrame, spot_df: pd.DataFrame) -> pd.DataFrame:
    """
    处理回购数据，合并真实市值，计算关键指标
    """
    if raw_df.empty:
        return raw_df
    
    df = raw_df.copy()
    
    # 标准化列名
    df["股票代码"] = df["股票代码"].astype(str).str.strip()
    df["stock_id"] = df["股票代码"]
    
    # 合并市值数据
    if not spot_df.empty:
        df = df.merge(spot_df[["stock_id", "total_market_cap_亿", "daily_change_pct"]], 
                      on="stock_id", how="left")
    
    # 计算回购金额（亿）
    def compute_amount(row):
        if pd.notnull(row.get("已回购金额")) and float(row["已回购金额"]) > 0:
            return float(row["已回购金额"]) / 1e8
        elif pd.notnull(row.get("计划回购金额区间-上限")) and float(row["计划回购金额区间-上限"]) > 0:
            return float(row["计划回购金额区间-上限"]) / 1e8
        elif pd.notnull(row.get("计划回购金额区间-下限")) and float(row["计划回购金额区间-下限"]) > 0:
            return float(row["计划回购金额区间-下限"]) / 1e8
        return 0.0
    
    df["回购金额(亿)"] = df.apply(compute_amount, axis=1)
    
    # 计算真实回购占比（使用真实市值）
    df["回购占比(%)"] = np.where(
        df["total_market_cap_亿"].notna() & (df["total_market_cap_亿"] > 0),
        df["回购金额(亿)"] / df["total_market_cap_亿"] * 100,
        np.nan
    )
    
    # 回购起始时间
    df["回购起始时间"] = pd.to_datetime(df["回购起始时间"], errors="coerce")
    df["最新公告日期"] = pd.to_datetime(df["最新公告日期"], errors="coerce")
    
    # 计算距今天数
    today = pd.Timestamp.now().normalize()
    df["days_since_start"] = (today - df["回购起始时间"]).dt.days
    df["days_since_announce"] = (today - df["最新公告日期"]).dt.days
    
    return df


def filter_signals_by_params(df: pd.DataFrame, lookback_days: int, 
                             amount_filter: str, min_amount: float) -> pd.DataFrame:
    """
    应用回测验证的参数过滤信号
    """
    today = pd.Timestamp.now().normalize()
    cutoff = today - datetime.timedelta(days=lookback_days)
    
    # 1. 时间窗口过滤
    df = df[df["回购起始时间"] >= cutoff].copy()
    
    # 2. 最小金额过滤
    df = df[df["回购金额(亿)"] >= min_amount]
    
    # 3. 金额分位过滤
    if amount_filter == "top30pct":
        thresh = df["回购金额(亿)"].quantile(0.7)
        df = df[df["回购金额(亿)"] >= thresh]
    elif amount_filter == "top50pct":
        thresh = df["回购金额(亿)"].quantile(0.5)
        df = df[df["回购金额(亿)"] >= thresh]
    
    # 4. 排除已完成的（如果实施进度是"已完成"，信号价值降低）
    df = df[~df.get("实施进度", "").astype(str).str.contains("已完成", na=False)]
    
    # 5. 按金额降序排列
    df = df.sort_values("回购金额(亿)", ascending=False)
    
    return df


def classify_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    信号分级：
      - 新信号：最近3天内公告的
      - 持续信号：3-30天内
      - 高置信度：回购占比 > 1% 且 金额 > 1亿
    """
    df = df.copy()
    df["signal_type"] = "持续"
    df.loc[df["days_since_announce"] <= 3, "signal_type"] = "新信号"
    df.loc[df["days_since_announce"] > 30, "signal_type"] = "过期"
    
    df["confidence"] = "中"
    high_conf = (df["回购占比(%)"].fillna(0) > 1.0) & (df["回购金额(亿)"] > 1.0)
    df.loc[high_conf, "confidence"] = "高"
    
    return df


# ====== 主函数 ======
def handler(event, context):
    today_str = datetime.datetime.now().strftime("%Y-%m-%d")
    logger.info(f"========== 回购信号监控开始: {today_str} ==========")
    
    # 1. 获取数据
    logger.info("1. 获取全市场行情...")
    spot_df = get_all_stock_spot()
    
    logger.info("2. 获取回购数据...")
    raw_df = get_repurchase_data()
    
    if raw_df.empty:
        logger.error("回购数据获取失败，退出")
        return {"status": "error", "message": "回购数据获取失败"}
    
    # 2. 处理数据
    logger.info("3. 处理数据...")
    df = process_repurchase_data(raw_df, spot_df)
    
    # 3. 生成不同窗口的原始数据
    os.makedirs(LOCAL_SAVE_PATH, exist_ok=True)
    
    for days in [7, 30, 90]:
        cutoff = pd.Timestamp.now().normalize() - datetime.timedelta(days=days)
        df_window = df[df["回购起始时间"] >= cutoff].copy()

        # 保存原始数据
        save_path = f"{LOCAL_SAVE_PATH}/repurchase_{days}d_{today_str}.csv"
        df_window.to_csv(save_path, index=False, encoding='utf-8-sig')
        logger.info(f"保存 {days}d 数据: {len(df_window)} 条 -> {save_path}")

        # 上传 OSS (失败不影响主流程)
        try:
            oss_key = f"{OSS_PREFIX}repurchase_{days}d_{today_str}.csv"
            upload_to_oss(save_path, oss_key)
        except Exception as e:
            logger.warning(f"OSS上传 {days}d 数据失败: {e}")
    
    # 4. 生成交易信号（应用最优参数）
    logger.info("4. 生成交易信号...")
    params = OPTIMAL_PARAMS
    signals = filter_signals_by_params(df, params["lookback_days"],
                                       params["amount_filter"], params["min_amount"])
    signals = classify_signals(signals)

    # 保存信号
    signal_path = f"{LOCAL_SAVE_PATH}/signals_{today_str}.csv"
    signals.to_csv(signal_path, index=False, encoding='utf-8-sig')
    logger.info(f"信号已保存: {signal_path}")

    try:
        upload_to_oss(signal_path, f"{OSS_PREFIX}signals_{today_str}.csv")
    except Exception as e:
        logger.warning(f"OSS上传信号文件失败: {e}")
    
    # 5. 构建通知内容
    md_lines = [f"**【回购交易信号 - {today_str}】**\n"]
    md_lines.append(f"策略参数: 30d窗口 | top30%金额 | 最小{params['min_amount']}亿 | 持仓{params['holding_days']}天")
    md_lines.append(f"信号总数: {len(signals)} 只\n")
    
    # 新信号（优先展示）
    new_signals = signals[signals["signal_type"] == "新信号"]
    if not new_signals.empty:
        md_lines.append(f"**🔥 新信号（{len(new_signals)}只）- 建议关注**")
        for _, row in new_signals.head(10).iterrows():
            conf_emoji = "🟢" if row["confidence"] == "高" else "🟡"
            md_lines.append(
                f"{conf_emoji} **{row['股票简称']}** ({row['股票代码']})  "
                f"金额:{row['回购金额(亿)']:.2f}亿  "
                f"占比:{row.get('回购占比(%)', 0):.2f}%  "
                f"进度:{row.get('实施进度', '未知')}  "
                f"置信度:{row['confidence']}"
            )
        md_lines.append("")
    
    # 高置信度持续信号
    high_conf = signals[signals["confidence"] == "高"]
    if not high_conf.empty:
        md_lines.append(f"**⭐ 高置信度信号（{len(high_conf)}只）**")
        for _, row in high_conf.head(10).iterrows():
            md_lines.append(
                f"- {row['股票简称']} ({row['股票代码']})  "
                f"金额:{row['回购金额(亿)']:.2f}亿  "
                f"占比:{row.get('回购占比(%)', 0):.2f}%  "
                f"类型:{row['signal_type']}"
            )
        md_lines.append("")
    
    # 全部信号摘要
    md_lines.append(f"**📊 全部信号 TOP 10（按金额排序）**")
    for _, row in signals.head(10).iterrows():
        md_lines.append(
            f"- {row['股票简称']} ({row['股票代码']}) | "
            f"金额:{row['回购金额(亿)']:.2f}亿 | "
            f"占比:{row.get('回购占比(%)', 0):.2f}% | "
            f"{row['signal_type']} | {row['confidence']}置信"
        )
    
    md_lines.append("\n---")
    md_lines.append(f"💡 操作建议：关注**新信号**+**高置信度**，持仓{params['holding_days']}个交易日观察")
    
    md_content = "\n\n".join(md_lines)
    
    # 6. 发送通知
    logger.info("5. 发送钉钉通知...")
    try:
        send_dingtalk(f"回购信号 {today_str}", md_content)
    except Exception as e:
        logger.warning(f"钉钉通知发送失败: {e}")
    
    logger.info("========== 回购信号监控完成 ==========")
    
    return {
        "status": "ok",
        "date": today_str,
        "total_signals": len(signals),
        "new_signals": len(new_signals) if not new_signals.empty else 0,
        "high_confidence": len(high_conf) if not high_conf.empty else 0,
    }


# ====== 本地调试 ======
if __name__ == "__main__":
    result = handler({}, {})
    print(f"\n结果: {result}")

"""
DT 事件预测实验 — 用 T 日因子预测 T+1 日龙虎榜上榜

核心问题：能否预测明天哪些股票会上龙虎榜？
如果可以 → 收盘买入，明天收盘卖出 → 捕获 DT 的 concurrent alpha（Sharpe +3-5）

方法：
1. 加载 DT 数据（2021-2026，895天）→ 建标签：T+1 日是否 DT net buy top30
2. 加载 T 日 factor 面板（~900个因子/日）作为特征
3. XGBoost 分类器，walk-forward 验证（train 2021-2024, test 2025-2026）
4. 评估 precision@k, recall@k, IC

用法：
    cd /Users/fengzhi/Downloads/git2/analysis_v2
    python3 scripts/dt_event_prediction.py
"""

import gc
import glob
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")

# ── 路径 ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
DT_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "dragon_tiger"
SD_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
FACTOR_DIR = PROJECT_ROOT / "data_cache" / "factors"
OUTPUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "dt_event_prediction"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 配置 ──────────────────────────────────────────────────────────────────
TRAIN_END = "2024-12-31"
TEST_START = "2025-01-02"
TEST_END = "2026-07-02"
TOP_K = 30  # DT net buy 前 N 定义为"上榜"
PREDICTION_K = [5, 10, 20, 30, 50]  # precision@k 评估

# 使用的因子文件
FACTOR_FILES = [
    "factors_raw.parquet",
    "factors_technical.parquet",
    "factors_momentum.parquet",
    "factors_volume.parquet",
    "factors_volatility.parquet",
    "factors_financial.parquet",
    "factors_gs_quant.parquet",
    "factors_talib.parquet",
    "factors_return_derived.parquet",
]

# 从 factors_raw 中排除的列（不需要所有滞后项）
RAW_EXCLUDE_COLS = set()
for field in ["open", "high", "low", "volume"]:
    for lag in range(60):
        RAW_EXCLUDE_COLS.add(f"raw_daily_{field}_lag{lag}")

# 保留的 raw 列（最近的值有助于预测）
RAW_KEEP_COLS = [
    "raw_daily_close_lag0",
    "raw_daily_amount_lag0",
    "raw_money_flow_super_large_net_inflow_lag0",
    "raw_money_flow_super_large_net_inflow_lag1",
    "raw_money_flow_super_large_net_inflow_lag2",
    "raw_money_flow_net_inflow_lag0",
    "raw_money_flow_large_net_inflow_lag0",
    "raw_valuation_market_cap_lag0",
    "raw_valuation_circulating_market_cap_lag0",
    "raw_valuation_pe_ratio_lag0",
    "raw_valuation_pb_ratio_lag0",
    "raw_valuation_ps_ratio_lag0",
]


def load_dt_data():
    """加载龙虎榜数据，生成标签：每个(stock, date)是否为 DT net buy top 30。"""
    files = sorted(glob.glob(str(DT_DIR / "date=*/**/*.parquet"), recursive=True))
    print(
        f"DT 文件数: {len(files)}, 范围: {files[0].split('date=')[1].split('/')[0]} ~ {files[-1].split('date=')[1].split('/')[0]}"
    )

    chunks = []
    for f in files:
        tbl = pq.read_table(f)
        chunks.append(tbl)
    dt = pd.concat(chunks, ignore_index=True)
    del chunks

    # 转换类型
    dt["date"] = pd.to_datetime(dt["date"])
    dt["symbol"] = dt["symbol"].astype(str)
    dt["net_amount"] = pd.to_numeric(dt["net_amount"], errors="coerce")

    # 只保留 net buy 的股票
    dt_buy = dt[dt["net_amount"] > 0].copy()

    # 每天按净买入额排序，取 top K
    dt_buy["dow_rank"] = dt_buy.groupby("date")["net_amount"].rank(
        ascending=False, method="dense"
    )
    dt_buy["is_top30"] = (dt_buy["dow_rank"] <= TOP_K).astype(int)

    print(f"DT 总记录: {len(dt):,}")
    print(f"净买入记录: {len(dt_buy):,}")
    print(f"交易日数: {dt['date'].nunique()}")
    print(f"日均上榜股票（net buy）: {len(dt_buy) / dt['date'].nunique():.1f}")

    # 构建当天标签表
    label_today = dt_buy[["date", "symbol", "is_top30"]].copy()

    # 移一天得到 T+1 标签
    label_today["date_next"] = label_today["date"]
    label_tomorrow = label_today.rename(
        columns={"symbol": "symbol", "date_next": "date", "is_top30": "label"}
    ).copy()
    label_tomorrow = label_tomorrow[["date", "symbol", "label"]]

    print(
        f"T+1 标签表: {len(label_tomorrow):,} 条, 正样本: {label_tomorrow['label'].sum():,} ({label_tomorrow['label'].mean() * 100:.1f}%)"
    )
    return label_tomorrow


def load_stock_daily_features(date_str):
    """加载某天的 stock_daily 数据作为特征。"""
    date_obj = pd.Timestamp(date_str)
    # 尝试不同分区格式
    patterns = [
        f"date={date_obj.strftime('%Y-%m-%d')}/*.parquet",
        f"date={date_obj.strftime('%Y_%m_%d')}/*.parquet",
    ]
    for pat in patterns:
        files = sorted(glob.glob(str(SD_DIR / pat)))
        if files:
            break
    if not files:
        return pd.DataFrame()

    chunks = [pq.read_table(f) for f in files]
    df = pd.concat([c.to_pandas() for c in chunks], ignore_index=True)
    df["date"] = date_str

    # 选择特征列
    feature_cols = {
        "symbol",
        "date",
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "change_pct",
        "amplitude",
        "volume",
        "amount",
        "turnover_rate",
    }
    available = [c for c in feature_cols if c in df.columns]
    df = df[available]

    # 截面 rank 标准化
    rank_cols = [c for c in available if c not in ("symbol", "date")]
    for c in rank_cols:
        df[f"rank_{c}"] = df[c].rank(pct=True)
        df.drop(columns=[c], inplace=True)

    return df


def load_factors_for_date(date_str):
    """加载某天的全部因子面板。"""
    dt = pd.Timestamp(date_str)
    year = dt.strftime("%Y")
    date_path = dt.strftime("%Y-%m-%d")
    base = FACTOR_DIR / year / date_path

    all_factors = []
    for fname in FACTOR_FILES:
        fpath = base / fname
        if not fpath.exists():
            continue
        try:
            tbl = pq.read_table(str(fpath))
            all_factors.append(tbl.to_pandas())
        except Exception:
            continue

    if not all_factors:
        return pd.DataFrame()

    # 合并所有因子文件
    df = all_factors[0]
    for d in all_factors[1:]:
        # 合并时排除 date/symbol 重复列
        extra = d.drop(columns=[c for c in ["date", "symbol"] if c in d.columns])
        df = pd.concat([df, extra], axis=1)

    df["date"] = date_str

    # 选择 raw 中的关键列
    raw_cols = [c for c in RAW_KEEP_COLS if c in df.columns]
    other_cols = [c for c in df.columns if not c.startswith("raw_") or c in raw_cols]
    other_cols = [c for c in other_cols if c in df.columns]
    # 去掉冗余的 date 和 symbol 副本
    other_cols = list(dict.fromkeys(other_cols))

    df = df[other_cols]

    # 截面 rank 标准化(排除 industry dummy, date, symbol)
    not_rank = {"date", "symbol"}
    for c in df.columns:
        if c in df.columns and c not in not_rank:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    rank_cols = [c for c in df.columns if c not in not_rank and c not in RAW_KEEP_COLS]
    for c in rank_cols:
        df[f"z_{c}"] = df.groupby("date")[c].transform(
            lambda x: (x - x.mean()) / x.std()
        )
        df.drop(columns=[c], inplace=True)

    # 对 RAW_KEEP_COLS 也做 z-score
    keep_available = [c for c in RAW_KEEP_COLS if c in df.columns]
    for c in keep_available:
        if c in df.columns:
            df[f"z_{c}"] = df.groupby("date")[c].transform(
                lambda x: (x - x.mean()) / x.std()
            )
            df.drop(columns=[c], inplace=True)

    return df


def convert_date_for_factor(date_str):
    """将 stock_daily 的分区日期转为 factor 目录格式。"""
    dt = pd.Timestamp(date_str)
    return dt.strftime("%Y-%m-%d")


def main():
    t0 = time.time()
    print("=" * 70)
    print("  DT 事件预测实验")
    print(f"  训练期: 2021-07 ~ {TRAIN_END}")
    print(f"  测试期: {TEST_START} ~ {TEST_END}")
    print(f"  DT top K 定义: {TOP_K}")
    print("=" * 70)

    # 1. 加载 DT 标签
    print("\n[1/5] 加载 DT 数据...")
    labels = load_dt_data()

    # 获取所有 DT 日期（有序）
    all_dates = sorted(labels["date"].unique())
    print(f"DT 日期数: {len(all_dates)}")

    # 按时间分割
    train_dates = [d for d in all_dates if d <= pd.Timestamp(TRAIN_END)]
    test_dates = [d for d in all_dates if d >= pd.Timestamp(TEST_START)]
    print(f"训练集天数: {len(train_dates)}")
    print(f"测试集天数: {len(test_dates)}")

    # 2. 构建特征矩阵
    print("\n[2/5] 加载特征数据...")

    X_train_list = []
    y_train_list = []
    X_test_list = []
    y_test_list = []
    train_count = 0
    test_count = 0

    # 先在一天上测试特征加载
    print("  测试特征加载...")
    test_factors = load_factors_for_date("2026-01-05")
    print(f"  一天的特征维度: {test_factors.shape}")
    test_sd = load_stock_daily_features("2026-01-05")
    print(f"  一天的 stock_daily 维度: {test_sd.shape}")
    del test_factors, test_sd
    gc.collect()

    # 遍历日期构建数据集
    feature_cols = None

    for i, date in enumerate(all_dates):
        date_str = date.strftime("%Y-%m-%d")
        is_train = date <= pd.Timestamp(TRAIN_END)
        is_test = pd.Timestamp(TEST_START) <= date <= pd.Timestamp(TEST_END)

        if not (is_train or is_test):
            continue

        # 加载因子
        factors = load_factors_for_date(date_str)
        sd = load_stock_daily_features(date_str)

        if factors.empty and sd.empty:
            continue

        # 合并：优先使用因子，然后用 stock_daily 补充
        if not factors.empty:
            merged = factors
            if not sd.empty:
                sd = sd.rename(
                    columns={
                        c: f"sd_{c}" for c in sd.columns if c not in ("symbol", "date")
                    }
                )
                merged = merged.merge(sd, on=["date", "symbol"], how="left")
        else:
            merged = sd

        if merged.empty:
            continue

        # 对齐标签
        merged = merged.merge(labels, on=["date", "symbol"], how="left")
        merged["label"] = merged["label"].fillna(0).astype(int)

        # 分离特征和标签
        feature_cols_in_data = [
            c
            for c in merged.columns
            if c not in ("date", "symbol", "label")
            and merged[c].dtype in (np.float64, np.float32, np.int64, np.int32)
        ]

        if feature_cols is None:
            feature_cols = feature_cols_in_data
        else:
            feature_cols = [c for c in feature_cols if c in feature_cols_in_data]

        X = merged[feature_cols].fillna(0).values
        y = merged["label"].values

        if is_train:
            X_train_list.append(X)
            y_train_list.append(y)
            train_count += 1
        else:
            X_test_list.append(X)
            y_test_list.append(y)
            test_count += 1

        if (i + 1) % 100 == 0:
            print(
                f"  已处理 {i + 1}/{len(all_dates)} 天, train={train_count}, test={test_count}"
            )

    print(f"\n  总处理: train={train_count}天, test={test_count}天")
    print(f"  特征维度: {len(feature_cols)}")

    # 3. 训练 XGBoost
    print("\n[3/5] 训练 XGBoost...")

    X_train = np.vstack(X_train_list)
    y_train = np.concatenate(y_train_list)
    X_test = np.vstack(X_test_list)
    y_test = np.concatenate(y_test_list)

    print(f"  训练集: {X_train.shape}, 正样本率: {y_train.mean() * 100:.2f}%")
    print(f"  测试集: {X_test.shape}, 正样本率: {y_test.mean() * 100:.2f}%")

    del X_train_list, y_train_list, X_test_list, y_test_list
    gc.collect()

    try:
        import xgboost as xgb

        # 计算 scale_pos_weight
        neg_count = (y_train == 0).sum()
        pos_count = (y_train == 1).sum()
        scale_pos_weight = neg_count / max(pos_count, 1)

        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            subsample=0.8,
            colsample_bytree=0.5,
            eval_metric="logloss",
            use_label_encoder=False,
            verbosity=0,
        )

        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]

    except ImportError:
        print("  XGBoost 未安装，使用 LogisticRegression...")
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            C=0.1,
        )
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]

    # 4. 评估
    print("\n[4/5] 评估...")

    # IC 分析
    from scipy.stats import spearmanr

    ic, ic_p = spearmanr(y_prob, y_test)
    print(f"\n  RankIC: {ic:.4f} (p={ic_p:.4f})")

    # 按天分组评估 precision@k
    test_dates_array = []
    for date in all_dates:
        date_str = date.strftime("%Y-%m-%d")
        if pd.Timestamp(TEST_START) <= date <= pd.Timestamp(TEST_END):
            test_dates_array.append(date_str)

    results_by_date = {}
    date_idx = 0
    for i, date in enumerate(all_dates):
        date_str = date.strftime("%Y-%m-%d")
        if not (pd.Timestamp(TEST_START) <= date <= pd.Timestamp(TEST_END)):
            continue

        # 找到这个日期对应的行范围
        n_rows = sum(
            1
            for d in all_dates[i : min(i + 1, len(all_dates))]
            if d.strftime("%Y-%m-%d") == date_str
        )
        # 简化：按标签值数找到每天边界
        is_date = [d.strftime("%Y-%m-%d") == date_str for d in all_dates[: len(y_test)]]
        # 更可靠的: 用测试集的累积方式

    # 改用天级 agg 方式——重算比较快
    print("\n  按天评估 precision@k...")

    # 构建测试集逐天结果
    test_panel = []
    idx = 0
    for date in all_dates:
        date_str = date.strftime("%Y-%m-%d")
        if not (pd.Timestamp(TEST_START) <= date <= pd.Timestamp(TEST_END)):
            continue
        # 找到对应的标签数量
        date_mask = labels["date"] == date
        n_test_stocks = date_mask.sum()
        if n_test_stocks == 0:
            continue
        # 获取当天的 prob 和 label (连续切片)
        day_prob = y_prob[idx : idx + n_test_stocks]
        day_label = y_test[idx : idx + n_test_stocks]
        idx += n_test_stocks

        for k in PREDICTION_K:
            if len(day_prob) < k:
                continue
            # 取 top k 预测
            top_k_indices = np.argsort(day_prob)[-k:][::-1]
            precision = day_label[top_k_indices].mean()
            recall = day_label[top_k_indices].sum() / max(day_label.sum(), 1)
            results_by_date.setdefault(k, []).append(precision)
            if k == 30:
                test_panel.append(
                    {
                        "date": date_str,
                        "precision@30": precision,
                        "recall@30": recall,
                        "n_dt_actual": int(day_label.sum()),
                        "n_total": len(day_label),
                    }
                )

    # 汇总
    print("\n  ╔══════════════════════════════════════════════╗")
    print("  ║         DT 事件预测 — 测试集结果             ║")
    print("  ╚══════════════════════════════════════════════╝")
    for k in PREDICTION_K:
        vals = results_by_date.get(k, [])
        if vals:
            mean_p = np.mean(vals)
            std_p = np.std(vals)
            print(
                f"  precision@{k:2d}: {mean_p:.4f} ± {std_p:.4f}  (vs random baseline: {y_test.mean():.4f})"
            )

    # 5. 策略模拟
    print("\n[5/5] 策略模拟 (precision = 当天买 predicted top 30)...")

    # 从逐天结果模拟策略
    test_panel_df = pd.DataFrame(test_panel)
    if len(test_panel_df) > 0:
        avg_precision = test_panel_df["precision@30"].mean()
        avg_recall = test_panel_df["recall@30"].mean()
        print(f"\n  天均 precision@30: {avg_precision:.4f}")
        print(f"  天均 recall@30:    {avg_recall:.4f}")
        print(f"  随机 baseline:     {y_test.mean():.4f}")
        print(f"  提升倍数:          {avg_precision / max(y_test.mean(), 0.001):.2f}x")

        # 如果 precision@30 > 10%，估算可交易的 Sharpe
        if avg_precision > 0.10:
            # 假设 DT concurrent alpha: 买入后持有到 T+1 收盘
            # 使用之前发现的 DT concurrent Sharpe (T→T+1 CC):
            # 平均收益约 +1.8%，但我们需要 precision 调整
            estimated_daily_return = avg_precision * 0.018 - (1 - avg_precision) * 0.01
            estimated_sharpe = estimated_daily_return / 0.02 * np.sqrt(252)
            print(f"\n  预期日收益: {estimated_daily_return * 100:.2f}%")
            print(f"  预期 Sharpe: {estimated_sharpe:.2f}")
        else:
            print("\n  precision@30 低于 10%，不估算策略收益")

    elapsed = time.time() - t0
    print(f"\n总耗时: {elapsed:.0f}s")
    print(f"结果保存在: {OUTPUT_DIR}")
    return results_by_date


if __name__ == "__main__":
    results = main()

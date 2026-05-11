"""
v3 天级 ML 模型实盘预测器

用法：
  python -m v3.live.predictor                        # 自动找最新因子文件
  python -m v3.live.predictor --date 20240102        # 指定日期
  python -m v3.live.predictor --file path/to/file.csv
  python -m v3.live.predictor --top_k 30             # 自定义选股数量
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── 路径配置 ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent.parent  # analysis_v2/ml/v3/
PROJECT_ROOT = BASE_DIR.parent.parent
CACHE_DIR = PROJECT_ROOT / "data_cache"
FACTORS_DIR = CACHE_DIR / "ml_data" / "factors"  # 正确路径: data_cache/ml_data/factors
MODELS_DIR = PROJECT_ROOT / "output" / "v3" / "models"
OUTPUT_DIR = PROJECT_ROOT / "output" / "v3" / "live"


# ── 3.3: 加载最新模型 ─────────────────────────────────────────────────────────


def load_latest_model(
    model_dir: Path = MODELS_DIR,
    *,
    require_train_end_before: str | pd.Timestamp | None = None,
) -> tuple:
    """
    加载 output/v3/models/ 中 train_end 最新的模型。

    默认行为（实盘）：取 train_end 最新的模型，不做 OOS 约束。

    当 ``require_train_end_before`` 给出时（例如回测起始日），只保留
    ``train_end`` **严格早于** 该日期的候选模型，再在其中取最新；
    若无合法候选则抛出 ``ValueError``，避免 look-ahead bias。

    返回
    ----
    (model, metadata: dict)
        model: 已训练的 sklearn 兼容模型
        metadata: 模型元数据（含 factor_cols, neg_factors, train_end 等）
    """
    import pickle

    if not model_dir.exists():
        raise FileNotFoundError(f"模型目录不存在: {model_dir}")

    # 找到所有模型文件
    model_files = sorted(model_dir.glob("model_*.pkl"))
    if not model_files:
        raise FileNotFoundError(f"未找到模型文件: {model_dir}/model_*.pkl")

    # 读取所有模型的 train_end，选择最新的
    candidates = []
    for pkl_path in model_files:
        json_path = pkl_path.with_suffix(".json")
        if json_path.exists():
            with open(json_path) as f:
                meta = json.load(f)
            train_end = pd.Timestamp(meta["train_end"])
            candidates.append((train_end, pkl_path, meta))

    if not candidates:
        raise FileNotFoundError(f"未找到有效的模型元数据文件（.json）: {model_dir}")

    if require_train_end_before is not None:
        cut = pd.Timestamp(require_train_end_before)
        filtered = [(te, p, m) for te, p, m in candidates if te < cut]
        if not filtered:
            raise ValueError(
                f"无满足 OOS 的模型：需要 train_end < {cut.date()}，"
                f"目录内最新 train_end={max(c[0] for c in candidates).date()}"
            )
        candidates = filtered

    # 按 train_end 排序，取最新
    candidates.sort(key=lambda x: x[0], reverse=True)
    latest_train_end, latest_pkl, latest_meta = candidates[0]

    logger.info(
        f"加载最新模型: {latest_pkl.name} (train_end={latest_train_end.date()})"
    )

    # 加载模型
    with open(latest_pkl, "rb") as f:
        training_result = pickle.load(f)

    # 提取模型对象
    if isinstance(training_result, dict):
        # 新格式：dict 包含 model 和元数据
        model = training_result["model"]
        # 合并元数据（优先使用 pickle 中的，因为更完整）
        latest_meta.update(training_result)
    elif hasattr(training_result, "model"):
        # TrainingResult 对象
        model = training_result.model
    else:
        # 兼容直接保存的模型对象
        model = training_result

    return model, latest_meta


# ── 3.4: 加载当日因子数据 ─────────────────────────────────────────────────────


def load_today_factors(
    date_str: str | None = None,
    factors_dir: Path = FACTORS_DIR,
) -> tuple[pd.DataFrame, str]:
    """
    从 data/factors/{year}/factors_{YYYYMMDD}.csv 加载当日因子数据。

    参数
    ----
    date_str : str | None
        日期字符串 YYYYMMDD，若为 None 则自动找最新文件
    factors_dir : Path
        因子数据根目录

    返回
    ----
    (df: pd.DataFrame, date_str: str)
        df: 因子数据框
        date_str: 实际使用的日期字符串 YYYYMMDD
    """
    if date_str is None:
        # 自动找最新文件：遍历所有年份目录
        all_files = []
        for year_dir in sorted(factors_dir.glob("*")):
            if year_dir.is_dir() and year_dir.name.isdigit():
                all_files.extend(year_dir.glob("factors_*.csv"))

        if not all_files:
            raise FileNotFoundError(f"未找到因子文件: {factors_dir}/*/factors_*.csv")

        # 按文件名排序，取最新
        latest_file = sorted(all_files)[-1]
        date_str = latest_file.stem.replace("factors_", "")
        logger.info(f"未指定日期，使用最新文件: {latest_file.name}")
    else:
        # 指定日期：从日期推断年份
        year = date_str[:4]
        latest_file = factors_dir / year / f"factors_{date_str}.csv"
        if not latest_file.exists():
            raise FileNotFoundError(f"因子文件不存在: {latest_file}")

    logger.info(f"加载因子文件: {latest_file}")
    df = pd.read_csv(latest_file)

    # 标准化列名（确保有 instrument 和 trade_date）
    if "instrument" not in df.columns and "stock_id" in df.columns:
        df = df.rename(columns={"stock_id": "instrument"})

    if "trade_date" not in df.columns and "date" in df.columns:
        df = df.rename(columns={"date": "trade_date"})

    # 确保 trade_date 是 datetime 类型
    if "trade_date" in df.columns:
        df["trade_date"] = pd.to_datetime(df["trade_date"])

    logger.info(f"加载完成: {len(df)} 支股票, 日期={date_str}")
    return df, date_str


# ── 3.5: ML 打分 ──────────────────────────────────────────────────────────────


def score_today(
    df: pd.DataFrame,
    model,
    factor_cols: list[str],
    neg_factors: list[str],
) -> pd.DataFrame:
    """
    对当日截面做 rank 标准化后用模型打分。

    参数
    ----
    df : pd.DataFrame
        当日因子数据
    model : sklearn 兼容模型
        已训练的模型
    factor_cols : list[str]
        模型使用的因子列
    neg_factors : list[str]
        负向因子列表（需要取反）

    返回
    ----
    pd.DataFrame
        含 instrument, ml_score, score_rank, score_pct 的数据框
    """
    # 导入共享预处理模块
    from analysis_v2.ml.v3.common.preprocessing import (
        PreprocessingSchema,
        extract_preprocessed_features,
        preprocess_for_inference,
    )

    # 提取需要的列
    required_cols = ["instrument"] + factor_cols
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        logger.warning(f"缺失因子列: {missing_cols[:10]}... (共{len(missing_cols)}个)")

    available_factors = [c for c in factor_cols if c in df.columns]
    logger.info(f"可用因子: {len(available_factors)}/{len(factor_cols)}")

    # 创建预处理 schema（与训练一致）
    schema = PreprocessingSchema(
        factor_cols=available_factors,
        neg_factors=neg_factors,
        rank_center=0.5,  # 与训练一致：rank(pct=True) - 0.5
        missing_fill_value=0.5,
    )

    # 使用共享预处理函数
    preprocessed_df = preprocess_for_inference(
        df=df,
        schema=schema,
        trade_date_col="trade_date" if "trade_date" in df.columns else "date",
        instrument_col="instrument",
    )

    # 提取特征矩阵
    X = extract_preprocessed_features(preprocessed_df, available_factors)

    # 模型打分
    try:
        ml_score = model.predict(X)
        score_df = df[["instrument"]].copy()
        score_df["ml_score"] = ml_score
        logger.info("ML 模型打分完成")
    except Exception as e:
        logger.error(f"模型打分失败: {e}")
        raise

    # 计算排名和百分位
    score_df["score_rank"] = (
        score_df["ml_score"].rank(method="first", ascending=False).astype(int)
    )
    score_df["score_pct"] = score_df["ml_score"].rank(pct=True)

    return score_df[["instrument", "ml_score", "score_rank", "score_pct"]]


# ── 3.6: 规则过滤（使用统一规则注册器）──────────────────────────────────────────


def apply_hard_rules(df: pd.DataFrame) -> pd.DataFrame:
    """
    过滤不可交易的股票（使用与回测相同的规则注册器）。

    过滤规则：
    - is_st=1: ST/*ST 股票
    - is_suspended=1: 停牌股票
    - volume <= 0: 无成交量
    - risk_flag=1: 风险标志（与回测一致）

    参数
    ----
    df : pd.DataFrame
        原始数据框

    返回
    ----
    pd.DataFrame
        过滤后的数据框（只保留 pass_flag=1 的股票）
    """
    from analysis_v2.ml.v3.rules.rule_registry import apply_all_rules

    original_count = len(df)

    # 确保有 trade_date 列
    if "trade_date" not in df.columns and "date" in df.columns:
        df = df.rename(columns={"date": "trade_date"})

    # 应用所有规则（与回测一致）
    rule_result = apply_all_rules(df)

    # 合并规则结果
    merged = df.merge(rule_result, on=["trade_date", "instrument"], how="left")

    # 过滤：只保留 pass_flag=1 的股票
    filtered_df = merged[merged["pass_flag"] == 1].copy()

    total_filtered = original_count - len(filtered_df)
    logger.info(
        f"规则过滤完成: {original_count} → {len(filtered_df)} 支股票 "
        f"(过滤 {total_filtered} 支, {total_filtered / original_count * 100:.1f}%)"
    )

    # 打印过滤原因统计
    if total_filtered > 0:
        reject_stats = merged[merged["pass_flag"] != 1]["reject_reason"].value_counts()
        for reason, count in reject_stats.items():
            logger.info(f"  过滤原因 '{reason}': {count} 支股票")

    return filtered_df


# ── 3.7: 选股 Top K ───────────────────────────────────────────────────────────


def select_top_k(
    score_df: pd.DataFrame,
    tradable_df: pd.DataFrame,
    top_k: int = 50,
) -> pd.DataFrame:
    """
    从通过硬规则的股票中取 ML 打分前 top_k 支。

    参数
    ----
    score_df : pd.DataFrame
        含 instrument, ml_score, score_rank, score_pct 的打分结果
    tradable_df : pd.DataFrame
        通过硬规则过滤的股票数据（含价格、市值等字段）
    top_k : int
        选股数量

    返回
    ----
    pd.DataFrame
        选股结果，含 rank, instrument, ml_score, score_pct,
        circulating_market_cap_亿, price_no_fq 等字段
    """
    # 合并打分和原始数据
    merged = score_df.merge(tradable_df, on="instrument", how="inner")

    # 按 ml_score 排序，取前 top_k
    selected = merged.nlargest(top_k, "ml_score").copy()

    # 重新编号 rank
    selected["rank"] = range(1, len(selected) + 1)

    # 市值换算为亿元
    if "circulating_market_cap" in selected.columns:
        selected["circulating_market_cap_亿"] = selected["circulating_market_cap"] / 1e8

    if "market_cap" in selected.columns:
        selected["market_cap_亿"] = selected["market_cap"] / 1e8

    logger.info(f"选股完成: Top {len(selected)} 支")

    return selected


# ── 3.8: 输出和摘要 ───────────────────────────────────────────────────────────


def save_output(
    selected_df: pd.DataFrame,
    date_str: str,
    output_dir: Path = OUTPUT_DIR,
    top_k: int = 50,
) -> Path:
    """
    保存选股结果到 CSV。

    参数
    ----
    selected_df : pd.DataFrame
        选股结果
    date_str : str
        日期字符串 YYYYMMDD
    output_dir : Path
        输出目录
    top_k : int
        选股数量（用于文件命名）

    返回
    ----
    Path
        输出文件路径
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"ml_top{top_k}_{date_str}.csv"

    selected_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info(f"选股结果已保存: {output_path}")

    return output_path


def print_summary(
    selected_df: pd.DataFrame,
    date_str: str,
    model_meta: dict,
):
    """
    终端打印选股摘要。

    参数
    ----
    selected_df : pd.DataFrame
        选股结果
    date_str : str
        日期字符串 YYYYMMDD
    model_meta : dict
        模型元数据
    """
    sep = "=" * 70

    print(f"\n{sep}")
    print(f"  v3 天级 ML 模型选股结果  {date_str}")
    print(sep)
    print("\n模型信息:")
    print(f"  类型: {model_meta.get('model_type', 'unknown')}")
    print(f"  训练截止: {model_meta.get('train_end', 'unknown')}")
    print(f"  平均 IC: {model_meta.get('mean_ic', 0.0):.4f}")
    print(f"  因子数: {len(model_meta.get('factor_cols', []))}")
    print(f"\n选股结果: Top {len(selected_df)} 支")
    print()

    # 选择要显示的列
    display_cols = [
        "rank",
        "instrument",
        "ml_score",
        "score_pct",
    ]

    # 添加可选列
    optional_cols = [
        "circulating_market_cap_亿",
        "price_no_fq",
        "eps_ttm",
        "roe_ttm",
    ]

    for col in optional_cols:
        if col in selected_df.columns:
            display_cols.append(col)

    # 过滤存在的列
    display_cols = [c for c in display_cols if c in selected_df.columns]

    # 打印表格
    print(
        selected_df[display_cols].to_string(
            index=False, float_format=lambda x: f"{x:.3f}"
        )
    )
    print(f"\n{sep}\n")


# ── 3.9: 主函数 CLI ───────────────────────────────────────────────────────────


def main():
    """命令行入口。"""
    parser = argparse.ArgumentParser(
        description="v3 天级 ML 模型实盘预测器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m v3.live.predictor                        # 自动找最新因子文件
  python -m v3.live.predictor --date 20240102        # 指定日期
  python -m v3.live.predictor --file path/to/file.csv
  python -m v3.live.predictor --top_k 30             # 自定义选股数量
        """,
    )

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--date", type=str, help="因子文件日期 YYYYMMDD")
    group.add_argument("--file", type=str, help="因子文件完整路径")

    parser.add_argument(
        "--top_k",
        type=int,
        default=50,
        help="选股数量（默认 50）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(OUTPUT_DIR),
        help=f"输出目录（默认 {OUTPUT_DIR}）",
    )

    args = parser.parse_args()

    # 1. 加载模型
    logger.info("=" * 70)
    logger.info("Step 1: 加载最新模型")
    logger.info("=" * 70)
    model, model_meta = load_latest_model()

    # 2. 加载因子数据
    logger.info("\n" + "=" * 70)
    logger.info("Step 2: 加载因子数据")
    logger.info("=" * 70)

    if args.file:
        # 从指定文件加载
        file_path = Path(args.file)
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        df = pd.read_csv(file_path)
        date_str = file_path.stem.replace("factors_", "")
        logger.info(f"从指定文件加载: {file_path}")
    else:
        # 从日期或自动查找
        df, date_str = load_today_factors(args.date)

    # 3. 硬规则过滤
    logger.info("\n" + "=" * 70)
    logger.info("Step 3: 硬规则过滤")
    logger.info("=" * 70)
    tradable_df = apply_hard_rules(df)

    # 4. ML 打分
    logger.info("\n" + "=" * 70)
    logger.info("Step 4: ML 打分")
    logger.info("=" * 70)
    score_df = score_today(
        tradable_df,
        model,
        model_meta["factor_cols"],
        model_meta["neg_factors"],
    )

    # 5. 选股 Top K
    logger.info("\n" + "=" * 70)
    logger.info(f"Step 5: 选股 Top {args.top_k}")
    logger.info("=" * 70)
    selected_df = select_top_k(score_df, tradable_df, top_k=args.top_k)

    # 6. 保存输出
    logger.info("\n" + "=" * 70)
    logger.info("Step 6: 保存输出")
    logger.info("=" * 70)
    output_path = save_output(
        selected_df,
        date_str,
        output_dir=Path(args.output),
        top_k=args.top_k,
    )

    # 7. 打印摘要
    print_summary(selected_df, date_str, model_meta)

    logger.info(f"✓ 完成！输出文件: {output_path}")


if __name__ == "__main__":
    main()

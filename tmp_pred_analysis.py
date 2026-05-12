"""
预测结果分析：回测验证 + 最新预测详情 + 新旧模型对比

用法：
    python3 tmp_pred_analysis.py                         # 默认用旧模型 (20260331)
    python3 tmp_pred_analysis.py --new-only              # 只用新模型
    python3 tmp_pred_analysis.py --old model_ridge_h1_20260331.pkl --new model_ridge_h1_20260507.pkl  # 指定模型
"""
import argparse
import pickle
import pandas as pd
import numpy as np
from pathlib import Path

MODEL_DIR = "data_cache/ml_models/v3"
FACTORS_DIR = "data_cache/ml_data/factors/2026"
DAILY_BASIC_DIR = "data_cache/market_data/daily/daily_basic"


def load_model(model_name: str) -> dict:
    path = Path(MODEL_DIR) / model_name
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data


def load_factors(date_str: str) -> pd.DataFrame:
    """加载某日的因子CSV。"""
    path = Path(FACTORS_DIR) / f"factors_{date_str}.csv"
    return pd.read_csv(path, low_memory=False)


def oss_to_sz(code: str) -> str:
    """聚宽代码格式转市场格式：002004.XSHE → 002004.SZ"""
    parts = code.split(".")
    ex_map = {"XSHG": ".SH", "XSHE": ".SZ", "XBSE": ".BJ"}
    if len(parts) == 2:
        return f"{parts[0]}{ex_map.get(parts[1], '.'+parts[1])}"
    return code


def load_fundamentals(date_str: str, instruments: pd.Series) -> pd.DataFrame:
    """加载PE/PB/流通市值。"""
    path = Path(DAILY_BASIC_DIR) / f"date={date_str}/data.parquet"
    try:
        basic = pd.read_parquet(path)
    except (FileNotFoundError, Exception):
        # fallback to latest available
        import glob
        files = sorted(Path(DAILY_BASIC_DIR).glob("date=*/data.parquet"))
        if not files:
            return pd.DataFrame()
        basic = pd.read_parquet(files[-1])
        print(f"  [提示] daily_basic {date_str} 不存在，改用 {files[-1].parent.name}")

    bm = {r["symbol"]: r for _, r in basic.iterrows()}
    db = instruments.apply(oss_to_sz)

    result = pd.DataFrame(index=instruments.index)
    result["pe"] = db.apply(lambda x: bm[x]["pe_ttm"] if x in bm else None)
    result["pb"] = db.apply(lambda x: bm[x]["pb"] if x in bm else None)
    # total_mv is in 万元, convert to 亿元 (÷10000)
    result["mcap"] = db.apply(lambda x: bm[x]["total_mv"] / 10000 if x in bm else None)
    return result


def preprocess_factor_day(df: pd.DataFrame, factor_cols: list[str]) -> pd.DataFrame:
    """单日截面处理：过滤不可交易 + rank标准化。"""
    mask = (
        (df["is_suspended"].fillna(0) == 0)
        & (df["is_st"].fillna(0) == 0)
        & (df["is_limit"].fillna(0) == 0)
    )
    filt = df[mask].copy()
    for col in factor_cols:
        if col in filt.columns:
            s = filt[col].fillna(filt[col].median())
            filt[col] = s.rank(pct=True) - 0.5
    return filt


def predict_day(
    date_str: str, factor_cols: list[str], model
) -> pd.DataFrame:
    """对某日数据做预测，返回带score的DataFrame。"""
    df = load_factors(date_str)
    filt = preprocess_factor_day(df, factor_cols)
    X = filt[factor_cols].fillna(0).values
    filt["score"] = model.predict(X)
    return filt


def compute_ic(valid: pd.DataFrame) -> dict:
    """计算截面IC、十分位收益差。"""
    from scipy.stats import spearmanr

    r, p = spearmanr(valid["score"], valid["future_return_1d"])
    result = {"ic": r, "p": p}

    if len(valid) >= 20:
        valid["decile"] = pd.qcut(valid["score"], 10, labels=False, duplicates="drop")
        decile_ret = valid.groupby("decile")["future_return_1d"].mean()
        if len(decile_ret) >= 2:
            result["spread"] = decile_ret.iloc[-1] - decile_ret.iloc[0]
        result["decile_ret"] = decile_ret
    return result


def print_validation(model_info: str, valid: pd.DataFrame, ic_info: dict):
    """打印回测验证结果。"""
    print(f"  模型：{model_info}")
    print(f"  可验证样本：{len(valid)} 只")

    if "ic" in ic_info:
        print(f"  截面 Spearman IC：{ic_info['ic']:.4f} (p={ic_info['p']:.4f})")
    if "spread" in ic_info:
        print(f"  Top组 vs Bottom组 收益差：{ic_info['spread']*100:.2f}%")

    print()
    print("  Top 10 预测 → 实际收益：")
    top10 = valid.nlargest(10, "score")
    for i, (_, row) in enumerate(top10.iterrows()):
        print(
            f"    {i+1:>2}. {row['instrument']:14s}  "
            f"预测排名#{i+1}  实际次日收益={row['future_return_1d']*100:+.2f}%"
        )

    print()
    print("  Bottom 10 预测 → 实际收益：")
    btm10 = valid.nsmallest(10, "score")
    for i, (_, row) in enumerate(btm10.iterrows()):
        print(
            f"    {i+1:>2}. {row['instrument']:14s}  "
            f"预测排名#{(len(valid)-i)}  "
            f"实际次日收益={row['future_return_1d']*100:+.2f}%"
        )


def print_prediction_table(filt: pd.DataFrame, top_n: int = 20, title: str = "最新预测"):
    """打印预测详情表格。"""
    top = filt.nlargest(top_n, "score")

    print(f"\n{title} Top {top_n}：")
    print(
        f'{"排名":>4} {"代码":<14} {"预测分":>8} {"收盘价":>8} '
        f'{"PE":>8} {"PB":>8} {"流通市值(亿)":>12}'
    )
    print("-" * 70)

    for i, (_, r) in enumerate(top.iterrows()):
        pe = f'{r["pe"]:.1f}' if pd.notna(r.get("pe")) and r["pe"] else "N/A"
        pb = f'{r["pb"]:.2f}' if pd.notna(r.get("pb")) and r["pb"] else "N/A"
        mc = (
            f'{r["mcap"]:.1f}'
            if pd.notna(r.get("mcap")) and r["mcap"]
            else "N/A"
        )
        print(
            f'{i+1:>4} {r["instrument"]:<14} {r["score"]:>+8.4f} '
            f'{r["close"]:>8.2f} {pe:>8} {pb:>8} {mc:>12}'
        )

    return top


def print_return_mapping(
    model_name: str,
    valid: pd.DataFrame,
    top: pd.DataFrame,
    full_df: pd.DataFrame,
    btm_n: int = 5,
):
    """用验证集的实际收益做映射，估算涨跌幅。"""
    if len(valid) < 20:
        print(f"\n  验证集样本太少（{len(valid)}），无法映射")
        return

    from sklearn.linear_model import LinearRegression

    lr = LinearRegression()
    X_score = valid["score"].values.reshape(-1, 1)
    y_ret = valid["future_return_1d"].values
    lr.fit(X_score, y_ret)

    print(f"\n  [{model_name}] 映射关系（基于验证集 {len(valid)} 只样本）：")
    print(
        f"    预测分每变化 0.01，预期收益变化 {lr.coef_[0]*100*0.01:+.4f}%"
    )
    print(f"    截距（市场平均收益）：{lr.intercept_*100:+.2f}%")

    top_scores = top["score"].values.reshape(-1, 1)
    pred_returns = lr.predict(top_scores)

    print(f"\n  [{model_name}] 预估涨幅 Top 10：")
    for i in range(min(10, len(top))):
        score = top.iloc[i]["score"]
        ret = pred_returns[i]
        code = top.iloc[i]["instrument"]
        close = top.iloc[i]["close"]
        print(
            f"    {i+1:>2}. {code:14s} 收盘={close:<8.2f}  "
            f"预测分={score:+.4f} → 预估涨幅={ret*100:+.2f}%"
        )

    btm = full_df.nsmallest(btm_n, "score")
    btm_scores = btm["score"].values.reshape(-1, 1)
    btm_returns = lr.predict(btm_scores)
    print(f"\n  [{model_name}] 预估跌幅 Bottom {btm_n}：")
    for i in range(min(btm_n, len(btm))):
        ret = btm_returns[i]
        print(
            f"    {i+1:>2}. {btm.iloc[i]['instrument']:14s}  "
            f"预测分={btm.iloc[i]['score']:+.4f} → 预估涨跌={ret*100:+.2f}%"
        )


def compare_models(
    old: dict, new: dict, validate_date: str, predict_date: str
):
    """对比新旧模型的验证IC和预测分布。"""
    print("\n" + "=" * 95)
    print("四、新旧模型对比")
    print("=" * 95)

    old_name = f"旧模型(训练至{old['train_end']})"
    new_name = f"新模型(训练至{new['train_end']})"

    # 1. Walk-Forward CV IC 对比
    print(f"\n1. Walk-Forward CV IC 对比：")
    print(f"   {'模型':<30} {'均值IC':>8} {'各折IC':>30}")
    print("   " + "-" * 70)
    old_ic = old.get("cv_results", [])
    new_ic = new.get("cv_results", [])
    if old_ic:
        ic_str = "  ".join(f"{r['ic']:+.4f}" for r in old_ic)
        print(f"   {old_name:<30} {old.get('mean_ic', 0):>+8.4f}  {ic_str}")
    if new_ic:
        ic_str = "  ".join(f"{r['ic']:+.4f}" for r in new_ic)
        print(f"   {new_name:<30} {new.get('mean_ic', 0):>+8.4f}  {ic_str}")

    # 2. 验证集IC对比
    print(f"\n2. 验证集IC对比（{validate_date} 预测 → 次日收益）：")
    for model_data, model_label in [(old, old_name), (new, new_name)]:
        try:
            filt = predict_day(validate_date, model_data["factor_cols"], model_data["model"])
            valid = filt[filt["future_return_1d"].notna()].copy()
            ic_info = compute_ic(valid) if len(valid) > 20 else {}
            print(f"\n   {model_label}")
            print(f"     样本数={len(valid)} "
                  f"IC={ic_info.get('ic', 'N/A'):+.4f} "
                  f"收益差={ic_info.get('spread', 0)*100:+.2f}%"
                  if 'ic' in ic_info else f"     样本数={len(valid)} (不足)")
        except Exception as e:
            print(f"   {model_label}: 验证失败 - {e}")

    # 3. 最新预测排名重合度
    print(f"\n3. 最新预测（{predict_date}）排名重合度：")
    try:
        filt_old = predict_day(predict_date, old["factor_cols"], old["model"])
        filt_new = predict_day(predict_date, new["factor_cols"], new["model"])

        # 加载基本面
        fund = load_fundamentals("2026-05-08", filt_old["instrument"])
        for c in fund.columns:
            filt_old[c] = fund[c].values
            filt_new[c] = fund[c].values

        # Top 20 重合
        top_old = set(filt_old.nlargest(20, "score")["instrument"])
        top_new = set(filt_new.nlargest(20, "score")["instrument"])
        overlap = top_old & top_new
        print(f"     旧模型 Top 20 与 新模型 Top 20 重合：{len(overlap)}/{len(top_old)}")

        # 排名相关性（Spearman）
        merged = filt_old[["instrument", "score"]].merge(
            filt_new[["instrument", "score"]], on="instrument", suffixes=("_old", "_new")
        )
        if len(merged) > 10:
            from scipy.stats import spearmanr
            r, p = spearmanr(merged["score_old"], merged["score_new"])
            print(f"     全部股票排名 Spearman 相关：{r:+.4f} (p={p:.4f})")

        # 新旧模型 Top 20 并排
        print(f"\n   旧模型 Top 20：")
        old_top = filt_old.nlargest(20, "score")
        for i, (_, r) in enumerate(old_top.iterrows()):
            mc = f'{r["mcap"]:.1f}亿' if pd.notna(r.get("mcap")) else "N/A"
            print(f"     {i+1:>2}. {r['instrument']:14s} 分={r['score']:+.4f}  PE={r.get('pe','N/A')}  {mc}")

        print(f"\n   新模型 Top 20：")
        new_top = filt_new.nlargest(20, "score")
        for i, (_, r) in enumerate(new_top.iterrows()):
            mc = f'{r["mcap"]:.1f}亿' if pd.notna(r.get("mcap")) else "N/A"
            print(f"     {i+1:>2}. {r['instrument']:14s} 分={r['score']:+.4f}  PE={r.get('pe','N/A')}  {mc}")

    except Exception as e:
        import traceback
        print(f"     对比失败：{e}")
        traceback.print_exc()


# ── 主流程 ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="模型预测结果分析")
    parser.add_argument("--old", default="model_ridge_h1_20260331.pkl", help="旧模型文件")
    parser.add_argument("--new", default=None, help="新模型文件（默认自动检测最新）")
    parser.add_argument("--new-only", action="store_true", help="只分析新模型")
    parser.add_argument("--predict-date", default="20260511", help="最新预测日期")
    parser.add_argument("--validate-date", default="20260506", help="验证日期（T日）")
    args = parser.parse_args()

    # 自动检测最新模型
    if args.new is None and not args.new_only:
        models = sorted(Path(MODEL_DIR).glob("model_ridge_h1_*.pkl"))
        if models:
            args.new = str(models[-1].name)
            print(f"[自动检测最新模型] {args.new}")

    # 加载模型
    old_data = None if args.new_only else load_model(args.old)
    new_data = load_model(args.new) if args.new else None

    if old_data:
        print(f"旧模型：Ridge 训练至 {old_data['train_end']}  (IC={old_data['mean_ic']:.4f})")
    if new_data:
        print(f"新模型：Ridge 训练至 {new_data['train_end']}  (IC={new_data['mean_ic']:.4f})")
    print()

    # ===== 一、回测验证 =====
    val_date = args.validate_date
    print("=" * 95)
    print(f"一、回测验证：{val_date} 预测 → 次日实际收益")
    print("=" * 95)

    if old_data:
        filt_old = predict_day(val_date, old_data["factor_cols"], old_data["model"])
        valid_old = filt_old[filt_old["future_return_1d"].notna()].copy()
        ic_old = compute_ic(valid_old) if len(valid_old) > 20 else {}
        print_validation(
            f"旧模型(训练至{old_data['train_end']})",
            valid_old, ic_old,
        )

    if new_data:
        filt_new = predict_day(val_date, new_data["factor_cols"], new_data["model"])
        valid_new = filt_new[filt_new["future_return_1d"].notna()].copy()
        ic_new = compute_ic(valid_new) if len(valid_new) > 20 else {}
        print(f"\n  ---")
        print_validation(
            f"新模型(训练至{new_data['train_end']})",
            valid_new, ic_new,
        )

    # ===== 二、最新预测 =====
    pred_date = args.predict_date
    print()
    print("=" * 95)
    print(f"二、{pred_date} 最新预测")
    print("=" * 95)

    for model_data, model_label in [
        (old_data, f"旧模型(训练至{old_data['train_end']})")
        if old_data else (None, None),
        (new_data, f"新模型(训练至{new_data['train_end']})")
        if new_data else (None, None),
    ]:
        if model_data is None:
            continue

        filt = predict_day(pred_date, model_data["factor_cols"], model_data["model"])
        fund = load_fundamentals("2026-05-08", filt["instrument"])
        for c in fund.columns:
            filt[c] = fund[c].values

        top20 = print_prediction_table(filt, 20, f"[{model_label}]")

        # 映射涨跌幅
        if old_data:
            valid = filt_old[filt_old["future_return_1d"].notna()].copy()
            print_return_mapping(model_label, valid, top20, filt)
        elif new_data:
            valid = filt_new[filt_new["future_return_1d"].notna()].copy()
            print_return_mapping(model_label, valid, top20, filt)

    # ===== 三、说明 =====
    print()
    print("=" * 95)
    print("三、字段说明")
    print("=" * 95)
    print("  - 收盘价：实际市场数据（来自因子CSV），非预测")
    print("  - 预测分：模型输出的截面排名分（~-0.5 ~ +0.5），正值=看多，负值=看空")
    print("  - PE/PB/流通市值：来自 daily_basic，市值单位=亿元")
    print("  - 预估涨跌幅：基于验证集收益 vs 预测分的线性映射，仅供参考")
    print("  - IC>0 时映射有意义；IC<0 时映射方向会反转")

    # ===== 四、对比（如有两个模型） =====
    if old_data and new_data and old_data["train_end"] != new_data["train_end"]:
        compare_models(old_data, new_data, val_date, pred_date)


if __name__ == "__main__":
    main()

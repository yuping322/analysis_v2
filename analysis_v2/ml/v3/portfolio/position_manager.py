"""
持仓状态管理器：持久化真实持仓权重，而不是重建等权集合

核心功能：
1. 保存每日的真实 execute_weight
2. 记录持仓进入日期
3. 支持换手上限、成本、持有期等约束的精确计算
4. 提供持仓状态查询和更新接口
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class PositionRecord:
    """单只股票的持仓记录"""

    instrument: str
    entry_date: pd.Timestamp  # 持仓进入日期
    current_weight: float  # 当前权重
    target_weight: float  # 目标权重
    execute_weight: float  # 实际执行权重（考虑约束后）
    trade_date: pd.Timestamp  # 交易日


class PositionManager:
    """持仓状态管理器"""

    def __init__(self):
        self.positions: dict[str, PositionRecord] = {}  # instrument -> PositionRecord
        self.history: list[PositionRecord] = []  # 历史记录

    def update_positions(
        self,
        trade_date: pd.Timestamp,
        execute_weights: pd.DataFrame,
    ) -> None:
        """
        更新持仓状态

        参数
        ----
        trade_date : pd.Timestamp
            交易日
        execute_weights : pd.DataFrame
            执行权重，包含 instrument, weight 列
        """
        # 转换execute_weights为字典
        new_weights = dict(
            zip(execute_weights["instrument"], execute_weights["weight"])
        )

        # 更新现有持仓
        for instrument, record in list(self.positions.items()):
            if instrument in new_weights:
                # 更新权重
                record.current_weight = record.execute_weight
                record.target_weight = new_weights[instrument]
                record.execute_weight = new_weights[instrument]
                record.trade_date = trade_date

                # 如果权重为0，移除持仓
                if new_weights[instrument] == 0:
                    self.history.append(record)
                    del self.positions[instrument]
            else:
                # 股票不在新持仓中，权重设为0
                record.current_weight = record.execute_weight
                record.target_weight = 0
                record.execute_weight = 0
                record.trade_date = trade_date

                # 如果权重为0，移除持仓
                if record.execute_weight == 0:
                    self.history.append(record)
                    del self.positions[instrument]

        # 添加新持仓
        for instrument, weight in new_weights.items():
            if weight > 0 and instrument not in self.positions:
                new_record = PositionRecord(
                    instrument=instrument,
                    entry_date=trade_date,
                    current_weight=0,  # 之前未持仓
                    target_weight=weight,
                    execute_weight=weight,
                    trade_date=trade_date,
                )
                self.positions[instrument] = new_record

    def get_current_weights(self) -> pd.DataFrame:
        """
        获取当前持仓权重

        返回
        ----
        pd.DataFrame
            包含 instrument, weight 列
        """
        if not self.positions:
            return pd.DataFrame(columns=["instrument", "weight"])

        records = []
        for instrument, record in self.positions.items():
            if record.execute_weight > 0:
                records.append(
                    {
                        "instrument": instrument,
                        "weight": record.execute_weight,
                    }
                )

        return pd.DataFrame(records)

    def get_holding_history(self) -> pd.DataFrame:
        """
        获取持仓历史

        返回
        ----
        pd.DataFrame
            包含所有历史持仓记录
        """
        if not self.history:
            return pd.DataFrame(
                columns=[
                    "instrument",
                    "entry_date",
                    "current_weight",
                    "target_weight",
                    "execute_weight",
                    "trade_date",
                ]
            )

        return pd.DataFrame(
            [
                {
                    "instrument": record.instrument,
                    "entry_date": record.entry_date,
                    "current_weight": record.current_weight,
                    "target_weight": record.target_weight,
                    "execute_weight": record.execute_weight,
                    "trade_date": record.trade_date,
                }
                for record in self.history
            ]
        )

    def get_holding_days(self, instrument: str, current_date: pd.Timestamp) -> int:
        """
        计算持仓天数

        参数
        ----
        instrument : str
            股票代码
        current_date : pd.Timestamp
            当前日期

        返回
        ----
        int
            持仓天数，如果未持仓返回0
        """
        if instrument not in self.positions:
            return 0

        entry_date = self.positions[instrument].entry_date
        return (current_date - entry_date).days + 1

    def save_state(self, path: str) -> None:
        """
        保存持仓状态到文件

        参数
        ----
        path : str
            文件路径
        """
        state = {
            "positions": {
                inst: {
                    "instrument": record.instrument,
                    "entry_date": record.entry_date.isoformat(),
                    "current_weight": record.current_weight,
                    "target_weight": record.target_weight,
                    "execute_weight": record.execute_weight,
                    "trade_date": record.trade_date.isoformat(),
                }
                for inst, record in self.positions.items()
            },
            "history": [
                {
                    "instrument": record.instrument,
                    "entry_date": record.entry_date.isoformat(),
                    "current_weight": record.current_weight,
                    "target_weight": record.target_weight,
                    "execute_weight": record.execute_weight,
                    "trade_date": record.trade_date.isoformat(),
                }
                for record in self.history
            ],
        }

        import json

        with open(path, "w") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)

    @classmethod
    def load_state(cls, path: str) -> PositionManager:
        """
        从文件加载持仓状态

        参数
        ----
        path : str
            文件路径

        返回
        ----
        PositionManager
            加载后的持仓管理器
        """
        import json

        with open(path) as f:
            state = json.load(f)

        manager = cls()

        # 加载当前持仓
        for inst, data in state["positions"].items():
            record = PositionRecord(
                instrument=data["instrument"],
                entry_date=pd.Timestamp(data["entry_date"]),
                current_weight=data["current_weight"],
                target_weight=data["target_weight"],
                execute_weight=data["execute_weight"],
                trade_date=pd.Timestamp(data["trade_date"]),
            )
            manager.positions[inst] = record

        # 加载历史记录
        for data in state["history"]:
            record = PositionRecord(
                instrument=data["instrument"],
                entry_date=pd.Timestamp(data["entry_date"]),
                current_weight=data["current_weight"],
                target_weight=data["target_weight"],
                execute_weight=data["execute_weight"],
                trade_date=pd.Timestamp(data["trade_date"]),
            )
            manager.history.append(record)

        return manager


def apply_position_constraints(
    target_weights: pd.DataFrame,
    position_manager: PositionManager,
    min_holding_days: int,
    turnover_cap: float,
    trade_date: pd.Timestamp,
) -> pd.DataFrame:
    """
    应用持仓约束：最小持有期和换手上限

    参数
    ----
    target_weights : pd.DataFrame
        目标权重，包含 instrument, weight 列
    position_manager : PositionManager
        持仓状态管理器
    min_holding_days : int
        最小持有期（天）
    turnover_cap : float
        日换手上限
    trade_date : pd.Timestamp
        交易日

    返回
    ----
    pd.DataFrame
        应用约束后的执行权重
    """
    # 获取当前持仓
    current_weights_df = position_manager.get_current_weights()

    # 应用最小持有期约束
    constrained_weights = target_weights.copy()

    for idx, row in constrained_weights.iterrows():
        instrument = row["instrument"]
        holding_days = position_manager.get_holding_days(instrument, trade_date)

        # 如果持仓天数小于最小持有期，且目标权重为0（要卖出），则不允许卖出
        if holding_days > 0 and holding_days < min_holding_days and row["weight"] == 0:
            # 保持当前持仓
            current_weight = 0
            if (
                not current_weights_df.empty
                and instrument in current_weights_df["instrument"].values
            ):
                current_weight = current_weights_df[
                    current_weights_df["instrument"] == instrument
                ]["weight"].iloc[0]

            if current_weight > 0:
                constrained_weights.loc[idx, "weight"] = current_weight

    # 应用换手上限约束
    if not current_weights_df.empty and len(constrained_weights) > 0:
        # 计算换手率
        merged = pd.merge(
            current_weights_df.rename(columns={"weight": "current_weight"}),
            constrained_weights.rename(columns={"weight": "target_weight"}),
            on="instrument",
            how="outer",
        ).fillna(0)

        # 计算绝对换手
        merged["turnover"] = abs(merged["target_weight"] - merged["current_weight"])
        total_turnover = merged["turnover"].sum() / 2  # 双边换手除以2

        # 如果超过换手上限，按比例缩放
        if total_turnover > turnover_cap:
            scale_factor = turnover_cap / total_turnover

            # 调整目标权重
            merged["adjusted_weight"] = (
                merged["current_weight"]
                + (merged["target_weight"] - merged["current_weight"]) * scale_factor
            )

            # 确保权重和为1
            adjusted_sum = merged["adjusted_weight"].sum()
            if adjusted_sum > 0:
                merged["adjusted_weight"] = merged["adjusted_weight"] / adjusted_sum

            constrained_weights = merged[["instrument", "adjusted_weight"]].rename(
                columns={"adjusted_weight": "weight"}
            )
        else:
            constrained_weights = constrained_weights.rename(
                columns={"weight": "weight"}
            )

    return constrained_weights

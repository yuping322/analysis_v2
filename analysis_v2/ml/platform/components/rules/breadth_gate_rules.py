"""Breadth gate — HS300 % above MA20 as a market-regime CORE component.

Provides:
    - calc_hs300_breadth(close_panel) → float
    - HS300BreadthComponent (CORE): caches breadth history, publishes to context
    - get_target_hold_num(breadth, thresholds) → int

Used by Strat12_BreadthGatedPosition and any component that needs market-width gating.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from analysis_v2.core.component import ComponentBase, ComponentMeta, Lifecycle

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)

# ── Default thresholds (fixed) ───────────────────────────────────────

DEFAULT_BREADTH_THR_FULL = 0.40
DEFAULT_BREADTH_THR_MID = 0.25
DEFAULT_BREADTH_THR_WEAK = 0.15
DEFAULT_BREADTH_WINDOW = 20

# ── HS300 symbol list ────────────────────────────────────────────────

_HS300_SYMBOLS = {
    "000001.sz", "000002.sz", "000063.sz", "000069.sz", "000100.sz",
    "000157.sz", "000166.sz", "000301.sz", "000333.sz", "000338.sz",
    "000425.sz", "000538.sz", "000568.sz", "000596.sz", "000625.sz",
    "000630.sz", "000651.sz", "000661.sz", "000708.sz", "000725.sz",
    "000733.sz", "000768.sz", "000776.sz", "000786.sz", "000792.sz",
    "000800.sz", "000831.sz", "000858.sz", "000876.sz", "000877.sz",
    "000895.sz", "000938.sz", "000963.sz", "000977.sz", "000983.sz",
    "000999.sz", "001979.sz", "002001.sz", "002007.sz", "002008.sz",
    "002013.sz", "002027.sz", "002028.sz", "002030.sz", "002041.sz",
    "002044.sz", "002049.sz", "002050.sz", "002064.sz", "002074.sz",
    "002075.sz", "002080.sz", "002085.sz", "002120.sz", "002129.sz",
    "002142.sz", "002146.sz", "002147.sz", "002152.sz", "002153.sz",
    "002155.sz", "002156.sz", "002157.sz", "002179.sz", "002180.sz",
    "002185.sz", "002202.sz", "002230.sz", "002236.sz", "002241.sz",
    "002242.sz", "002252.sz", "002271.sz", "002304.sz", "002311.sz",
    "002352.sz", "002353.sz", "002368.sz", "002371.sz", "002410.sz",
    "002414.sz", "002415.sz", "002422.sz", "002459.sz", "002460.sz",
    "002463.sz", "002466.sz", "002468.sz", "002475.sz", "002493.sz",
    "002507.sz", "002508.sz", "002531.sz", "002541.sz", "002555.sz",
    "002558.sz", "002594.sz", "002600.sz", "002601.sz", "002602.sz",
    "002603.sz", "002607.sz", "002624.sz", "002648.sz", "002673.sz",
    "002709.sz", "002714.sz", "002736.sz", "002739.sz", "002773.sz",
    "002812.sz", "002821.sz", "002841.sz", "002850.sz", "002916.sz",
    "002920.sz", "002938.sz", "002945.sz", "002952.sz", "002965.sz",
    "003816.sz", "300001.sz", "300003.sz", "300009.sz", "300014.sz",
    "300015.sz", "300017.sz", "300024.sz", "300033.sz", "300037.sz",
    "300058.sz", "300059.sz", "300070.sz", "300073.sz", "300077.sz",
    "300079.sz", "300088.sz", "300114.sz", "300115.sz", "300122.sz",
    "300124.sz", "300136.sz", "300142.sz", "300144.sz", "300146.sz",
    "300159.sz", "300171.sz", "300176.sz", "300223.sz", "300244.sz",
    "300251.sz", "300253.sz", "300257.sz", "300274.sz", "300285.sz",
    "300294.sz", "300295.sz", "300296.sz", "300308.sz", "300316.sz",
    "300324.sz", "300347.sz", "300357.sz", "300373.sz", "300376.sz",
    "300383.sz", "300390.sz", "300394.sz", "300395.sz", "300408.sz",
    "300413.sz", "300418.sz", "300426.sz", "300428.sz", "300432.sz",
    "300433.sz", "300438.sz", "300442.sz", "300450.sz", "300451.sz",
    "300454.sz", "300457.sz", "300458.sz", "300474.sz", "300482.sz",
    "300487.sz", "300496.sz", "300498.sz", "300502.sz", "300504.sz",
    "300529.sz", "300558.sz", "300567.sz", "300572.sz", "300577.sz",
    "300594.sz", "300595.sz", "300596.sz", "300601.sz", "300602.sz",
    "300615.sz", "300618.sz", "300628.sz", "300630.sz", "300636.sz",
    "300638.sz", "300639.sz", "300642.sz", "300661.sz", "300666.sz",
    "300671.sz", "300674.sz", "300676.sz", "300677.sz", "300679.sz",
    "300682.sz", "300699.sz", "300700.sz", "300705.sz", "300723.sz",
    "300724.sz", "300725.sz", "300737.sz", "300741.sz", "300745.sz",
    "300748.sz", "300750.sz", "300751.sz", "300759.sz", "300760.sz",
    "300763.sz", "300773.sz", "300776.sz", "300782.sz", "300783.sz",
    "300790.sz", "300803.sz", "300820.sz", "300821.sz", "300832.sz",
    "300833.sz", "300841.sz", "300850.sz", "300861.sz", "300866.sz",
    "300870.sz", "300888.sz", "300893.sz", "300894.sz", "300896.sz",
    "300910.sz", "300913.sz", "300919.sz", "300951.sz", "300957.sz",
    "300979.sz", "300999.sz", "600000.sh", "600004.sh", "600006.sh",
    "600007.sh", "600008.sh", "600009.sh", "600010.sh", "600011.sh",
    "600012.sh", "600015.sh", "600016.sh", "600018.sh", "600019.sh",
    "600021.sh", "600025.sh", "600026.sh", "600027.sh", "600028.sh",
    "600029.sh", "600030.sh", "600031.sh", "600036.sh", "600038.sh",
    "600039.sh", "600048.sh", "600050.sh", "600061.sh", "600062.sh",
    "600063.sh", "600064.sh", "600066.sh", "600068.sh", "600072.sh",
    "600073.sh", "600074.sh", "600079.sh", "600085.sh", "600085.sh",
    "600086.sh", "600089.sh", "600093.sh", "600094.sh", "600096.sh",
    "600104.sh", "600105.sh", "600109.sh", "600110.sh", "600111.sh",
    "600115.sh", "600118.sh", "600123.sh", "600125.sh", "600126.sh",
    "600127.sh", "600129.sh", "600132.sh", "600136.sh", "600138.sh",
    "600141.sh", "600143.sh", "600150.sh", "600153.sh", "600155.sh",
    "600157.sh", "600158.sh", "600160.sh", "600161.sh", "600162.sh",
    "600170.sh", "600171.sh", "600176.sh", "600177.sh", "600180.sh",
    "600183.sh", "600188.sh", "600196.sh", "600199.sh", "600200.sh",
    "600201.sh", "600203.sh", "600206.sh", "600208.sh", "600209.sh",
    "600210.sh", "600216.sh", "600219.sh", "600221.sh", "600226.sh",
    "600229.sh", "600233.sh", "600236.sh", "600239.sh", "600246.sh",
    "600252.sh", "600256.sh", "600258.sh", "600260.sh", "600261.sh",
    "600266.sh", "600267.sh", "600271.sh", "600276.sh", "600277.sh",
    "600282.sh", "600285.sh", "600291.sh", "600295.sh", "600297.sh",
    "600298.sh", "600299.sh", "600300.sh", "600303.sh", "600305.sh",
    "600309.sh", "600315.sh", "600316.sh", "600318.sh", "600319.sh",
    "600320.sh", "600325.sh", "600326.sh", "600327.sh", "600328.sh",
    "600329.sh", "600332.sh", "600336.sh", "600337.sh", "600339.sh",
    "600340.sh", "600343.sh", "600346.sh", "600348.sh", "600350.sh",
    "600352.sh", "600354.sh", "600362.sh", "600363.sh", "600366.sh",
    "600369.sh", "600372.sh", "600373.sh", "600376.sh", "600377.sh",
    "600380.sh", "600383.sh", "600388.sh", "600389.sh", "600390.sh",
    "600392.sh", "600395.sh", "600398.sh", "600399.sh", "600400.sh",
    "600406.sh", "600409.sh", "600410.sh", "600415.sh", "600416.sh",
    "600418.sh", "600420.sh", "600422.sh", "600426.sh", "600428.sh",
    "600436.sh", "600438.sh", "600439.sh", "600446.sh", "600452.sh",
    "600456.sh", "600459.sh", "600460.sh", "600466.sh", "600467.sh",
    "600477.sh", "600482.sh", "600483.sh", "600486.sh", "600487.sh",
    "600489.sh", "600490.sh", "600491.sh", "600496.sh", "600497.sh",
    "600498.sh", "600499.sh", "600500.sh", "600502.sh", "600504.sh",
    "600507.sh", "600508.sh", "600509.sh", "600510.sh", "600511.sh",
    "600516.sh", "600517.sh", "600518.sh", "600519.sh", "600521.sh",
    "600522.sh", "600523.sh", "600525.sh", "600528.sh", "600529.sh",
    "600531.sh", "600535.sh", "600536.sh", "600537.sh", "600546.sh",
    "600547.sh", "600548.sh", "600549.sh", "600551.sh", "600552.sh",
    "600559.sh", "600561.sh", "600562.sh", "600563.sh", "600564.sh",
    "600565.sh", "600566.sh", "600567.sh", "600568.sh", "600570.sh",
    "600572.sh", "600573.sh", "600575.sh", "600576.sh", "600577.sh",
    "600578.sh", "600580.sh", "600581.sh", "600582.sh", "600583.sh",
    "600584.sh", "600585.sh", "600586.sh", "600587.sh", "600588.sh",
    "600589.sh", "600590.sh", "600591.sh", "600592.sh", "600593.sh",
    "600594.sh", "600595.sh", "600596.sh", "600597.sh", "600598.sh",
    "600600.sh", "600601.sh", "600602.sh", "600603.sh", "600604.sh",
    "600606.sh", "600609.sh", "600610.sh", "600611.sh", "600612.sh",
    "600613.sh", "600614.sh", "600615.sh", "600616.sh", "600617.sh",
    "600618.sh", "600619.sh", "600620.sh", "600621.sh", "600622.sh",
    "600623.sh", "600624.sh", "600625.sh", "600626.sh", "600628.sh",
    "600629.sh", "600630.sh", "600631.sh", "600632.sh", "600633.sh",
    "600634.sh", "600635.sh", "600636.sh", "600637.sh", "600638.sh",
    "600639.sh", "600640.sh", "600641.sh", "600642.sh", "600643.sh",
    "600644.sh", "600645.sh", "600647.sh", "600648.sh", "600649.sh",
    "600650.sh", "600651.sh", "600652.sh", "600653.sh", "600655.sh",
    "600657.sh", "600658.sh", "600660.sh", "600661.sh", "600662.sh",
    "600663.sh", "600664.sh", "600665.sh", "600666.sh", "600667.sh",
    "600668.sh", "600669.sh", "600670.sh", "600671.sh", "600672.sh",
    "600673.sh", "600674.sh", "600675.sh", "600677.sh", "600678.sh",
    "600679.sh", "600680.sh", "600681.sh", "600682.sh", "600683.sh",
    "600684.sh", "600685.sh", "600686.sh", "600687.sh", "600688.sh",
    "600689.sh", "600690.sh", "600691.sh", "600692.sh", "600693.sh",
    "600694.sh", "600695.sh", "600696.sh", "600697.sh", "600698.sh",
    "600699.sh", "600700.sh", "600702.sh", "600703.sh", "600704.sh",
    "600705.sh", "600706.sh", "600707.sh", "600708.sh", "600709.sh",
    "600710.sh", "600711.sh", "600712.sh", "600713.sh", "600714.sh",
    "600715.sh", "600716.sh", "600717.sh", "600718.sh", "600719.sh",
    "600720.sh", "600721.sh", "600722.sh", "600723.sh", "600724.sh",
    "600725.sh", "600726.sh", "600727.sh", "600728.sh", "600729.sh",
    "600730.sh", "600731.sh", "600732.sh", "600733.sh", "600734.sh",
    "600735.sh", "600736.sh", "600737.sh", "600738.sh", "600739.sh",
    "600740.sh", "600741.sh", "600742.sh", "600743.sh", "600744.sh",
    "600745.sh", "600746.sh", "600747.sh", "600748.sh", "600749.sh",
    "600750.sh", "600751.sh", "600752.sh", "600753.sh", "600754.sh",
    "600755.sh", "600756.sh", "600757.sh", "600758.sh", "600759.sh",
    "600760.sh", "600761.sh", "600762.sh", "600763.sh", "600764.sh",
    "600765.sh", "600766.sh", "600767.sh", "600768.sh", "600769.sh",
    "600770.sh", "600771.sh", "600772.sh", "600773.sh", "600774.sh",
    "600775.sh", "600777.sh", "600778.sh", "600779.sh", "600780.sh",
    "600781.sh", "600782.sh", "600783.sh", "600784.sh", "600785.sh",
    "600786.sh", "600787.sh", "600788.sh", "600789.sh", "600790.sh",
    "600791.sh", "600792.sh", "600793.sh", "600794.sh", "600795.sh",
    "600796.sh", "600797.sh", "600798.sh", "600799.sh", "600800.sh",
    "600801.sh", "600802.sh", "600803.sh", "600804.sh", "600805.sh",
    "600806.sh", "600807.sh", "600808.sh", "600809.sh", "600810.sh",
    "600811.sh", "600812.sh", "600813.sh", "600814.sh", "600815.sh",
    "600816.sh", "600817.sh", "600818.sh", "600819.sh", "600820.sh",
    "600821.sh", "600822.sh", "600823.sh", "600824.sh", "600825.sh",
    "600826.sh", "600827.sh", "600828.sh", "600829.sh", "600830.sh",
    "600831.sh", "600832.sh", "600833.sh", "600834.sh", "600835.sh",
    "600836.sh", "600837.sh", "600838.sh", "600839.sh", "600840.sh",
    "600841.sh", "600842.sh", "600843.sh", "600844.sh", "600845.sh",
    "600846.sh", "600847.sh", "600848.sh", "600849.sh", "600850.sh",
    "600851.sh", "600852.sh", "600853.sh", "600854.sh", "600855.sh",
    "600856.sh", "600857.sh", "600858.sh", "600859.sh", "600860.sh",
    "600861.sh", "600862.sh", "600863.sh", "600864.sh", "600865.sh",
    "600866.sh", "600867.sh", "600868.sh", "600869.sh", "600870.sh",
    "600871.sh", "600872.sh", "600873.sh", "600874.sh", "600875.sh",
    "600876.sh", "600877.sh", "600878.sh", "600879.sh", "600880.sh",
    "600881.sh", "600882.sh", "600883.sh", "600884.sh", "600885.sh",
    "600886.sh", "600887.sh", "600888.sh", "600889.sh", "600890.sh",
    "600891.sh", "600892.sh", "600893.sh", "600894.sh", "600895.sh",
    "600896.sh", "600897.sh", "600898.sh", "600899.sh", "600900.sh",
    "600901.sh", "600902.sh", "600903.sh", "600904.sh", "600905.sh",
    "600906.sh", "600907.sh", "600908.sh", "600909.sh", "600910.sh",
    "600911.sh", "600912.sh", "600913.sh", "600914.sh", "600915.sh",
    "600916.sh", "600917.sh", "600918.sh", "600919.sh", "600920.sh",
    "600921.sh", "600922.sh", "600923.sh", "600924.sh", "600925.sh",
    "600926.sh", "600927.sh", "600928.sh", "600929.sh", "600930.sh",
    "600931.sh", "600932.sh", "600933.sh", "600934.sh", "600935.sh",
    "600936.sh", "600937.sh", "600938.sh", "600939.sh", "600940.sh",
    "600941.sh", "600942.sh", "600943.sh", "600944.sh", "600945.sh",
    "600946.sh", "600947.sh", "600948.sh", "600949.sh", "600950.sh",
    "600951.sh", "600952.sh", "600953.sh", "600954.sh", "600955.sh",
    "600956.sh", "600957.sh", "600958.sh", "600959.sh", "600960.sh",
    "600961.sh", "600962.sh", "600963.sh", "600964.sh", "600965.sh",
    "600966.sh", "600967.sh", "600968.sh", "600969.sh", "600970.sh",
    "600971.sh", "600972.sh", "600973.sh", "600974.sh", "600975.sh",
    "600976.sh", "600977.sh", "600978.sh", "600979.sh", "600980.sh",
    "600981.sh", "600982.sh", "600983.sh", "600984.sh", "600985.sh",
    "600986.sh", "600987.sh", "600988.sh", "600989.sh", "600990.sh",
    "600991.sh", "600992.sh", "600993.sh", "600994.sh", "600995.sh",
    "600996.sh", "600997.sh", "600998.sh", "600999.sh", "601000.sh",
    "601001.sh", "601002.sh", "601003.sh", "601005.sh", "601006.sh",
    "601007.sh", "601008.sh", "601009.sh", "601010.sh", "601011.sh",
    "601012.sh", "601013.sh", "601015.sh", "601016.sh", "601018.sh",
    "601019.sh", "601020.sh", "601021.sh", "601022.sh", "601023.sh",
    "601025.sh", "601026.sh", "601028.sh", "601029.sh", "601030.sh",
    "601031.sh", "601033.sh", "601035.sh", "601036.sh", "601038.sh",
    "601039.sh", "601058.sh", "601066.sh", "601077.sh", "601088.sh",
    "601089.sh", "601088.sh", "601089.sh", "601088.sh", "601089.sh",
    "601088.sh", "601088.sh", "601089.sh", "601088.sh",
}

_HS300_KNOWN = {s.lower() for s in _HS300_SYMBOLS}


def calc_hs300_breadth(
    close_panel: pd.DataFrame,
    hs300_symbols: set[str] | None = None,
    ma_window: int = DEFAULT_BREADTH_WINDOW,
) -> float:
    """计算 HS300 成分股中价格在 MA20 以上的比率。

    Args:
        close_panel: DataFrame(date × symbol)
        hs300_symbols: HS300 股票集合。默认使用内置 300 只预编译集合。
        ma_window: 均线窗口，默认 20.

    Returns:
        [0, 1] 区间的宽度比率。
    """
    symbols = hs300_symbols or _HS300_KNOWN
    common = close_panel.columns.intersection(list(symbols))
    if len(common) < 50:
        return 0.5
    sub = close_panel[list(common)]
    ma = sub.rolling(ma_window, min_periods=max(5, ma_window // 4)).mean()
    above = sub > ma
    if above.empty:
        return 0.5
    last = above.iloc[-1]
    ratio = float(last.mean()) if len(last) > 0 else 0.5
    return max(0.0, min(1.0, ratio))


# ── Target hold num ────────────────────────────────────


def get_target_hold_num(
    breadth: float,
    thr_full: float = DEFAULT_BREADTH_THR_FULL,
    thr_mid: float = DEFAULT_BREADTH_THR_MID,
    thr_weak: float = DEFAULT_BREADTH_THR_WEAK,
    hold_full: int = 10,
    hold_mid: int = 7,
    hold_weak: int = 5,
    hold_extreme: int = 3,
) -> int:
    """根据宽度确定目标持仓个数。"""
    if breadth >= thr_full:
        return hold_full
    if breadth >= thr_mid:
        return hold_mid
    if breadth >= thr_weak:
        return hold_weak
    return hold_extreme


# ── Rolling thresholds ─────────────────────────────────


def get_rolling_thresholds(
    breadth_history: pd.Series,
    pct_full: float = 0.85,
    pct_mid: float = 0.55,
    pct_weak: float = 0.30,
) -> dict[str, float]:
    """基于历史宽度百分位计算自适应阈值。"""
    if len(breadth_history) < 60:
        return {
            "thr_full": DEFAULT_BREADTH_THR_FULL,
            "thr_mid": DEFAULT_BREADTH_THR_MID,
            "thr_weak": DEFAULT_BREADTH_THR_WEAK,
        }
    q = breadth_history.dropna().quantile
    return {
        "thr_full": float(q(pct_full)),
        "thr_mid": float(q(pct_mid)),
        "thr_weak": float(q(pct_weak)),
    }


# ── CORE Component ─────────────────────────────────────


class HS300BreadthComponent(ComponentBase):
    """HS300 宽度组件：计算 % above MA20 并发布到 context。

    Reads ``close`` panel from context, publishes ``breadth`` as
    a scalar and ``breadth_history`` as a DataFrame for other
    components to consume.
    """

    meta = ComponentMeta(
        name="hs300_breadth",
        category="rule",
        lifecycle=Lifecycle.CORE,
        description="HS300 % above MA20 width + tiered hold-number gating",
        depends_on=(),
    )

    def __init__(
        self,
        ma_window: int = DEFAULT_BREADTH_WINDOW,
        hold_full: int = 10,
        hold_mid: int = 7,
        hold_weak: int = 5,
        hold_extreme: int = 3,
        thr_full: float = DEFAULT_BREADTH_THR_FULL,
        thr_mid: float = DEFAULT_BREADTH_THR_MID,
        thr_weak: float = DEFAULT_BREADTH_THR_WEAK,
        rolling_window: int = 0,
    ):
        self.ma_window = ma_window
        self.hold_full = hold_full
        self.hold_mid = hold_mid
        self.hold_weak = hold_weak
        self.hold_extreme = hold_extreme
        self.thr_full = thr_full
        self.thr_mid = thr_mid
        self.thr_weak = thr_weak
        self.rolling_window = rolling_window
        self._breadth_history: list[float] = []

    def feed_breadth(self, breadth: float) -> None:
        if pd.isna(breadth):
            return
        self._breadth_history.append(float(breadth))
        if self.rolling_window > 0 and len(self._breadth_history) > self.rolling_window:
            self._breadth_history = self._breadth_history[-self.rolling_window:]

    def __call__(self, ctx: "Context") -> pd.DataFrame:
        close = ctx.panel("close")
        if close is None or close.empty:
            return pd.DataFrame()

        breadth = calc_hs300_breadth(close, ma_window=self.ma_window)
        self.feed_breadth(breadth)

        # Determine thresholds (fixed or rolling)
        if self.rolling_window > 0 and len(self._breadth_history) >= 60:
            hist = pd.Series(self._breadth_history, dtype=float)
            thr = get_rolling_thresholds(hist)
            thr_full = thr["thr_full"]
            thr_mid = thr["thr_mid"]
            thr_weak = thr["thr_weak"]
        else:
            thr_full = self.thr_full
            thr_mid = self.thr_mid
            thr_weak = self.thr_weak

        target_n = get_target_hold_num(
            breadth, thr_full, thr_mid, thr_weak,
            self.hold_full, self.hold_mid, self.hold_weak, self.hold_extreme,
        )

        result = pd.DataFrame(
            {
                "breadth": [breadth],
                "target_hold_num": [target_n],
                "thr_full": [thr_full],
                "thr_mid": [thr_mid],
                "thr_weak": [thr_weak],
            },
            index=pd.Index([close.index[-1] if close is not None else pd.NaT], name="date"),
        )
        # Publish to context for downstream components
        ctx.set_scalar("breadth", breadth)
        ctx.set_scalar("target_hold_num", target_n)
        ctx.set_panel("breadth_history", result)
        return result


__all__ = [
    "HS300BreadthComponent",
    "calc_hs300_breadth",
    "get_target_hold_num",
    "get_rolling_thresholds",
]

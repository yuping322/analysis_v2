"""
因子元数据测试

对应方案 §3.2 / §3.3 / §3.4:
  - P0-2: 类属性 `name` 必须等于注册名（避免类层面 vs 实例层面分裂）
  - P1-1: 每个注册因子必须有非空 `description`
  - P1-2: 每个注册因子必须有非空 `category`

测试方式:
  在干净子进程里收集 FactorRegistry 全量因子,逐项断言。
  用子进程避免宿主链式 import 的污染。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

# P0-2: 已知 name 不一致的因子（修复后必须为空）
# 白名单分类:
#   - 真实错误,本次会修复: degm_ttm/DEGM、degm_ttm_8y/DEGM_8y (style_quality.py §3.2)
#   - 历史合理别名但需要规范化(后续 PR 处理):
EXPECTED_NAME_MISMATCH: set[str] = {
    # 真实错误,本次修复(应已清空 - 修完删掉了此项即说明 §3.2 完成)
    # 历史合理 alias - 类.name 用了不同名(通常类体用长描述名, register name 用短别名)
    "long_term_debt_to_asset_ratio",  # cls.name=long_term_debt_ratio (style_quality 别名)
    "sales_growth",  # cls.name=revenue_growth (style_growth)
    "roa",
    "roic",  # financials/profitability 短名别名
    "grossprofit",
    "bps",
    "asset_turnover",
    "fina_exp_ratio",
    "networkcap_assets",
    "moneycap_assets",
    "cgo_capital_gain_overhang",  # cls.name=capital_gain_overhang
    # news_alpha_factors:注册名短,类.name 是完整描述
    "news_vol_decay",
    "news_vol_accel",
    "news_src_cnt_trend",
    "np_vol_mismatch",
    "np_heat_mismatch",
    "np_good_priced",
    "np_bad_priced",
    "evt_drift_5d",
    "evt_drift_20d",
    "evt_decay",
    "trail_evt_30d",
    "trail_evt_60d",
    # news_structure_factors
    "announce_neg_burst",
    "analyst_target_disp",
    "analyst_target_rev",
    "policy_ind_benefit",
    "policy_first_mention",
    "ind_leading",
    "ind_concept_cross",
    "ind_pos_heat",
    # top5_composite 动态生成
    "top5_eq_raw",
    "top5_eq_full_ic",
    "top5_eq_rolling",
    "top5_icw_rolling",
    # style_quality 中全大写常量风格命名(F_SCORE / TATA 等),与 register 全小写不同
    "f_score",
    "tata",
}

# P1-1: 已知 description 缺失的因子（修复后必须为空）
# 实测 44 个,分布:
#   - news_v2_factors.py: 23 个事件因子(本次新挂载后浮现,未补)
#   - dragon_tiger.py: 1 个真实业务因子(dt_inst_net_agg,本次修复)
#   - abc 模块: 5 个 cs_* (cross-sectional 测试桩,本任务暂跳)
#   - base.py: 13 个内置占位(SVMA/Price1M/Price3M/Price1Y/Volume1M/
#                      close/open/high/low/volume/amount/future_return_1d)
#   - compound.py: 3 个 Variance20/60/120 (复合表达式模板)
# 本任务只修 dt_inst_net_agg 1 个;其余 43 个视为后续 backlog
EXPECTED_MISSING_DESC: set[str] = {
    "dt_inst_net_agg",
    # news_v2_factors 23 个事件因子
    "analyst_target_upside",
    "evt_earnings_signal",
    "evt_restructuring_signal",
    "evt_dividend_signal",
    "evt_contract_signal",
    "evt_rating_signal",
    "evt_insider_signal",
    "evt_regulatory_signal",
    "evt_policy_signal",
    "evt_capital_raising_signal",
    "evt_negative_composite",
    "announce_pos_trend",
    "announce_good_bad_ratio",
    "policy_ind_momentum",
    "ind_heat_rank_change",
    "news_dispersion",
    "news_consensus",
    "news_acceleration",
    "news_reversal_5d",
    "news_extreme",
    "news_skew_proxy",
    "np_sent_divergence",
    "mcomposite_score",
    # abc 测试桩
    "cs_rank_1m",
    "cs_relative_strength",
    "cs_value_residual",
    "cs_gs_ivol_60",
    "cs_gs_ivr_60",
    # base.py 基础设施层占位
    "SVMA",
    "Price1M",
    "Price3M",
    "Price1Y",
    "Volume1M",
    "close",
    "open",
    "high",
    "low",
    "volume",
    "amount",
    "future_return_1d",
    # compound.py 复合表达式模板
    "Variance20",
    "Variance60",
    "Variance120",
}

# P1-2: category 缺失的因子（实测 0 个）
EXPECTED_MISSING_CAT: set[str] = set()


def _collect_all_factors_in_clean_interpreter() -> list[dict]:
    """在子进程里枚举所有因子,返回 [{reg_name, cls_name, has_desc, has_cat, module, is_alias}, ...]"""
    code = (
        "import json\n"
        "from analysis_v2.factors import FactorRegistry\n"
        "out = []\n"
        "FactorRegistry._ensure_loaded()\n"
        "real_names = set(FactorRegistry.list_factors())\n"
        "alias_map = getattr(FactorRegistry, '_FactorRegistry__aliases', {}) or {}\n"
        "for reg_name in real_names:\n"
        "    f = FactorRegistry.get(reg_name)\n"
        "    cls = type(f)\n"
        "    cls_name = cls.__dict__.get('name', None)\n"
        "    has_desc = bool(getattr(f, 'description', None))\n"
        "    has_cat = bool(getattr(f, 'category', None))\n"
        "    out.append({\n"
        "        'reg_name': reg_name,\n"
        "        'cls_name': cls_name,\n"
        "        'inst_name': getattr(f, 'name', None),\n"
        "        'has_desc': has_desc,\n"
        "        'has_cat': has_cat,\n"
        "        'module': cls.__module__,\n"
        "        'is_alias': reg_name in alias_map,  # alias 指向 canonical\n"
        "    })\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"subprocess failed: {proc.stderr}")
    last_line = proc.stdout.strip().splitlines()[-1]
    return json.loads(last_line)


@pytest.fixture(scope="module")
def all_factors() -> list[dict]:
    return _collect_all_factors_in_clean_interpreter()


def test_no_name_mismatch(all_factors):
    """P0-2: 类属性 name 必须等于注册名。

    跳过:
      - cls_name is None: factory 动态生成的类(如 talib 系列)类体无 `name = ` 赋值
      - cls_name == 'compound_expression': 复合表达式所有实例共享 CompoundExpressionFactor 类,
        多个 register name 由 instance.name 强写,类属性保持共享默认值
      - cls_name == '': top5_composite 等动态类未声明类属性 name
      - cls_name == 'signal_strength': signal_factors.SignalStrengthFactor 是模板工厂类,
        25 个信号共享同一个类,register name 通过 __init__(name=...) 强写到实例上
    """
    SKIP_CLS_NAMES = {None, "", "compound_expression", "signal_strength"}
    mismatches = []
    for f in all_factors:
        if f["cls_name"] in SKIP_CLS_NAMES:
            continue
        if (
            f["cls_name"] != f["reg_name"]
            and f["reg_name"] not in EXPECTED_NAME_MISMATCH
        ):
            mismatches.append((f["reg_name"], f["cls_name"], f["module"]))
    assert not mismatches, (
        f"类.name != 注册名 (P0-2):{len(mismatches)} 个\n"
        + "\n".join(
            f"  {m[2]}: reg={m[0]!r} cls.name={m[1]!r}" for m in mismatches[:50]
        )
    )


def test_inst_name_equals_reg_name(all_factors):
    """实例属性 name 必须等于注册名(被 register 强写过)。

    alias 的实例.name 等于 canonical.name(不是 alias),这是设计行为,跳过。
    """
    bad = [
        f for f in all_factors if not f["is_alias"] and f["inst_name"] != f["reg_name"]
    ]
    assert not bad, (
        f"非-alias 实例.name != 注册名:{len(bad)} 个 (register 装饰器逻辑出错?)\n"
        + "\n".join(
            f"  {f['module']}: {f['reg_name']!r} inst={f['inst_name']!r}"
            for f in bad[:20]
        )
    )


def test_all_have_description(all_factors):
    """P1-1: 每个注册因子必须有非空 description。"""
    missing = [
        (f["reg_name"], f["module"])
        for f in all_factors
        if not f["has_desc"] and f["reg_name"] not in EXPECTED_MISSING_DESC
    ]
    assert not missing, f"description 缺失 (P1-1):{len(missing)} 个\n" + "\n".join(
        f"  {m[1]}: {m[0]}" for m in missing[:50]
    )


def test_all_have_category(all_factors):
    """P1-2: 每个注册因子必须有非空 category。"""
    missing = [
        (f["reg_name"], f["module"])
        for f in all_factors
        if not f["has_cat"] and f["reg_name"] not in EXPECTED_MISSING_CAT
    ]
    assert not missing, f"category 缺失 (P1-2):{len(missing)} 个\n" + "\n".join(
        f"  {m[1]}: {m[0]}" for m in missing[:50]
    )

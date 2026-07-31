"""factors/orthogonalize.py 测试 — 用合成数据验证三种方法的语义。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.orthogonalize import orthogonalize


# ── 合成数据工厂 ──────────────────────────────────────────────────────


def _make_panel(
    n_dates: int = 60,
    n_symbols: int = 50,
    n_factors: int = 3,
    corr: float = 0.0,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """生成 n_factors 个因子面板; 可选两两相关系数。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n_dates)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]

    common = rng.standard_normal((n_dates, n_symbols)) * np.sqrt(abs(corr))
    noise_scale = np.sqrt(max(1.0 - abs(corr), 1e-3))

    panels: dict[str, pd.DataFrame] = {}
    for k in range(n_factors):
        noise = rng.standard_normal((n_dates, n_symbols)) * noise_scale
        signal = np.sign(corr) * common + noise
        panels[f"f{k + 1}"] = pd.DataFrame(signal, index=dates, columns=symbols)
    return panels


def _cross_section_corr(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """截面相关系数 — 逐日 corr 后取均值。"""
    # stack() 在测试里更直观; melt 会引入额外开销
    pairs = pd.concat([a.stack(), b.stack()], axis=1).dropna()  # noqa: PD013
    if pairs.empty:
        return float("nan")
    daily_corr = pairs.groupby(level=0).corr().iloc[0::2, 1].mean()
    return float(daily_corr)


# ── 输入校验 ──────────────────────────────────────────────────────────


class TestInputValidation:
    def test_empty_panels_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            orthogonalize({})

    def test_unknown_method_raises(self) -> None:
        panels = _make_panel()
        with pytest.raises(ValueError, match="unknown method"):
            orthogonalize(panels, method="bogus")  # type: ignore[arg-type]

    def test_index_mismatch_raises(self) -> None:
        panels = _make_panel()
        tampered = {**panels, "f2": panels["f2"].iloc[:-5]}
        with pytest.raises(ValueError, match="index mismatch"):
            orthogonalize(tampered)


# ── PCA ───────────────────────────────────────────────────────────────


class TestPCA:
    def test_returns_n_orthogonal_panels(self) -> None:
        panels = _make_panel(n_factors=3)
        out = orthogonalize(panels, method="pca")
        assert set(out.keys()) == {"pc_1", "pc_2", "pc_3"}
        for df in out.values():
            assert df.shape == panels["f1"].shape
            assert df.index.equals(panels["f1"].index)

    def test_pca_components_uncorrelated(self) -> None:
        """3 个独立因子 -> PCA 组件截面相关系数应接近 0。"""
        panels = _make_panel(n_factors=3, corr=0.0)
        out = orthogonalize(panels, method="pca")
        c12 = _cross_section_corr(out["pc_1"], out["pc_2"])
        c13 = _cross_section_corr(out["pc_1"], out["pc_3"])
        c23 = _cross_section_corr(out["pc_2"], out["pc_3"])
        assert abs(c12) < 0.1, f"pc_1 vs pc_2 corr={c12}"
        assert abs(c13) < 0.1, f"pc_1 vs pc_3 corr={c13}"
        assert abs(c23) < 0.1, f"pc_2 vs pc_3 corr={c23}"

    def test_pca_uncovers_correlated_factors(self) -> None:
        """3 个高相关因子 (corr=0.8) -> pc_1 应解释大部分方差。"""
        panels = _make_panel(n_factors=3, corr=0.8)
        out = orthogonalize(panels, method="pca")
        sim_pc1 = np.mean(
            [
                abs(_cross_section_corr(out["pc_1"], panels[f]))
                for f in ["f1", "f2", "f3"]
            ]
        )
        sim_pc2 = np.mean(
            [
                abs(_cross_section_corr(out["pc_2"], panels[f]))
                for f in ["f1", "f2", "f3"]
            ]
        )
        assert sim_pc1 > sim_pc2


# ── Gram-Schmidt ──────────────────────────────────────────────────────


class TestGramSchmidt:
    def test_first_factor_preserved(self) -> None:
        """顺序正交化: 第一个因子保持标准化形式不变。"""
        panels = _make_panel(n_factors=2, corr=0.5)
        out = orthogonalize(panels, method="gram_schmidt")
        assert "orth_f1" in out
        assert "orth_f2" in out

        f1_std = (panels["f1"] - panels["f1"].mean(axis=1).values[:, None]) / panels[
            "f1"
        ].std(axis=1).values[:, None]
        # 第一个因子在标准化后应仍约等于它自己 (NaN-safe)
        diff = (out["orth_f1"].fillna(0) - f1_std.fillna(0)).abs().mean().mean()
        assert diff < 0.05, f"first factor drift={diff}"

    def test_second_orthogonal_to_first(self) -> None:
        panels = _make_panel(n_factors=2, corr=0.7)
        out = orthogonalize(panels, method="gram_schmidt")
        corr_after = _cross_section_corr(out["orth_f1"], out["orth_f2"])
        assert abs(corr_after) < 0.1, f"orth_f1 vs orth_f2 corr={corr_after}"

    def test_order_sensitive(self) -> None:
        """换序输入应产生不同结果 (顺序敏感是 GS 的本性)。

        GS(f1, f2).orth_f2 = f2 减投影 -> 与 f2 相关但被修改
        GS(f2, f1).orth_f2 = f2 标准化 -> 与 f2 强相关
        两者应明显不同。
        """
        panels = _make_panel(n_factors=2, corr=0.6)
        out_ab = orthogonalize(panels, method="gram_schmidt")
        out_ba = orthogonalize(
            {"f2": panels["f2"], "f1": panels["f1"]}, method="gram_schmidt"
        )
        # 与原始 f2 的相关性差异
        corr_ab = _cross_section_corr(out_ab["orth_f2"], panels["f2"])
        corr_ba = _cross_section_corr(out_ba["orth_f2"], panels["f2"])
        # 顺序敏感: 同一个"orth_f2" 在 ab/ba 里与原 f2 相关性应不同
        assert abs(corr_ab - corr_ba) > 0.1, (
            f"order not sensitive: corr_ab={corr_ab} corr_ba={corr_ba}"
        )


# ── Cholesky ──────────────────────────────────────────────────────────


class TestCholesky:
    def test_white_covariance_is_identity(self) -> None:
        """白化输出的协方差应逼近单位阵。"""
        panels = _make_panel(n_factors=3, corr=0.5)
        out = orthogonalize(panels, method="cholesky")
        w1 = out["white_f1"].dropna(axis=0, how="all")
        w2 = out["white_f2"].dropna(axis=0, how="all")
        w3 = out["white_f3"].dropna(axis=0, how="all")
        common = w1.columns.intersection(w2.columns).intersection(w3.columns)
        covs = []
        for date in w1.index:
            if (
                date in w2.index
                and date in w3.index
                and not w1.loc[date, common].isna().any()
            ):
                x = np.stack(
                    [
                        w1.loc[date, common].values,
                        w2.loc[date, common].values,
                        w3.loc[date, common].values,
                    ]
                )
                covs.append(np.cov(x))
        avg_cov = np.mean(covs, axis=0)
        np.testing.assert_allclose(np.diag(avg_cov), 1.0, atol=0.1)
        np.testing.assert_allclose(avg_cov - np.diag(np.diag(avg_cov)), 0.0, atol=0.15)

    def test_cholesky_handles_singular(self) -> None:
        """完全共线的因子不应让函数崩溃。"""
        panels = _make_panel(n_factors=2, corr=1.0)
        out = orthogonalize(panels, method="cholesky", min_periods=10)
        assert "white_f1" in out
        assert "white_f2" in out


# ── 通用 ──────────────────────────────────────────────────────────────


class TestCommon:
    def test_min_periods_filters_short_dates(self) -> None:
        panels = _make_panel(n_dates=30, n_symbols=10, n_factors=2)
        out_loose = orthogonalize(panels, min_periods=5)
        out_tight = orthogonalize(panels, min_periods=200)
        # DataFrame.isna().mean() 沿 axis=0 -> 取 .values 才是全局均值
        nan_ratio_loose = float(out_loose["pc_1"].isna().to_numpy().mean())
        nan_ratio_tight = float(out_tight["pc_1"].isna().to_numpy().mean())
        assert nan_ratio_tight > nan_ratio_loose

    def test_nan_in_input_does_not_crash(self) -> None:
        panels = _make_panel()
        panels["f1"].iloc[0, 0:5] = np.nan
        panels["f2"].iloc[1, 3:8] = np.nan
        out = orthogonalize(panels)
        assert out["pc_1"].iloc[0].isna().sum() >= 5
        assert out["pc_2"].iloc[1].isna().sum() >= 5

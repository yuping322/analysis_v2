"""group-aware rolling 计算 — numba 加速版

排序后同一 symbol 的行连续，用 numba 逐组计算 rolling 统计量，
彻底消除 groupby().transform(lambda) 的 Python 函数调用开销。

核心函数接收 numpy 数组，不依赖 pandas。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from numba import njit

    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════
# Numba 内核
# ═══════════════════════════════════════════════════════════════

if _NUMBA_AVAILABLE:

    @njit(cache=True)
    def _group_ids(labels: np.ndarray) -> np.ndarray:
        """将排序后的标签数组转为连续组号。
        假设 labels 已排序，相同值连续出现。
        """
        n = len(labels)
        ids = np.empty(n, dtype=np.int64)
        if n == 0:
            return ids
        ids[0] = 0
        for i in range(1, n):
            ids[i] = ids[i - 1] + (1 if labels[i] != labels[i - 1] else 0)
        return ids

    @njit(cache=True)
    def _rolling_mean(values, gids, ng, w, minp):
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                k = i - g_start + 1
                roll_len = min(k, w)
                left = i - roll_len + 1
                s = 0.0
                cnt = 0
                for j in range(left, i + 1):
                    if not np.isnan(values[j]):
                        s += values[j]
                        cnt += 1
                if cnt >= minp:
                    result[i] = s / cnt
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_std(values, gids, ng, w, minp):
        n = len(values)
        result = np.full(n, np.nan)
        # std 至少需要 2 个有效值 (ddof=1)
        min_effective = max(minp, 2)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                k = i - g_start + 1
                roll_len = min(k, w)
                left = i - roll_len + 1
                vals = np.empty(roll_len)
                cnt = 0
                for j in range(left, i + 1):
                    if not np.isnan(values[j]):
                        vals[cnt] = values[j]
                        cnt += 1
                if cnt >= min_effective:
                    m = 0.0
                    for jj in range(cnt):
                        m += vals[jj]
                    m /= cnt
                    v = 0.0
                    for jj in range(cnt):
                        d = vals[jj] - m
                        v += d * d
                    result[i] = np.sqrt(v / (cnt - 1))
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_sum(values, gids, ng, w, minp):
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                k = i - g_start + 1
                roll_len = min(k, w)
                left = i - roll_len + 1
                s = 0.0
                cnt = 0
                for j in range(left, i + 1):
                    if not np.isnan(values[j]):
                        s += values[j]
                        cnt += 1
                if cnt >= minp:
                    result[i] = s
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_var(values, gids, ng, w, minp):
        n = len(values)
        result = np.full(n, np.nan)
        min_effective = max(minp, 2)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                k = i - g_start + 1
                roll_len = min(k, w)
                left = i - roll_len + 1
                vals = np.empty(roll_len)
                cnt = 0
                for j in range(left, i + 1):
                    if not np.isnan(values[j]):
                        vals[cnt] = values[j]
                        cnt += 1
                if cnt >= min_effective:
                    m = 0.0
                    for jj in range(cnt):
                        m += vals[jj]
                    m /= cnt
                    v = 0.0
                    for jj in range(cnt):
                        d = vals[jj] - m
                        v += d * d
                    result[i] = v / (cnt - 1)
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_skew(values, gids, ng, w, minp):
        n = len(values)
        result = np.full(n, np.nan)
        min_effective = max(minp, 3)  # skew 至少需要 3 个值
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                k = i - g_start + 1
                roll_len = min(k, w)
                left = i - roll_len + 1
                vals = np.empty(roll_len)
                cnt = 0
                for j in range(left, i + 1):
                    if not np.isnan(values[j]):
                        vals[cnt] = values[j]
                        cnt += 1
                if cnt >= min_effective:
                    m = 0.0
                    for jj in range(cnt):
                        m += vals[jj]
                    m /= cnt
                    m2 = 0.0
                    m3 = 0.0
                    for jj in range(cnt):
                        d = vals[jj] - m
                        m2 += d * d
                        m3 += d * d * d
                    if m2 > 1e-30:
                        # Adjusted Fisher-Pearson skewness (pandas default ddof=1)
                        # G1 = n * sqrt(n-1) / (n-2) * S3 / S2^1.5
                        result[i] = (
                            cnt * np.sqrt(cnt - 1) * m3 / ((cnt - 2) * m2 * np.sqrt(m2))
                        )
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_kurt(values, gids, ng, w, minp):
        n = len(values)
        result = np.full(n, np.nan)
        min_effective = max(minp, 4)  # kurtosis 至少需要 4 个值
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                k = i - g_start + 1
                roll_len = min(k, w)
                left = i - roll_len + 1
                vals = np.empty(roll_len)
                cnt = 0
                for j in range(left, i + 1):
                    if not np.isnan(values[j]):
                        vals[cnt] = values[j]
                        cnt += 1
                if cnt >= min_effective:
                    m = 0.0
                    for jj in range(cnt):
                        m += vals[jj]
                    m /= cnt
                    m2 = 0.0
                    m3 = 0.0
                    m4 = 0.0
                    for jj in range(cnt):
                        d = vals[jj] - m
                        m2 += d * d
                        m3 += d * d * d
                        m4 += d * d * d * d
                    var = m2 / (cnt - 1)
                    if var > 1e-15:
                        k_val = m4 * cnt * (cnt + 1) / (cnt - 1) / (cnt - 2) / (
                            cnt - 3
                        ) / (var * var) - 3 * (cnt - 1) * (cnt - 1) / (cnt - 2) / (
                            cnt - 3
                        )
                        result[i] = k_val
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_min(values, gids, ng, w, minp):
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                k = i - g_start + 1
                roll_len = min(k, w)
                left = i - roll_len + 1
                cnt = 0
                mv = np.inf
                for j in range(left, i + 1):
                    if not np.isnan(values[j]):
                        mv = min(mv, values[j])
                        cnt += 1
                if cnt >= minp:
                    result[i] = mv
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_max(values, gids, ng, w, minp):
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                k = i - g_start + 1
                roll_len = min(k, w)
                left = i - roll_len + 1
                cnt = 0
                mv = -np.inf
                for j in range(left, i + 1):
                    if not np.isnan(values[j]):
                        mv = max(mv, values[j])
                        cnt += 1
                if cnt >= minp:
                    result[i] = mv
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_ewm(values, gids, ng, alpha, minp):
        """EWM mean (adjust=False). 即使 minp 不满足也继续计算，最后做 mask。"""
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            count = 0
            prev_ewm = np.nan
            for i in range(g_start, g_end):
                if not np.isnan(values[i]):
                    if np.isnan(prev_ewm):
                        prev_ewm = values[i]
                    else:
                        prev_ewm = values[i] * alpha + prev_ewm * (1 - alpha)
                    count += 1
                # NaN 输入 → prev_ewm 保持
                result[i] = prev_ewm
                if count < minp:
                    result[i] = np.nan
            g_start = g_end
        return result

    @njit(cache=True)
    def _pct_change(values, gids, ng, periods):
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                j = i - periods
                if j >= g_start:
                    prev = values[j]
                    if not np.isnan(prev) and abs(prev) > 1e-15:
                        result[i] = (values[i] - prev) / prev
            g_start = g_end
        return result

    @njit(cache=True)
    def _shift(values, gids, ng, periods):
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                j = i - periods
                if j >= g_start:
                    result[i] = float(values[j])
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_rank(values, gids, ng, w, minp):
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                k = i - g_start + 1
                left = i - (min(k, w)) + 1
                vals = np.empty(w)
                cnt = 0
                for j in range(left, i + 1):
                    if not np.isnan(values[j]):
                        vals[cnt] = values[j]
                        cnt += 1
                if cnt >= minp:
                    cur = values[i]
                    less = 0
                    equal = 0
                    for jj in range(cnt):
                        if vals[jj] < cur:
                            less += 1
                        elif vals[jj] == cur:
                            equal += 1
                    # average rank = less + (equal + 1) / 2
                    rank = less + (equal + 1.0) * 0.5
                    result[i] = rank / cnt
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_dot(values, gids, ng, coeffs, w):
        """rolling dot(coeffs, y[i-w+1:i+1]) within each group.

        Used for PLRC normalization: dot(x_centered, close_window).
        """
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                if i - g_start < w - 1:
                    continue
                dot = 0.0
                for k in range(w):
                    dot += coeffs[k] * values[i - (w - 1) + k]
                result[i] = dot
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_argmax(values, gids, ng, w):
        """Group-aware rolling argmax (0 = most recent, w-1 = oldest)."""
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                if i - g_start < w - 1:
                    continue
                left = i - w + 1
                max_idx = 0
                max_val = values[left]
                for j in range(left + 1, i + 1):
                    if not np.isnan(values[j]) and (
                        np.isnan(max_val) or values[j] > max_val
                    ):
                        max_val = values[j]
                        max_idx = j - left
                if not np.isnan(max_val):
                    result[i] = float(w - 1 - max_idx)
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_argmin(values, gids, ng, w):
        """Group-aware rolling argmin (0 = most recent, w-1 = oldest)."""
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                if i - g_start < w - 1:
                    continue
                left = i - w + 1
                min_idx = 0
                min_val = values[left]
                for j in range(left + 1, i + 1):
                    if not np.isnan(values[j]) and (
                        np.isnan(min_val) or values[j] < min_val
                    ):
                        min_val = values[j]
                        min_idx = j - left
                if not np.isnan(min_val):
                    result[i] = float(w - 1 - min_idx)
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_slope(values, gids, ng, w, minp):
        """Group-aware rolling slope (linear regression via least squares)."""
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            x_vals = np.arange(w, dtype=np.float64)
            x_mean = (w - 1) / 2.0
            x_var = (w * w - 1) / 12.0
            for i in range(g_start, g_end):
                if i - g_start < w - 1:
                    continue
                left = i - w + 1
                cnt = 0
                s_xy = 0.0
                for j in range(left, i + 1):
                    if not np.isnan(values[j]):
                        s_xy += (x_vals[j - left] - x_mean) * values[j]
                        cnt += 1
                if cnt >= minp and x_var > 0:
                    result[i] = s_xy / (w * x_var)
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_rsi(values, gids, ng, w, minp):
        """Group-aware RSI. Matches pandas: diff → clip → rolling_mean."""
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                if i - g_start < 1:
                    continue
                left = max(g_start + 1, i - w + 1)
                gain_sum = 0.0
                loss_sum = 0.0
                cnt = 0
                for j in range(left, i + 1):
                    d = values[j] - values[j - 1]
                    if not np.isnan(d):
                        if d > 0:
                            gain_sum += d
                        elif d < 0:
                            loss_sum -= d
                        cnt += 1
                if cnt >= minp:
                    avg_gain = gain_sum / cnt
                    avg_loss = loss_sum / cnt
                    if avg_loss == 0:
                        rs = 1e10 if avg_gain > 0 else 1.0
                    else:
                        rs = avg_gain / avg_loss
                    result[i] = 100.0 - 100.0 / (1.0 + rs)
                    if result[i] < 0:
                        result[i] = 0.0
                    elif result[i] > 100:
                        result[i] = 100.0
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_macd(values, gids, ng, w, minp):
        """MACD = ewm(span=w//2) - ewm(span=w), computed in one pass."""
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            fast_span = max(w // 2, 1)
            alpha_fast = 2.0 / (fast_span + 1)
            alpha_slow = 2.0 / (w + 1)
            ema_fast = np.nan
            ema_slow = np.nan
            cnt = 0
            for i in range(g_start, g_end):
                if not np.isnan(values[i]):
                    if np.isnan(ema_fast):
                        ema_fast = values[i]
                        ema_slow = values[i]
                    else:
                        ema_fast = values[i] * alpha_fast + ema_fast * (1 - alpha_fast)
                        ema_slow = values[i] * alpha_slow + ema_slow * (1 - alpha_slow)
                    cnt += 1
                result[i] = ema_fast - ema_slow
                if cnt < minp:
                    result[i] = np.nan
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_median(values, gids, ng, w, minp):
        """Group-aware rolling median (insertion sort per window)."""
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            buf = np.empty(w)
            for i in range(g_start, g_end):
                k = i - g_start + 1
                roll_len = min(k, w)
                left = i - roll_len + 1
                cnt = 0
                for j in range(left, i + 1):
                    if not np.isnan(values[j]):
                        buf[cnt] = values[j]
                        cnt += 1
                if cnt >= minp:
                    for jj in range(cnt - 1):
                        for kk in range(jj + 1, cnt):
                            if buf[jj] > buf[kk]:
                                tmp = buf[jj]
                                buf[jj] = buf[kk]
                                buf[kk] = tmp
                    if cnt % 2 == 1:
                        result[i] = buf[cnt // 2]
                    else:
                        result[i] = (buf[cnt // 2 - 1] + buf[cnt // 2]) / 2.0
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_quantile(values, gids, ng, w, q):
        """Per-group rolling quantile (linear interpolation, matches numpy)."""
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            buf = np.empty(w)
            for i in range(g_start, g_end):
                k = i - g_start + 1
                roll_len = min(k, w)
                left = i - roll_len + 1
                cnt = 0
                for j in range(left, i + 1):
                    if not np.isnan(values[j]):
                        buf[cnt] = values[j]
                        cnt += 1
                if cnt > 0:
                    for jj in range(cnt - 1):
                        for kk in range(jj + 1, cnt):
                            if buf[jj] > buf[kk]:
                                tmp = buf[jj]
                                buf[jj] = buf[kk]
                                buf[kk] = tmp
                    pos = q * (cnt - 1)
                    idx = int(pos)
                    frac = pos - idx
                    if idx + 1 < cnt:
                        result[i] = buf[idx] + frac * (buf[idx + 1] - buf[idx])
                    else:
                        result[i] = buf[idx]
            g_start = g_end
        return result

    # ── 5 个新增 numba 内核 (2026-05) ──

    @njit(cache=True)
    def _rolling_corr(a, b, gids, ng, w, minp):
        """Group-aware rolling Pearson correlation between a and b."""
        n = len(a)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                if i - g_start < w - 1:
                    continue
                left = i - w + 1
                cnt = 0
                s_a = 0.0
                s_b = 0.0
                s_aa = 0.0
                s_bb = 0.0
                s_ab = 0.0
                for j in range(left, i + 1):
                    if not np.isnan(a[j]) and not np.isnan(b[j]):
                        s_a += a[j]
                        s_b += b[j]
                        s_aa += a[j] * a[j]
                        s_bb += b[j] * b[j]
                        s_ab += a[j] * b[j]
                        cnt += 1
                if cnt >= minp:
                    mean_a = s_a / cnt
                    mean_b = s_b / cnt
                    var_a = s_aa / cnt - mean_a * mean_a
                    var_b = s_bb / cnt - mean_b * mean_b
                    denom = np.sqrt(var_a * var_b)
                    if denom > 1e-12:
                        result[i] = (s_ab / cnt - mean_a * mean_b) / denom
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_cov(a, b, gids, ng, w, minp):
        """Group-aware rolling sample covariance (ddof=1, matches pandas)."""
        n = len(a)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                if i - g_start < w - 1:
                    continue
                left = i - w + 1
                cnt = 0
                s_a = 0.0
                s_b = 0.0
                s_ab = 0.0
                for j in range(left, i + 1):
                    if not np.isnan(a[j]) and not np.isnan(b[j]):
                        s_a += a[j]
                        s_b += b[j]
                        s_ab += a[j] * b[j]
                        cnt += 1
                if cnt >= minp and cnt > 1:
                    pop_cov = s_ab / cnt - (s_a / cnt) * (s_b / cnt)
                    result[i] = pop_cov * cnt / (cnt - 1)
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_decay_linear(values, gids, ng, w):
        """Linear decay weighted sum: weights = [w, w-1, ..., 1] / sum(1..w)."""
        n = len(values)
        result = np.full(n, np.nan)
        weight_sum = w * (w + 1) / 2.0
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                if i - g_start < w - 1:
                    continue
                left = i - w + 1
                s = 0.0
                cnt = 0
                for j in range(left, i + 1):
                    if not np.isnan(values[j]):
                        s += values[j] * (w - (j - left))
                        cnt += 1
                result[i] = s / weight_sum if cnt > 0 else np.nan
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_prod(values, gids, ng, w, minp):
        """Group-aware rolling product (multiply)."""
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                if i - g_start < w - 1:
                    continue
                left = i - w + 1
                cnt = 0
                prod = 1.0
                for j in range(left, i + 1):
                    if not np.isnan(values[j]):
                        prod *= values[j]
                        cnt += 1
                if cnt >= minp:
                    result[i] = prod
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_ols_resid(y, X, gids, ng, w, minp):
        """Rolling OLS residual: y ~ alpha + beta*X, returns y - (alpha + beta*X[i])."""
        n = len(y)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                if i - g_start < w - 1:
                    continue
                left = i - w + 1
                cnt = 0
                s_y = 0.0
                s_X = 0.0
                s_yy = 0.0
                s_XX = 0.0
                s_yX = 0.0
                for j in range(left, i + 1):
                    if not np.isnan(y[j]) and not np.isnan(X[j]):
                        s_y += y[j]
                        s_X += X[j]
                        s_yy += y[j] * y[j]
                        s_XX += X[j] * X[j]
                        s_yX += y[j] * X[j]
                        cnt += 1
                if cnt >= minp:
                    mean_y = s_y / cnt
                    mean_X = s_X / cnt
                    var_X = s_XX / cnt - mean_X * mean_X
                    if var_X > 1e-12:
                        beta = (s_yX / cnt - mean_y * mean_X) / var_X
                        alpha = mean_y - beta * mean_X
                        result[i] = y[i] - (alpha + beta * X[i])
            g_start = g_end
        return result

else:
    # fallback — 无 numba 时用纯 pandas (慢路径)
    def _group_ids(labels):
        labels = np.asarray(labels)
        if len(labels) == 0:
            return np.zeros(0, dtype=np.int64)
        cats, _ = pd.factorize(labels, sort=True)
        cats = cats.astype(np.int64)
        gids = np.zeros(len(cats), dtype=np.int64)
        if len(cats) > 1:
            gids[1:] = (cats[1:] != cats[:-1]).astype(np.int64)
        return np.cumsum(gids)


# ═══════════════════════════════════════════════════════════════
# 公共 API
# ═══════════════════════════════════════════════════════════════


def _get_group_ids(group_labels) -> tuple[np.ndarray, int]:
    """将 group labels 转为连续组号。

    Args:
        group_labels: 标签数组 (pd.Series 或 numpy array)

    Returns:
        (group_ids, n_groups): 每个位置所属的组号, 组数
    """
    labels = np.asarray(group_labels)
    cats, _ = pd.factorize(labels, sort=True)
    cats = cats.astype(np.int64)
    gids = _group_ids(cats)
    ng = int(gids[-1]) + 1 if len(gids) > 0 else 0
    return gids, ng


def _to_float64(v):
    if isinstance(v, pd.Series):
        v = v.values
    arr = np.asarray(v, dtype=np.float64)
    # Fortran (column-major) order matches panel data layout
    if arr.ndim > 1:
        arr = arr.ravel("F")
    return arr


if _NUMBA_AVAILABLE:

    def rolling_mean(values, group_labels, window, min_periods=1) -> pd.Series:
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_mean(v, g, ng, window, min_periods),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_std(values, group_labels, window, min_periods=2) -> pd.Series:
        v = _to_float64(values)
        if v.ndim > 1:
            v = v.ravel()
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_std(v, g, ng, window, min_periods),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_sum(values, group_labels, window, min_periods=1) -> pd.Series:
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_sum(v, g, ng, window, min_periods),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_var(values, group_labels, window, min_periods=2) -> pd.Series:
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_var(v, g, ng, window, min_periods),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_skew(values, group_labels, window, min_periods=5) -> pd.Series:
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_skew(v, g, ng, window, min_periods),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_kurt(values, group_labels, window, min_periods=5) -> pd.Series:
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_kurt(v, g, ng, window, min_periods),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_min(values, group_labels, window, min_periods=1) -> pd.Series:
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_min(v, g, ng, window, min_periods),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_max(values, group_labels, window, min_periods=1) -> pd.Series:
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_max(v, g, ng, window, min_periods),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_ewm(values, group_labels, span, min_periods=1) -> pd.Series:
        v = _to_float64(values)
        # 无 NaN 时用 numba; 有 NaN 时 fallback 到 pandas (NaN 处理复杂)
        if _NUMBA_AVAILABLE:
            alpha = 2.0 / (span + 1)
            g, ng = _get_group_ids(group_labels)
            return pd.Series(
                _rolling_ewm(v, g, ng, alpha, min_periods),
                index=values.index if isinstance(values, pd.Series) else None,
            )
        # fallback
        df = pd.DataFrame({"_v": v, "_g": np.asarray(group_labels)})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.ewm(span=span, adjust=False, min_periods=min_periods).mean()
        )

    def pct_change(values, group_labels, periods=1) -> pd.Series:
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _pct_change(v, g, ng, periods),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def shift(values, group_labels, periods=1) -> pd.Series:
        v = _to_float64(values)
        v = np.ascontiguousarray(v)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _shift(v, g, ng, periods),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_rank(values, group_labels, window, min_periods=1) -> pd.Series:
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_rank(v, g, ng, window, min_periods),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_dot(values, group_labels, coeffs, window) -> pd.Series:
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        coeffs_arr = np.asarray(coeffs, dtype=np.float64)
        return pd.Series(
            _rolling_dot(v, g, ng, coeffs_arr, window),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_argmax(values, group_labels, window) -> pd.Series:
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_argmax(v, g, ng, window),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_argmin(values, group_labels, window) -> pd.Series:
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_argmin(v, g, ng, window),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_slope(values, group_labels, window, min_periods=1) -> pd.Series:
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_slope(v, g, ng, window, min_periods),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_rsi(values, group_labels, window, min_periods=None) -> pd.Series:
        if min_periods is None:
            min_periods = max(1, window // 2)
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_rsi(v, g, ng, window, min_periods),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_macd(values, group_labels, window, min_periods=None) -> pd.Series:
        if min_periods is None:
            min_periods = 1
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_macd(v, g, ng, window, min_periods),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_median(values, group_labels, window, min_periods=None) -> pd.Series:
        if min_periods is None:
            min_periods = max(1, window // 2)
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_median(v, g, ng, window, min_periods),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_quantile(values, group_labels, window, q) -> pd.Series:
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_quantile(v, g, ng, window, q),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_corr(a, b, group_labels, window, min_periods=1) -> pd.Series:
        arr_a = _to_float64(a)
        arr_b = _to_float64(b)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_corr(arr_a, arr_b, g, ng, window, min_periods),
            index=a.index if isinstance(a, pd.Series) else None,
        )

    def rolling_cov(a, b, group_labels, window, min_periods=1) -> pd.Series:
        arr_a = _to_float64(a)
        arr_b = _to_float64(b)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_cov(arr_a, arr_b, g, ng, window, min_periods),
            index=a.index if isinstance(a, pd.Series) else None,
        )

    def rolling_decay_linear(values, group_labels, window) -> pd.Series:
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_decay_linear(v, g, ng, window),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_prod(values, group_labels, window, min_periods=1) -> pd.Series:
        v = _to_float64(values)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_prod(v, g, ng, window, min_periods),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_ols_resid(y, X, group_labels, window, min_periods=1) -> pd.Series:
        arr_y = _to_float64(y)
        arr_X = _to_float64(X)
        g, ng = _get_group_ids(group_labels)
        return pd.Series(
            _rolling_ols_resid(arr_y, arr_X, g, ng, window, min_periods),
            index=y.index if isinstance(y, pd.Series) else None,
        )

else:
    # ── Fallback: pure pandas (slow, but functional) ──

    def _pandas_fallback(func_groupby, **kwargs):
        """Wrap a pandas groupby operation as fallback."""

        def decorator(values, group_labels, *args, **kwargs_inner):
            df = pd.DataFrame({"_v": values, "_g": group_labels})
            _w = kwargs_inner.get("window", 20)
            _m = kwargs_inner.get("min_periods", 1)
            result = df.groupby("_g")["_v"].transform(
                lambda x, w=_w, m=_m: getattr(
                    x.rolling(w, min_periods=m), func_groupby
                )()
            )
            return pd.Series(
                result.values,
                index=values.index if isinstance(values, pd.Series) else None,
            )

        return decorator

    def rolling_mean(values, group_labels, window, min_periods=1) -> pd.Series:
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.rolling(window, min_periods=min_periods).mean()
        )

    def rolling_std(values, group_labels, window, min_periods=2) -> pd.Series:
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.rolling(window, min_periods=min_periods).std()
        )

    def rolling_sum(values, group_labels, window, min_periods=1) -> pd.Series:
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.rolling(window, min_periods=min_periods).sum()
        )

    def rolling_ewm(values, group_labels, span, min_periods=1) -> pd.Series:
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.ewm(span=span, adjust=False, min_periods=min_periods).mean()
        )

    def pct_change(values, group_labels, periods=1) -> pd.Series:
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.pct_change(periods=periods, fill_method=None)
        )

    def shift(values, group_labels, periods=1) -> pd.Series:
        v = _to_float64(values)
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(lambda x: x.shift(periods))

    def rolling_var(values, group_labels, window, min_periods=2) -> pd.Series:
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.rolling(window, min_periods=min_periods).var()
        )

    def rolling_skew(values, group_labels, window, min_periods=5) -> pd.Series:
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.rolling(window, min_periods=min_periods).skew()
        )

    def rolling_kurt(values, group_labels, window, min_periods=5) -> pd.Series:
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.rolling(window, min_periods=min_periods).kurt()
        )

    def rolling_min(values, group_labels, window, min_periods=1) -> pd.Series:
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.rolling(window, min_periods=min_periods).min()
        )

    def rolling_max(values, group_labels, window, min_periods=1) -> pd.Series:
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.rolling(window, min_periods=min_periods).max()
        )

    def rolling_rank(values, group_labels, window, min_periods=1) -> pd.Series:
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.rolling(window, min_periods=min_periods).rank(pct=True)
        )

    def rolling_dot(values, group_labels, coeffs, window) -> pd.Series:
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        coeffs_arr = np.asarray(coeffs, dtype=np.float64)
        df = pd.DataFrame({"_v": v, "_g": g})
        result = df.groupby("_g")["_v"].transform(
            lambda x, c=coeffs_arr, w=window: x.rolling(w, min_periods=w).apply(
                lambda y: np.dot(c, y[::-1]), raw=True
            )
        )
        return pd.Series(
            result.values,
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def rolling_argmax(values, group_labels, window) -> pd.Series:
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})

        def _argmax_series(x, w=window):
            return x.rolling(w, min_periods=w).apply(
                lambda y: (
                    float(w - 1 - np.argmax(y)) if np.all(np.isfinite(y)) else np.nan
                ),
                raw=True,
            )

        return df.groupby("_g")["_v"].transform(_argmax_series)

    def rolling_argmin(values, group_labels, window) -> pd.Series:
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})

        def _argmin_series(x, w=window):
            return x.rolling(w, min_periods=w).apply(
                lambda y: (
                    float(w - 1 - np.argmin(y)) if np.all(np.isfinite(y)) else np.nan
                ),
                raw=True,
            )

        return df.groupby("_g")["_v"].transform(_argmin_series)

    def rolling_slope(values, group_labels, window, min_periods=1) -> pd.Series:
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})

        def _slope_series(x, w=window, mp=min_periods):
            return x.rolling(w, min_periods=mp).apply(
                lambda y: np.polyfit(range(len(y)), y, 1)[0] if len(y) >= 2 else np.nan,
                raw=True,
            )

        return df.groupby("_g")["_v"].transform(_slope_series)

    def _rsi_series(x, w, mp):
        d = x.diff()
        gain = d.clip(lower=0).rolling(w, min_periods=mp).mean()
        loss = (-d.clip(upper=0)).rolling(w, min_periods=mp).mean()
        rs = np.where(loss == 0, np.where(gain == 0, 1.0, np.inf), gain / loss)
        rsi = 100.0 - 100.0 / (1.0 + rs)
        return rsi.clip(0, 100)

    def rolling_rsi(values, group_labels, window, min_periods=None) -> pd.Series:
        if min_periods is None:
            min_periods = max(1, window // 2)
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(
            lambda x, w=window, mp=min_periods: _rsi_series(x, w, mp)
        )

    def rolling_macd(values, group_labels, window, min_periods=None) -> pd.Series:
        if min_periods is None:
            min_periods = 1
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})

        def _macd_series(x, w=window, mp=min_periods):
            fast_span = w // 2
            f = x.ewm(span=fast_span, adjust=False, min_periods=mp).mean()
            s = x.ewm(span=w, adjust=False, min_periods=mp).mean()
            return f - s

        return df.groupby("_g")["_v"].transform(_macd_series)

    def rolling_median(values, group_labels, window, min_periods=None) -> pd.Series:
        if min_periods is None:
            min_periods = max(1, window // 2)
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.rolling(window, min_periods=min_periods).median()
        )

    def rolling_quantile(values, group_labels, window, q) -> pd.Series:
        v = np.asarray(values, dtype=float)
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.rolling(window, min_periods=1).quantile(q)
        )

    def rolling_corr(a, b, group_labels, window, min_periods=1) -> pd.Series:
        arr_a = np.asarray(a, dtype=float)
        arr_b = np.asarray(b, dtype=float)
        g = np.asarray(group_labels).ravel()
        out = np.full(len(arr_a), np.nan, dtype=float)
        df = pd.DataFrame({"_a": arr_a, "_b": arr_b, "_g": g})
        for _, grp in df.groupby("_g"):
            idx = grp.index
            out[idx] = (
                grp["_a"].rolling(window, min_periods=min_periods).corr(grp["_b"])
            )
        return pd.Series(out, index=a.index if isinstance(a, pd.Series) else None)

    def rolling_cov(a, b, group_labels, window, min_periods=1) -> pd.Series:
        arr_a = np.asarray(a, dtype=float)
        arr_b = np.asarray(b, dtype=float)
        g = np.asarray(group_labels).ravel()
        out = np.full(len(arr_a), np.nan, dtype=float)
        df = pd.DataFrame({"_a": arr_a, "_b": arr_b, "_g": g})
        for _, grp in df.groupby("_g"):
            idx = grp.index
            out[idx] = grp["_a"].rolling(window, min_periods=min_periods).cov(grp["_b"])
        return pd.Series(out, index=a.index if isinstance(a, pd.Series) else None)

    def rolling_decay_linear(values, group_labels, window) -> pd.Series:
        v = np.asarray(values, dtype=float)
        g = np.asarray(group_labels).ravel()
        weights = np.arange(window, 0, -1, dtype=float)
        ws = weights.sum()
        df = pd.DataFrame({"_v": v, "_g": g})

        def _decay(x, w=window, wt=weights, wsum=ws):
            return x.rolling(w, min_periods=w).apply(
                lambda y: np.dot(y, wt) / wsum if np.all(np.isfinite(y)) else np.nan,
                raw=True,
            )

        return df.groupby("_g")["_v"].transform(_decay)

    def rolling_prod(values, group_labels, window, min_periods=1) -> pd.Series:
        v = np.asarray(values, dtype=float)
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.rolling(window, min_periods=min_periods).apply(
                np.prod, raw=True
            )
        )

    def rolling_ols_resid(y, X, group_labels, window, min_periods=1) -> pd.Series:
        arr_y = np.asarray(y, dtype=float)
        arr_X = np.asarray(X, dtype=float)
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_y": arr_y, "_X": arr_X, "_g": g})

        def _ols_resid(x, w=window, mp=min_periods):
            yv = x["_y"].values
            Xv = x["_X"].values
            resid = np.full(len(yv), np.nan)
            for i in range(len(yv)):
                if i < w - 1:
                    continue
                left = i - w + 1
                yw = yv[left : i + 1]
                Xw = Xv[left : i + 1]
                valid = ~(np.isnan(yw) | np.isnan(Xw))
                if valid.sum() < mp:
                    continue
                yw = yw[valid]
                Xw = Xw[valid]
                A = np.vstack([Xw, np.ones(len(Xw))]).T
                coeff, *_ = np.linalg.lstsq(A, yw, rcond=None)
                beta, alpha = coeff[0], coeff[1]
                resid[i] = yv[i] - (alpha + beta * Xv[i])
            return pd.Series(resid, index=x.index)

        result = df.groupby("_g").apply(_ols_resid)
        return pd.Series(
            result.values,
            index=y.index if isinstance(y, pd.Series) else None,
        )


# ═══════════════════════════════════════════════════════════════
# 额外：指定 alpha 的 ewm（用于 ATR raw）
# ═══════════════════════════════════════════════════════════════

if _NUMBA_AVAILABLE:

    @njit(cache=True)
    def _rolling_ewm_alpha(values, gids, ng, alpha, minp):
        """EWM with arbitrary alpha (not span-based)."""
        n = len(values)
        result = np.full(n, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            count = 0
            prev_ewm = np.nan
            for i in range(g_start, g_end):
                if not np.isnan(values[i]):
                    if np.isnan(prev_ewm):
                        prev_ewm = values[i]
                    else:
                        prev_ewm = values[i] * alpha + prev_ewm * (1 - alpha)
                    count += 1
                result[i] = prev_ewm
                if count < minp:
                    result[i] = np.nan
            g_start = g_end
        return result

    def rolling_ewm_alpha(values, group_labels, alpha, min_periods=1) -> pd.Series:
        v = _to_float64(values)
        if _NUMBA_AVAILABLE:
            g, ng = _get_group_ids(group_labels)
            idx = values.index if isinstance(values, pd.Series) else None
            return pd.Series(
                _rolling_ewm_alpha(v, g, ng, alpha, min_periods), index=idx
            )
        df = pd.DataFrame({"_v": v, "_g": np.asarray(group_labels)})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.ewm(alpha=alpha, adjust=False, min_periods=min_periods).mean()
        )

else:

    def rolling_ewm_alpha(values, group_labels, alpha, min_periods=1) -> pd.Series:
        v = np.asarray(values).ravel()
        g = np.asarray(group_labels).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        return df.groupby("_g")["_v"].transform(
            lambda x: x.ewm(alpha=alpha, adjust=False, min_periods=min_periods).mean()
        )


# ═══════════════════════════════════════════════════════════════
# 新增 4 个 numba kernel 函数 (2026-05)
# ═══════════════════════════════════════════════════════════════

if _NUMBA_AVAILABLE:

    @njit(cache=True)
    def _decumulate_quarterly(values, gids, ng, report_months, fill_na=np.nan):
        """去累计：把季报累计值（YTD）转成单季度值。

        values/report_months 是已经按 daily_ref 广播过的日频数组（同一份
        报告在公告日到下一份报告公告日之间的每个交易日都重复出现），不是
        一行一期的原始报表。所以判定"新的一期"必须看 report_months 是否
        相对上一行发生变化，不能假设每一行都是新的一期——否则对同一期内
        forward-fill 出来的重复行会逐行错误地做 "本行 - 上一行"（几乎总是
        0，因为两行数值相同），只有真正跨越公告边界的那一行才会算出正确的
        单季度增量，其余广播出来的行全部错误。
        """
        n = len(values)
        if n == 0 or values.ndim > 1:
            return np.empty(0, dtype=np.float64)
        result = np.full(n, fill_na)
        g_start = 0
        for g in range(ng):
            g_end = n if g == ng - 1 else g_start + 1
            while g_end < n and gids[g_end] == g:
                g_end += 1
            prev_period_raw = np.nan  # 上一个已结束报告期的原始（累计）值
            prev_rm = np.nan  # 上一个已见过的 report_months，用于探测期边界
            cur_decum = fill_na  # 当前报告期的去累计值，广播给该期内所有行
            for i in range(g_start, g_end):
                rm = report_months[i]
                if np.isnan(values[i]) or np.isnan(rm):
                    continue
                if rm != prev_rm:
                    # 跨入新的报告期（第一次在这一期出现的行）
                    if rm == 3:
                        cur_decum = values[i]
                    elif not np.isnan(prev_period_raw):
                        cur_decum = values[i] - prev_period_raw
                    else:
                        cur_decum = fill_na
                    prev_period_raw = values[i]
                    prev_rm = rm
                result[i] = cur_decum
            g_start = g_end
        return result

    @njit(cache=True)
    def _shift_n_periods_kernel(values, gids, ng, report_months, n):
        """按报告期（而非按行/按天）shift n 期。

        values 是已经按报告期 forward-fill 广播到日频的数组（同一期内所有行
        取值相同）。跟 _shift_n_kernel 的区别：那个按行数 shift，对日频广播
        数组来说等于 shift 几个交易日，不是 shift 几个报告期——这里先在每个
        symbol 组内收集每期第一次出现的行号和取值，再按"当前行属于第几期"
        回填第 (当前期 - n) 期的值。
        """
        n_vals = len(values)
        result = np.full(n_vals, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n_vals if g == ng - 1 else g_start + 1
            while g_end < n_vals and gids[g_end] == g:
                g_end += 1
            span = g_end - g_start
            period_val = np.empty(span, dtype=np.float64)
            n_periods = 0
            prev_rm = np.nan
            for i in range(g_start, g_end):
                rm = report_months[i]
                if np.isnan(values[i]) or np.isnan(rm):
                    continue
                if rm != prev_rm:
                    period_val[n_periods] = values[i]
                    n_periods += 1
                    prev_rm = rm
            cur_period = -1
            seen_rm = np.nan
            for i in range(g_start, g_end):
                rm = report_months[i]
                if np.isnan(values[i]) or np.isnan(rm):
                    continue
                if rm != seen_rm:
                    cur_period += 1
                    seen_rm = rm
                j = cur_period - n
                if j >= 0:
                    result[i] = period_val[j]
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_sum_n_periods_kernel(values, gids, ng, report_months, n, minp):
        """按报告期（而非按行/按天）滚动求和最近 n 期，用于 TTM。"""
        n_vals = len(values)
        result = np.full(n_vals, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n_vals if g == ng - 1 else g_start + 1
            while g_end < n_vals and gids[g_end] == g:
                g_end += 1
            span = g_end - g_start
            period_val = np.empty(span, dtype=np.float64)
            n_periods = 0
            prev_rm = np.nan
            for i in range(g_start, g_end):
                rm = report_months[i]
                if np.isnan(values[i]) or np.isnan(rm):
                    continue
                if rm != prev_rm:
                    period_val[n_periods] = values[i]
                    n_periods += 1
                    prev_rm = rm
            cur_period = -1
            seen_rm = np.nan
            for i in range(g_start, g_end):
                rm = report_months[i]
                if np.isnan(values[i]) or np.isnan(rm):
                    continue
                if rm != seen_rm:
                    cur_period += 1
                    seen_rm = rm
                left = cur_period - n + 1
                if left < 0:
                    continue
                s = 0.0
                cnt = 0
                for k in range(left, cur_period + 1):
                    if not np.isnan(period_val[k]):
                        s += period_val[k]
                        cnt += 1
                if cnt >= minp:
                    result[i] = s
            g_start = g_end
        return result

    @njit(cache=True)
    def _rolling_sum_n_kernel(values, gids, ng, n, minp):
        n_vals = len(values)
        result = np.full(n_vals, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n_vals if g == ng - 1 else g_start + 1
            while g_end < n_vals and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                if i - g_start < n - 1:
                    continue
                left = i - n + 1
                s = 0.0
                cnt = 0
                for j in range(left, i + 1):
                    if not np.isnan(values[j]):
                        s += values[j]
                        cnt += 1
                if cnt >= minp:
                    result[i] = s
            g_start = g_end
        return result

    @njit(cache=True)
    def _shift_n_kernel(values, gids, ng, n):
        n_vals = len(values)
        result = np.full(n_vals, np.nan)
        g_start = 0
        for g in range(ng):
            g_end = n_vals if g == ng - 1 else g_start + 1
            while g_end < n_vals and gids[g_end] == g:
                g_end += 1
            for i in range(g_start, g_end):
                j = i - n
                if j >= g_start:
                    result[i] = float(values[j])
            g_start = g_end
        return result

    @njit(cache=True)
    def _group_ratio_change(v1, v2):
        n = len(v1)
        result = np.empty(n, dtype=np.float64)
        for i in range(n):
            denom = abs(v2[i])
            if denom == 0.0:
                result[i] = np.nan
            else:
                result[i] = (v1[i] - v2[i]) / denom
        return result

    def group_rolling_sum_n(values, gids, ng, n_periods, minp) -> pd.Series:
        v = _to_float64(values)
        return pd.Series(
            _rolling_sum_n_kernel(v, gids, ng, n_periods, minp),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def group_shift_n(values, gids, ng, n) -> pd.Series:
        v = _to_float64(values)
        if v.ndim == 2 and v.shape[1] == 1:
            v = v.ravel()
        v = np.ascontiguousarray(v)
        return pd.Series(
            _shift_n_kernel(v, gids, ng, n),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def group_shift_n_periods(values, gids, ng, report_months, n) -> pd.Series:
        """按报告期 shift n 期（不是按行/按天）。见 _shift_n_periods_kernel。"""
        v = _to_float64(values)
        if v.ndim == 2 and v.shape[1] == 1:
            v = v.ravel()
        v = np.ascontiguousarray(v)
        rm = np.ascontiguousarray(_to_float64(report_months))
        return pd.Series(
            _shift_n_periods_kernel(v, gids, ng, rm, n),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def group_rolling_sum_n_periods(
        values, gids, ng, report_months, n_periods, minp
    ) -> pd.Series:
        """按报告期滚动求和最近 n_periods 期（不是按行/按天）。用于 TTM。"""
        v = _to_float64(values)
        if v.ndim == 2 and v.shape[1] == 1:
            v = v.ravel()
        v = np.ascontiguousarray(v)
        rm = np.ascontiguousarray(_to_float64(report_months))
        return pd.Series(
            _rolling_sum_n_periods_kernel(v, gids, ng, rm, n_periods, minp),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def group_ratio_change(v1, v2) -> pd.Series:
        a1 = _to_float64(v1)
        a2 = _to_float64(v2)
        return pd.Series(
            _group_ratio_change(a1, a2),
            index=v1.index if isinstance(v1, pd.Series) else None,
        )

else:

    def _period_id_within_group(rm: np.ndarray, g: np.ndarray) -> np.ndarray:
        """每行分配一个报告期序号（0-based，同组内单调递增）。

        values/report_months 是按 daily_ref 广播到日频的数组，同一份报告
        在公告日到下一份报告公告日之间会重复出现在每个交易日——所以"新的
        一期"要看 report_months 相对上一行是否变化，不能假设每一行都是
        新的一期。缺 report_months（NaN，还没有任何报告可用）的行标 -1。
        """
        df = pd.DataFrame({"g": g, "rm": rm})
        valid = ~pd.isna(df["rm"])
        changed = (df["rm"] != df["rm"].shift(1)) | (df["g"] != df["g"].shift(1))
        new_period = changed & valid
        pid = new_period.groupby(df["g"]).cumsum() - 1
        pid = pid.where(valid, -1).astype(int)
        return pid.to_numpy()

    def _decumulate_quarterly_pandas(values, gids, _ng, report_months, fill_na=np.nan):
        """Pandas fallback for quarterly decumulation（按报告期边界，不是按行）。"""
        arr = np.asarray(values)
        if len(arr) == 0 or arr.ndim > 1:
            return np.empty(0, dtype=np.float64)
        rm = np.asarray(report_months)
        g = np.asarray(gids)
        df = pd.DataFrame({"_v": arr, "_g": g, "_rm": rm})

        def _decum_group(grp):
            v = grp["_v"].values
            m = grp["_rm"].values
            result = np.full_like(v, fill_na, dtype=np.float64)
            prev_period_raw = np.nan
            prev_rm = np.nan
            cur_decum = fill_na
            for i in range(len(v)):
                if np.isnan(v[i]) or np.isnan(m[i]):
                    continue
                if m[i] != prev_rm:
                    if m[i] == 3:
                        cur_decum = v[i]
                    elif not np.isnan(prev_period_raw):
                        cur_decum = v[i] - prev_period_raw
                    else:
                        cur_decum = fill_na
                    prev_period_raw = v[i]
                    prev_rm = m[i]
                result[i] = cur_decum
            return pd.Series(result, index=grp.index)

        result = df.groupby("_g", sort=False)[["_v", "_rm"]].apply(_decum_group)
        return result.values

    def _decumulate_quarterly(values, gids, ng, report_months, fill_na=np.nan):
        return _decumulate_quarterly_pandas(values, gids, ng, report_months, fill_na)

    def group_rolling_sum_n(values, gids, _ng, n_periods, minp) -> pd.Series:
        v = _to_float64(values)
        g = np.asarray(gids).ravel()
        df = pd.DataFrame({"_v": v, "_g": g})
        result = df.groupby("_g", sort=False)["_v"].transform(
            lambda x: x.rolling(window=n_periods, min_periods=minp).sum()
        )
        return pd.Series(
            result.values,
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def group_shift_n_periods(values, gids, ng, report_months, n) -> pd.Series:
        """按报告期 shift n 期（不是按行/按天）。见 _period_id_within_group。"""
        v = _to_float64(values).ravel()
        g = np.asarray(gids).ravel()
        rm = np.asarray(report_months).ravel()
        pid = _period_id_within_group(rm, g)
        df = pd.DataFrame({"_v": v, "_g": g, "_pid": pid}).reset_index(drop=True)
        valid = df["_pid"] >= 0
        if not valid.any():
            return pd.Series(
                np.full(len(df), np.nan, dtype=np.float64),
                index=values.index if isinstance(values, pd.Series) else None,
            )
        period_first = df[valid].groupby(["_g", "_pid"], sort=False)["_v"].first()
        shifted = period_first.groupby(level="_g").shift(n)
        shifted_df = shifted.reset_index().rename(columns={"_v": "_shifted_v"})
        merged = df.merge(shifted_df, on=["_g", "_pid"], how="left")
        return pd.Series(
            merged["_shifted_v"].to_numpy(),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def group_rolling_sum_n_periods(
        values, gids, ng, report_months, n_periods, minp
    ) -> pd.Series:
        """按报告期滚动求和最近 n_periods 期（不是按行/按天）。用于 TTM。"""
        v = _to_float64(values).ravel()
        g = np.asarray(gids).ravel()
        rm = np.asarray(report_months).ravel()
        pid = _period_id_within_group(rm, g)
        df = pd.DataFrame({"_v": v, "_g": g, "_pid": pid}).reset_index(drop=True)
        valid = df["_pid"] >= 0
        if not valid.any():
            return pd.Series(
                np.full(len(df), np.nan, dtype=np.float64),
                index=values.index if isinstance(values, pd.Series) else None,
            )
        period_first = df[valid].groupby(["_g", "_pid"], sort=False)["_v"].first()
        rolled = period_first.groupby(level="_g").transform(
            lambda x: x.rolling(window=n_periods, min_periods=minp).sum()
        )
        rolled_df = rolled.reset_index().rename(columns={"_v": "_rolled_v"})
        merged = df.merge(rolled_df, on=["_g", "_pid"], how="left")
        return pd.Series(
            merged["_rolled_v"].to_numpy(),
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def group_shift_n(values, gids, _ng, n) -> pd.Series:
        # Detect 2D input (pandas fallback path only)
        orig_2d_shape = None
        if isinstance(values, np.ndarray) and values.ndim == 2:
            orig_2d_shape = values.shape
        elif isinstance(values, pd.DataFrame):
            orig_2d_shape = values.shape

        v = _to_float64(values)
        if v.ndim == 2 and v.shape[1] == 1:
            v = v.ravel()
        g = np.asarray(gids).ravel()

        # For 2D input in Fortran order, expand gids to match raveled values
        if (
            orig_2d_shape is not None
            and len(g) == orig_2d_shape[0]
            and len(v) == orig_2d_shape[0] * orig_2d_shape[1]
        ):
            g = np.tile(g, orig_2d_shape[1])
        elif len(v) != len(g):
            min_len = min(len(v), len(g))
            v = v[:min_len]
            g = g[:min_len]
        df = pd.DataFrame({"_v": v, "_g": g})
        result = df.groupby("_g", sort=False)["_v"].transform(lambda x: x.shift(n))
        return pd.Series(
            result.values,
            index=values.index if isinstance(values, pd.Series) else None,
        )

    def group_ratio_change(v1, v2) -> pd.Series:
        a1 = _to_float64(v1)
        a2 = _to_float64(v2)
        denom = np.abs(a2)
        result = np.where(denom != 0, (a1 - a2) / denom, np.nan)
        return pd.Series(result, index=v1.index if isinstance(v1, pd.Series) else None)

# 15_frequency — 频域因子插件

**大白话**：像音乐一样，每只股票也有自己的"节拍"——有的 5 天一震荡，有的 20 天一周期。这两个因子就是听节拍用的。
- freq_fft_dominant：找每只股票的主打节拍，能量强的说明这个节奏很明显
- freq_hilbert_envelope：看当前这个节拍的振幅有多大——振幅大说明波动剧烈

## freq_fft_dominant（FFT 主频能量）

对每只股票滚动窗口内的收益率做 rFFT，功率谱 = |FFT|²，取排除 DC 分量后的最大值为该股票的主频能量，最后横截面排名输出。

- 窗口：60
- 算法：`x - mean → np.fft.rfft → |·|² → power[1:].max() → cs_rank`
- 输出：主频能量排名，衡量价格波动的主导周期强度

## freq_hilbert_envelope（Hilbert 包络）

对每只股票滚动窗口内的收益率做 Hilbert 变换，取瞬时振幅（解析信号的模）的最新值，最后横截面排名输出。

- 窗口：30
- 算法：`x - mean → scipy.signal.hilbert → |·| → env[-1] → cs_rank`
- 输出：瞬时振幅排名，衡量当前波动的瞬时能量水平

## 为什么表达式引擎无法实现

频域因子依赖信号处理原语，超出表达式 DSL 的能力范围：

- **FFT / rFFT**：`np.fft.rfft` 将时域序列变换到频域，表达式引擎无频域操作符，无法计算功率谱
- **Hilbert 变换**：`scipy.signal.hilbert` 构造解析信号提取瞬时包络，涉及复数域运算和卷积，表达式 DSL 无对应原语

两个因子均需逐股票、逐时间点调用 numpy/scipy 底层数值库，只能以 Plugin 形式实现。

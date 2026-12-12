# Fig6 无线心电

从仓库根目录运行：

```powershell
python code/fig6/replot_ecg.py
```

入口读取 `data/fig6/inputs/ecg/20260730_173214_TEST/data.h5`，将四张定量子图和绘图数据表输出到 `result/fig6/release_panels/`。

| 子图 | 内容 | 输出前缀 |
| --- | --- | --- |
| b | QRS 对齐心搏及均值、样本 SD | `Fig6_b_aligned_cycles` |
| c | 代表性心电形态及定位点标记 | `Fig6_c_ecg_morphology` |
| d | 接受的 RR 间期分布 | `Fig6_d_rr_distribution` |
| e | 瞬时心率 | `Fig6_e_instantaneous_heart_rate` |

a 使用作者整理的电极示意图。`analysis.py` 提供统一分析，`make_ecg_panels_separate.py` 绘图；`replot_ecg.py` 指定包内输入输出路径并启用论文标记。

## 计算方法

差分 ECG 为 Ch8 减 Ch1。采样率由正时间戳差的中位数估计。信号经三阶 3–40 Hz Butterworth 双向滤波后，检测负向 QRS 定位点；最小间隔为 75 ms，突出度为 MAD 噪声估计的三倍。在录制后 80–560 s 内保留 75–200 ms 的 RR 间期，心率为 60 除以以秒计的间期。

间期由样本索引差除以估计采样率得到。对齐图使用 300–310 s 内符合边界条件的前 30 个心搏，窗口为 -45 至 +70 ms，SD 使用 ddof=1。

参考描述值为 4,289 个接受间期、RR 中位数 110 ms、心率中位数约 545.455 次/分。

只计算表格时运行 `python code/fig6/analysis.py`，输出至 `result/fig6/plot_data/`。补充图6使用 `code/SI/fig6/make_figure.py` 和 `data/SI/fig6/` 中的片段 CSV。

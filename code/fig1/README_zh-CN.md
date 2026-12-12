# Fig. 1 信号来源和绘图

Fig. 1f–h 的源信号为 [analysis_segments/signals](../../data/fig1/analysis_segments/signals/) 中的 16 份 NPZ。
[来源清单](../../data/fig1/analysis_segments/source_index.csv)记录文件名、SHA-256 和统计记录 ID。
磁盘文件 `wireless__0511_4_before_2.npz` 在统计中对应 `0511_6_before_2`。
NPZ 保存采集加载器完成时序清理和通道选择后的信号。采集质量字段从 `data/fig1/reference/` 的记录元数据读取。

在仓库根目录使用同一个 Python 环境，按需要执行。

```powershell
python code/fig1/analyze_segments.py --validate-inputs-only
python code/fig1/analyze_segments.py
python code/fig1/replot_fgh.py --png-only
```

第一条检查登记的文件名、哈希、信号形状和采样率。第二条计算逐记录统计与 PSD，写入
`result/fig1/from_segments/`。第三条先复算这些表，再将子图写入
`result/fig1/replotted/`。

直接运行 `compare_wireless_vs_edf_all_records.py` 默认使用登记的 NPZ。
如需审查完整原始 H5/EDF 采集容器，显式使用 `--raw-only`。

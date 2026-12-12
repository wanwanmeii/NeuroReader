# 复现指南

[English](REPRODUCTION_GUIDE.md) | [仓库概览](README_zh-CN.md)

在同时包含 `code/` 和 `data/` 的目录运行以下命令。使用 64 位 Python 3.12。输入保留在 `data/`，运行结果写入 `result/`。

执行前，将 Zenodo 数据包解压至本目录的 `data/`。数据包提供 Fig. 1–6 的输入及补充图资料，包括 SI4 的最终图和图中运动学数值。

## 环境设置

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
```

重新打开 PowerShell 后需再次设置 `$py`。需要独立输出目录时，使用相应脚本支持的 `--output-dir`。命令退出码非零表示失败，即使已经生成部分文件。

## Fig1

```powershell
& $py code/fig1/replot_e.py --png-only
& $py code/fig1/replot_fgh.py --png-only
```

e 使用 `data/fig1/inputs/shorted_noise/data.h5`，采用 1,000 Hz 均匀采样网格、5 s RMS 窗和 16 Hz PSD 平滑。结果位于 `result/fig1/replotted/panel_e/`。

f–h 从 `data/fig1/analysis_segments/signals/` 的 16 份信号 NPZ 重算，无线和商用各 8 份。上一级的 `source_index.csv` 记录信号数组与实验记录的对应关系。这些 NPZ 是采集加载器导出的分析输入。复算表位于 `result/fig1/from_segments/`，子图位于 `result/fig1/replotted/`。从其他兼容结果表绘图时，使用 `replot_fgh.py --tables-dir PATH`。a–d 使用作者整理的设备和电极素材。

## Fig2

```powershell
& $py code/fig2/figures/remake_fig2/export_fig2_model_comparison_combined.py --png-only
```

c 从 `data/fig2/fig2_plot_inputs/` 读取七模型、十随机种子的成绩及时延摘要，生成 `result/fig2/figures/remake_individual_panels/Fig2_c_model_comparison_vertical.png`。不加 `--png-only` 可额外导出该脚本支持的排版变体。a–b 使用作者提供的模型结构及 GUI 图片。

## Fig3

```powershell
& $py code/fig3/full_chain/run_from_npz.py --tables-only
& $py code/fig3/figure3/export_word_panels.py --manuscript-only
```

第一条命令从 mouse6、mouse4、mouse5、mouse12 的六通道 500 Hz NPZ 复算 PLV/wPLI、频带功率、锐波事件率和嵌入分析。共享 EEG 位于 `data/fig2/inputs/eeg/`，mouse12 指定版本位于 `data/fig3/npz_overrides/`。

第二条命令从 `data/fig3/figure_ready/` 的已保存绘图输入和图件素材绘制论文子图，可独立于数值复算运行。两条命令分别输出到 `result/fig3/from_npz/`、`result/fig3/word_panels/with_text/`。t-SNE 子图使用已保存的绘图坐标。

## Fig4

```powershell
& $py code/fig4/free_exploration/run_reproduction.py --config config.yaml --manuscript-only
& $py code/fig4/social/run_all.py --manuscript-only
```

自由探索读取 `data/fig4/free_exploration/` 的 EEG、姿态 CSV、记录列表和场地配置，分析四只小鼠的 14 次记录；代表轨迹单独登记。结果位于 `result/fig4/free_exploration/`。

社交按 `code/fig4/social/config/sessions.csv` 读取 11 组 EEG/姿态记录；姿态数据为 `data/fig4/social/inputs/sleap/` 下的 `.analysis.h5`。结果位于 `result/fig4/social/`，动物级配对比较纳入五只小鼠。

自由探索原视频位于 `data/fig4/free_exploration/inputs/video/`。

两条 seed 图入口分别为：

```powershell
& $py code/fig4/free_exploration/plot_beta_seed_profile.py
& $py code/fig4/social/paper_panels.py --formats png --text-only
```

## Fig5

```powershell
& $py code/fig5/redraw_001_time_stack.py --png-only --mark-extrema --extrema-guides
& $py code/fig5/redraw_001_specparam.py --png-only
```

输入为 `data/fig5/inputs/ssvep/001-20260520_182913_5_full_sparkle_1min_5Hz/data.h5`。名义刺激频率为 5 Hz，时域分析参考频率为 5.25 Hz。频谱使用 8 s Hann 窗和 50% 重叠；时域标记表示均值波形检测到的极值。输出位于 `result/fig5/from_recording/`，包含 80 个五周期窗及频谱/谐波表。

## Fig6

```powershell
& $py code/fig6/replot_ecg.py
```

输入为 `data/fig6/inputs/ecg/20260730_173214_TEST/data.h5`。流程计算 Ch8 减 Ch1，进行 3–40 Hz 滤波，检测 QRS 定位点并计算接受的 RR 间期和心率。子图位于 `result/fig6/release_panels/`，绘图表位于其 `plot_data/`。只计算表格时运行 `python code/fig6/analysis.py`，输出至 `result/fig6/plot_data/`。

## 补充图

SI1–2 的设备与电极素材位于 `data/SI/fig1/`、`data/SI/fig2/`。

```powershell
& $py code/SI/fig3/make_figure.py
& $py code/SI/fig5/make_figure.py
& $py code/SI/fig6/make_figure.py
```

- SI3 读取 `data/SI/fig3/` 的 H5 和 `waveform_windows.json`，输出五候选窗图和两张放大波形至 `result/SI/fig3/`。
- SI4 提供作者确认的最终图片：`data/SI/fig4/headcap_vs_free_v3.png`。
- SI5 从 `data/SI/fig5/` 的 80 个五周期窗及均值表绘图，输出 `result/SI/fig5/Fig5_five_cycle_windows.png`。
- SI6 读取 `data/SI/fig6/representative_10s.csv`，输出 `result/SI/fig6/Fig6_raw_and_filtered_ECG.png`。

SI3/5/6 支持 `--output-dir`；SI5 另支持 `--data-dir`，SI6 支持 `--csv`。

## 模型训练与 GUI

训练和 GUI 请按相应模块安装可选依赖，建议使用独立环境：

```powershell
& $py code/fig2/preprocessing/preprocessing.py --help
& $py code/fig2/pseudo_online/build_pseudo_online_window_dataset.py --help
& $py code/fig2/benchmark/run_fair_model_comparison.py --help
& $py code/fig2/gui_replay/main.py --help
```

离线预处理输出 500 Hz NPZ。检测模型使用 30 s 上下文内的 4 s、256 Hz 窗口，定义位于 `data/fig2/derived_datasets/source/`。GUI 按运行配置使用共享上下文滚动预处理，训练与部署规则分别记录。运行配置及训练后固定的模型权重保存在 live/replay 模块中。

文件和定义中的记录名已统一，包括 `20260601_5_before`。对于数据说明中特指的 mouse7 癫痫记录，NPZ 时间零点约对应原 H5 开始后 130 s；对齐时应用一次该映射。论文文件和补充展示视频与本仓库目录分开交付。

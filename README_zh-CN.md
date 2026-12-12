# Wireless ECoG 分析与图片复现

版本 1.0.0 · [English](README.md) | [复现指南](REPRODUCTION_GUIDE_zh-CN.md)

本仓库提供无线电生理研究的分析与图片复现代码，按论文图号组织。在本目录运行命令，结果写入运行时创建的 `result/`。

配套图件数据通过 Zenodo 单独提供。将数据包解压至仓库根目录的 `data/`，使 `fig1/` 至 `fig6/` 与 `SI/` 直接位于 `data/` 下。数据包在 `data/SI/fig4/` 提供 SI4 最终图及图中运动学数值。

## 环境设置

使用 64 位 Python 3.12。在 PowerShell 中执行：

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
```

逐图分析和绘图可在 CPU 上运行。模型训练、实时及重放 GUI 另有依赖，见 `requirements-optional.txt` 和对应模块的 requirements 文件。

## 主文图片

| 图号 | 代码 | 输入 | 输出 |
| --- | --- | --- | --- |
| 1 | `code/fig1/` | `data/fig1/` 的短接输入 H5 和 16 份无线/商用信号 NPZ | `result/fig1/` |
| 2 | `code/fig2/` | `data/fig2/` 的 EEG、标签、模型成绩和时延表 | `result/fig2/` |
| 3 | `code/fig3/` | `data/fig2/inputs/eeg/` 的共享 EEG，以及 `data/fig3/` 的图件输入和 NPZ 指定版本 | `result/fig3/` |
| 4 | `code/fig4/free_exploration/`、`code/fig4/social/` | `data/fig4/` 的 EEG、姿态 CSV、社交分析 H5 和配置 | `result/fig4/` |
| 5 | `code/fig5/` | `data/fig5/` 的视觉刺激 H5 | `result/fig5/` |
| 6 | `code/fig6/` | `data/fig6/` 的 ECG H5 | `result/fig6/` |

自由探索 beta seed 图和社交 high-gamma seed 图保留为两条独立流程。定量子图导出后另行拼版。

## 补充图片

| 图号 | 素材或入口 |
| --- | --- |
| SI1–2 | `data/SI/fig1/`、`data/SI/fig2/` 中的设备与电极素材 |
| SI3 | `python code/SI/fig3/make_figure.py`：EEG/EMG 候选窗和放大波形 |
| SI4 | 最终图片：`data/SI/fig4/headcap_vs_free_v3.png`；图中运动学数值：`data/SI/fig4/summary/` |
| SI5 | `python code/SI/fig5/make_figure.py`：五周期皮层波形 |
| SI6 | `python code/SI/fig6/make_figure.py`：原始和滤波 ECG 片段 |

## 数据约定

- 皮层通道显示为 `V(L), S(L), M(L), M(R), S(R), V(R)`；内部标识仍为 `V1, S1, M1, M2, S2, V2`。
- mouse5 基线记录在输入、标签和派生数据中统一命名为 `20260601_5_before`。
- 社交分析使用 11 份姿态分析 H5 及对应 EEG。姿态文件元数据中的视频文件名用于识别原始记录。自由探索分析使用精简姿态 CSV 和 EEG；数据包在 `data/fig4/free_exploration/inputs/video/` 提供 15 段自由探索视频切片。
- mouse7 原始 H5 与处理后 NPZ 的时间原点差异见 `data/fig2/README.md`。

## 许可与署名

作者编写的分析、训练和绘图代码采用 MIT 许可，见 `LICENSE`。

实时采集和重放 GUI（`code/fig2/gui_live/` 和 `code/fig2/gui_replay/`）采用 GPL-3.0-only。运行这两个 GUI 时需单独安装 PyQt5。两个目录下的 `seizure_runtime/` 子包负责加载模型、预处理和推理，采用 MIT 许可，可脱离 GUI 使用。各模块和依赖的许可见 `THIRD_PARTY_NOTICES.md`。

录制文件与视频随数据存档分发，不放在本仓库内。

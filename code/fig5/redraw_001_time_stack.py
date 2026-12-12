"""Ch7 five-cycle time-domain stack, from the same 001 raw recording."""
from pathlib import Path
import importlib.util
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
from scipy.signal import find_peaks

REPRO=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir',type=Path,default=REPRO/'result/fig5'/'from_recording')
parser.add_argument('--mark-extrema',action='store_true',help='Mark detected extrema of the mean waveform, not stimulus events.')
parser.add_argument('--extrema-guides',action='store_true',help='Add blue guides at detected extrema; requires --mark-extrema.')
parser.add_argument("--png-only", action="store_true")
args=parser.parse_args()
formats = ("png",) if args.png_only else ("png", "tiff", "svg")
if args.extrema_guides and not args.mark_extrema:
    parser.error('--extrema-guides requires --mark-extrema')
OUT=args.output_dir
stem='001_Ch7_time_stack'
if args.mark_extrema:
    stem += '_extrema_guides' if args.extrema_guides else '_extrema_marked'
OUT.mkdir(parents=True, exist_ok=True)
SOURCE=Path(__file__).resolve().parent/'batch_ch7_split_subplots.py'
spec=importlib.util.spec_from_file_location('stack_pipeline',SOURCE)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
recording=REPRO/'data/fig5/inputs/ssvep/001-20260520_182913_5_full_sparkle_1min_5Hz/data.h5'
eeg,timestamps,fs=m.load_h5(recording)
filtered,mask=m.preprocess(m.make_analysis_channels(eeg),fs)
start,end=m.longest_clean_interval(mask[:,m.CH7_INDEX])
start+=int(round(m.CLEAN_START_OFFSET_SECONDS*fs))
ch7=filtered[:,m.CH7_INDEX]
start,end=m.trim_edge_extremes(ch7,start,end,fs)
signal,times,rate=m.decimate_to_500hz(ch7[start:end],(timestamps-timestamps[0])[start:end],fs)
frequency=5.25
t,windows,mean=m.non_overlapping_cycle_windows(signal,rate,frequency)
assert len(windows)>0 and np.allclose(mean,windows.mean(axis=0))
# Persist all windows before plotting; the mean and every individual curve are retained.
import pandas as pd
pd.DataFrame(np.column_stack([t,windows.T]),columns=['relative_time_s']+[f'window_{i+1:02d}' for i in range(len(windows))]).to_csv(OUT/'five_cycle_windows_80.csv',index=False)
plt.rcParams.update({'font.family':'Arial','font.size':12,'axes.labelsize':13,'xtick.labelsize':12,'ytick.labelsize':12,'svg.fonttype':'none','axes.grid':False})
fig,ax=plt.subplots(figsize=(6,3.2))
fig.subplots_adjust(left=.16,right=.84,bottom=.70/3.2,top=1-.50/3.2)
for window in windows:
    ax.plot(t,window,color='#c4a5de',lw=.4,alpha=.065)
right=ax.twinx()
right.plot(t,mean,color='#222222',lw=1.7,zorder=3)
marker_rows=[]
ax.set(xlim=(0,5/frequency),ylim=(-78,70),xlabel='Time (s)',ylabel='V(R)')
ax.set_yticks([-50, 0, 50])
bound=max(abs(mean.min()),abs(mean.max()))*1.12
right.set(ylim=(-bound,bound),ylabel='Mean V(R)')
if args.mark_extrema:
    # Retain the inherited prominence/distance rule; only bracketed troughs are shown.
    positive,_=find_peaks(mean,distance=int(round(.13*rate)),prominence=2)
    negative,_=find_peaks(-mean,distance=int(round(.13*rate)),prominence=2)
    if len(positive)>1:
        negative=negative[(negative>positive[0])&(negative<positive[-1])]
    else:
        negative=np.array([],dtype=int)
    for kind,indices,marker,face,size in (
        ('local_maximum',positive,'^','#F2A579',28),
        ('bracketed_local_minimum',negative,'o','#e32020',25),
    ):
        right.scatter(t[indices],mean[indices],marker=marker,s=size,facecolors=face,
                      edgecolors='#333333',linewidths=.8,zorder=5)
        for index in indices:
            marker_rows.append(dict(kind=kind,sample_index=int(index),time_s=float(t[index]),
                                    mean_amplitude=float(mean[index])))
    marker_rows.sort(key=lambda row:row['time_s'])
    if args.extrema_guides:
        for row in marker_rows:
            ax.axvline(row['time_s'],color='#5b9bb6',linestyle='--',linewidth=.65,alpha=.7,zorder=.5)
ax.xaxis.set_major_locator(MultipleLocator(.2))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:.1f}'))
ax.grid(False); right.grid(False)
ax.spines['top'].set_visible(False); right.spines['top'].set_visible(False)
# Preserve the reference-sized typography without post-layout text enlargement.
fig.canvas.draw()
for ext in formats:
    tmp=OUT/f'{stem}.tmp.{ext}'
    fig.savefig(tmp,dpi=600,bbox_inches='tight',pad_inches=.12,facecolor='white')
    tmp.replace(OUT/f'{stem}.{ext}')
plt.close(fig)
np.savetxt(OUT/'001_Ch7_time_stack_mean.csv',np.column_stack([t,mean]),delimiter=',',header='time_s,mean_Ch7',comments='')
np.savez_compressed(OUT/'001_Ch7_time_stack_windows.npz',time_s=t,windows=windows,mean=mean)
metadata=dict(source_h5=recording.relative_to(REPRO).as_posix(),pipeline=SOURCE.relative_to(REPRO).as_posix(),original_sample_rate_hz=fs,analysis_sample_rate_hz=rate,clean_start_s=float(times[0]),clean_end_s=float(times[-1]),stack_frequency_hz=frequency,cycles_per_window=5,window_samples=len(t),window_count=len(windows),markers=marker_rows,amplitude_units='original recording units; independent y-axis scales')
metadata.update(axis_label_font_pt=13,tick_label_font_pt=12,dpi=600,panel_labels=False)
metadata.update(annotation_method='scipy.find_peaks on the mean waveform; minimum distance 0.13 s, prominence 2 recording units; troughs bracketed by detected maxima',
                extrema_marked=args.mark_extrema,extrema_guides=args.extrema_guides,
                guide_meaning='Detected waveform extrema only; not measured stimulus times or cycle boundaries',
                original_reference_guide_semantics_recovered=False)
(OUT/f'{stem}_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
if args.mark_extrema:
    import csv
    with (OUT/f'{stem}_markers.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=['kind','sample_index','time_s','mean_amplitude'])
        writer.writeheader()
        writer.writerows(marker_rows)
print(json.dumps(metadata,ensure_ascii=True))


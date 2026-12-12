"""Reproduce the supplied 001 Ch7 figure from data.h5, retaining historical SNR conventions."""
from pathlib import Path
import sys, json, csv, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

REPRO=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir',type=Path,default=REPRO/'result/fig5'/'from_recording')
parser.add_argument("--png-only", action="store_true")
args=parser.parse_args()
OUT=args.output_dir
formats = ("png",) if args.png_only else ("png", "tiff", "svg")
OUT.mkdir(parents=True, exist_ok=True)
SOURCE=Path(__file__).resolve().parent
sys.path.insert(0,str(SOURCE))
import plot_specparam_periodic_psd as m

recording=REPRO/'data/fig5/inputs/ssvep/001-20260520_182913_5_full_sparkle_1min_5Hz'
eeg,timestamps,fs=m.load_eeg_recording(recording)
signal=m.filter_and_clean_vep_signal(eeg,fs)[:,6]
f,psd=m.compute_welch_psd(signal,fs)
model=m.fit_specparam(f,psd)
ap=np.asarray(model.results.model._ap_fit)
full=np.asarray(model.results.model.modeled_spectrum)
log=np.log10(psd); periodic=log-ap; excess=np.maximum(10**periodic-1,0)
# Detect actual local maxima near the seven response harmonics on the measured spectrum.
candidate_indices, _ = find_peaks(periodic)
detected_peaks=[]
for harmonic in range(1,8):
    candidates=candidate_indices[(abs(f[candidate_indices]-5.25*harmonic)<=.4) & (periodic[candidate_indices]>0)]
    if candidates.size:
        idx=int(candidates[np.argmax(periodic[candidates])])
        detected_peaks.append(dict(harmonic=harmonic,frequency_hz=float(f[idx]),periodic_log10=float(periodic[idx])))
with (OUT/'001_specparam_detected_peaks.csv').open('w',newline='',encoding='utf-8') as file:
    w=csv.DictWriter(file,fieldnames=['harmonic','frequency_hz','periodic_log10'])
    w.writeheader(); w.writerows(detected_peaks)
offset,exponent=model.get_params('aperiodic')
r2=float(model.get_metrics('gof')); error=float(model.get_metrics('error'))
assert [f'{v:.3f}' for v in (offset,exponent,r2,error)]==['1.981','1.099','0.932','0.100']
rows=[]
for h in range(1,8):
    target=5.25*h
    peak=abs(f-target)<=.05
    noise=(abs(f-target)<=.25)&~peak
    idx=np.flatnonzero(peak)[np.argmax(excess[peak])]
    value=float(excess[idx]); background=float(np.median(excess[noise]))
    # Historical figure uses zero for the zero-peak / zero-background case.
    valid=value>0 and background>0
    ratio=value/background if valid else 1.0
    rows.append(dict(harmonic=h,target_hz=target,measured_hz=float(f[idx]),periodic_log10=float(periodic[idx]),periodic_excess_ratio=value,local_background_excess_ratio=background,snr_ratio=ratio,snr_db=float(10*np.log10(ratio)),snr_defined=valid))
with (OUT/'001_specparam_harmonics.csv').open('w',newline='',encoding='utf-8') as file:
    w=csv.DictWriter(file,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
np.savetxt(OUT/'001_specparam_spectrum.csv',np.column_stack([f,psd,log,ap,full,periodic,excess]),delimiter=',',header='frequency_hz,psd,log10_psd,aperiodic_fit_log10,modeled_spectrum_log10,periodic_log10,periodic_excess_ratio',comments='')
historical=REPRO/'data/fig5/reference/001_Ch7_periodic_snr.csv'
old=list(csv.DictReader(historical.open(encoding='utf-8-sig')))
for a,b in zip(rows,old,strict=True):
    for k in ('snr_db','periodic_excess_ratio'):
        assert np.isclose(a[k],float(b[k]),atol=1e-10)
plt.rcParams.update({'font.family':'Arial','font.size':12,'axes.labelsize':13,'xtick.labelsize':12,'ytick.labelsize':12,'legend.fontsize':12,'svg.fonttype':'none','axes.linewidth':1})
c=m.PLOT_PALETTES['sci']
title=f'{recording.name} | Ch7 | specparam periodic PSD\n50 Hz notch + 0.5-40 Hz bandpass | offset={offset:.3f}, exponent={exponent:.3f}, R2={r2:.3f}, error={error:.3f}'
def spectrum(ax):
    ax.plot(f,log,color=c['welch'],lw=1.2,label='Welch PSD')
    ax.plot(f,ap,color=c['aperiodic'],lw=1.3,label='Aperiodic fit')
    ax.plot(f,full,color=c['model'],lw=1.1,label='Full model')
    ax.set_ylabel('log10(PSD)'); ax.legend(loc='upper right')
def periodic_plot(ax):
    ax.plot(f,periodic,color=c['periodic'],lw=1.2)
    ax.scatter([r['frequency_hz'] for r in detected_peaks],[r['periodic_log10'] for r in detected_peaks],color=c['marker'],s=30,label='Detected harmonic peaks',zorder=3)
    ax.set_ylabel('Aperiodic-adjusted\nlog power'); ax.legend(loc='upper right')
def snr_plot(ax):
    displayed_rows=[r for r in rows if r['harmonic']<=6]
    x=np.arange(len(displayed_rows))
    ax.bar(x,[r['snr_db'] for r in displayed_rows],color=c['snr_bar'],alpha=.85,label='SNR')
    ax.set_xticks(x,[f'{i+1}x\n{5.25*(i+1):.2f}Hz' for i in x])
    ax.set(xlabel='',ylabel='Periodic SNR (dB)',ylim=(0,11.7))
    right=ax.twinx()
    right.plot(x,[r['periodic_excess_ratio'] for r in displayed_rows],'-o',color=c['absolute'],lw=1.8,label='Periodic excess ratio')
    right.set_ylabel('Periodic excess ratio')
    a,b=ax.get_legend_handles_labels(); aa,bb=right.get_legend_handles_labels()
    ax.legend(a+aa,b+bb,loc='upper right')
    ax.grid(False)
def freq_style(ax):
    for r in detected_peaks:
        ax.axvline(r['frequency_hz'],color=c['harmonic'],ls='--',lw=.7,alpha=.7)
    ax.set(xlim=(1,40),xlabel='Frequency (Hz)'); ax.grid(False)
def save(fig,name):
    for ax in fig.axes:
        ax.xaxis.label.set_fontsize(13)
        ax.yaxis.label.set_fontsize(13)
        ax.tick_params(axis='both',labelsize=12)
    # Recalculate text extents at the final font size before exporting.
    fig.canvas.draw()
    for ext in formats:
        temporary=OUT/f'{name}.tmp.{ext}'
        fig.savefig(temporary,dpi=600,bbox_inches='tight',pad_inches=.12,facecolor='white')
        temporary.replace(OUT/f'{name}.{ext}')
    plt.close(fig)
standalone_figures=[]
for name,draw in [('01_welch_model',spectrum),('02_periodic_psd',periodic_plot),('03_harmonic_snr',snr_plot)]:
    height = 3.2 if draw != snr_plot else 4
    fig,ax=plt.subplots(figsize=(12,height),layout=None)
    fig.subplots_adjust(left=.10,right=.90,bottom=.70/height,top=1-.50/height)
    draw(ax)
    if draw!=snr_plot: freq_style(ax)
    standalone_figures.append((name,fig,ax))
for name,fig,ax in standalone_figures:
    save(fig,'001_specparam_'+name)
meta=dict(source_h5=str(recording/'data.h5'),source_script=str(SOURCE/'plot_specparam_periodic_psd.py'),sample_rate_hz=fs,samples=len(signal),welch_window_seconds=m.WELCH_SEGMENT_SECONDS,overlap=m.WELCH_OVERLAP,offset=float(offset),exponent=float(exponent),r_squared=r2,error=error,verified_against_historical_snr=True)
meta.update(axis_label_font_pt=13,tick_label_font_pt=12,legend_font_pt=12,dpi=600,panel_labels=False)
(OUT/'001_specparam_metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(meta,ensure_ascii=True))


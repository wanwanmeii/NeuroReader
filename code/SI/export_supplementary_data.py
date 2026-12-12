"""Generate supplementary drawing CSVs from the accepted main-repository inputs.

The companion directory is a required explicit destination. Existing reviewed CSVs
are compared before replacement: incompatible shape/columns/numbers fail closed.
"""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]

def checked_write(frame,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        old=pd.read_csv(path)
        if list(old)!=list(frame) or old.shape!=frame.shape:raise ValueError(f'Schema/shape changed: {path}')
        for c in old:
            if pd.api.types.is_numeric_dtype(old[c]) and pd.api.types.is_numeric_dtype(frame[c]):
                if not np.allclose(old[c],frame[c],rtol=1e-8,atol=1e-8,equal_nan=True):raise ValueError(f'Numerical drift: {path}:{c}')
            elif not old[c].astype(str).str.lower().equals(frame[c].reset_index(drop=True).astype(str).str.lower()):
                raise ValueError(f'Value drift: {path}:{c}')
        return 'verified-existing'
    frame.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.12g')
    return 'created'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--supplementary-root',type=Path,default=ROOT/'data/SI/Public_Supplementary');args=p.parse_args()
    out=args.supplementary_root.resolve()/'Source_Data'; report={}
    ecg_file=ROOT/'code/fig6/analysis.py'
    spec=importlib.util.spec_from_file_location('ecg_analysis',ecg_file);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    a=m.analyze();tables=m.export_csv(a,ROOT/'result/fig6/plot_data')
    for name,frame in tables.items():
        if name.endswith('_plot'):continue
        report[f'fig6/{name}.csv']=checked_write(frame,out/f'fig6/{name}.csv')
    with np.load(ROOT/'data/fig3/figure_ready/b_waveform_morlet_input_420_480s.npz',allow_pickle=True) as z:
        eeg=np.asarray(z['eeg']);fs=float(z['fs'])
    frame=pd.DataFrame(eeg,columns=['V(L)','S(L)','M(L)','M(R)','S(R)','V(R)']);frame.insert(0,'time_within_crop_s',np.arange(len(eeg))/fs)
    report['fig3/waveform']=checked_write(frame,out/'fig3/representative_60s_preprocessed_waveform.csv')
    with np.load(ROOT/'result/fig5/from_recording/001_Ch7_time_stack_windows.npz') as z:
        t=z['time_s'];w=z['windows'];mean=z['mean']
    frame=pd.DataFrame(w.T,columns=[f'window_{i+1:02d}' for i in range(len(w))]);frame.insert(0,'relative_time_s',t)
    report['fig5/windows']=checked_write(frame,out/'fig5/five_cycle_windows_80.csv')
    report['fig5/mean']=checked_write(pd.DataFrame(dict(time_s=t,mean_Ch7=mean)),out/'fig5/five_cycle_mean_waveform.csv')
    for src,name in [('001_specparam_spectrum.csv','spectrum.csv'),('001_specparam_harmonics.csv','harmonics.csv'),('001_specparam_detected_peaks.csv','detected_harmonic_peaks.csv')]:
        report[f'fig5/{name}']=checked_write(pd.read_csv(ROOT/'result/fig5/from_recording'/src),out/'fig5'/name)
    report.update(accepted_rr=len(a['rr']),aligned_cycles=len(a['cycles']),window_count=len(w),parameters_changed=False)
    bundled = ROOT / 'data/SI/Public_Supplementary'
    metadata = ROOT / 'result/SI/source_export' if args.supplementary_root.resolve() == bundled else args.supplementary_root / 'Metadata'
    metadata.mkdir(parents=True, exist_ok=True)
    (metadata/'source_export_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

"""Single accepted ECG analysis; no plotting and no implicit output writes."""
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

ROOT=Path(__file__).resolve().parents[2]
DEFAULT_DATA=ROOT/'data/fig6/inputs/ecg/20260730_173214_TEST/data.h5'

def analyze(data=DEFAULT_DATA):
    with h5py.File(data,'r') as f:
        ts=f['eeg_timestamps'][:]; ch=f['eeg_channels'][:]
    fs=1/np.median(np.diff(ts)[np.diff(ts)>0])
    raw=ch[:,7]-ch[:,0]
    ecg=sosfiltfilt(butter(3,[3,40],btype='bandpass',fs=fs,output='sos'),raw)
    stable=np.flatnonzero((ts>=ts[0]+80)&(ts<=ts[0]+560))
    st=ts[stable]-ts[stable[0]]
    x=ecg[stable]; noise=np.median(np.abs(x-np.median(x)))/0.6745
    peaks,_=find_peaks(-x,distance=int(.075*fs),prominence=3*noise)
    rr0=np.diff(peaks)/fs; valid=(rr0>=.075)&(rr0<=.20)
    keep=np.unique(np.r_[np.flatnonzero(valid),np.flatnonzero(valid)+1])
    sp=peaks[keep];gp=stable[sp]
    rr_all=np.diff(sp)/fs; ok=(rr_all>=.075)&(rr_all<=.20)
    rr=rr_all[ok];hr=60/rr;ht=st[sp[1:]][ok]
    pre,post=int(.045*fs),int(.070*fs)
    pool=gp[(ts[gp]>=ts[0]+300)&(ts[gp]<=ts[0]+310)]
    aligned=pool[(pool>pre)&(pool+post<len(ecg))][:30]
    cycles=np.vstack([ecg[p-pre:p+post+1] for p in aligned])
    ct=np.arange(-pre,post+1)/fs*1000
    return dict(ts=ts,ch=ch,fs=fs,raw=raw,ecg=ecg,stable=stable,st=st,sp=sp,gp=gp,
                rr_all=rr_all,ok=ok,rr=rr,hr=hr,ht=ht,cycles=cycles,ct=ct,aligned=aligned)

def export_csv(a,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ts,ch,ecg,gp,sp=a['ts'],a['ch'],a['ecg'],a['gp'],a['sp']
    tables={}
    for name,start,end in [('representative_10s',300,310),('representative_morphology_1p2s',304,305.2)]:
        ix=np.flatnonzero((ts>=ts[0]+start)&(ts<=ts[0]+end))
        tables[name]=pd.DataFrame(dict(h5_sample_index=ix,device_timestamp_s=ts[ix],recording_time_s=ts[ix]-ts[0],snippet_time_s=ts[ix]-ts[ix[0]],channel1_raw_uv=ch[ix,0],channel8_raw_uv=ch[ix,7],ecg_ch8_minus_ch1_raw_uv=a['raw'][ix],ecg_filtered_3_40hz_uv=ecg[ix],qrs_fiducial=np.isin(ix,gp)))
    tables['qrs_fiducial_timestamps']=pd.DataFrame(dict(peak_id=np.arange(1,len(gp)+1),h5_sample_index=gp,device_timestamp_s=ts[gp],recording_time_s=ts[gp]-ts[0],stable_segment_time_s=a['st'][sp],filtered_ecg_uv=ecg[gp]))
    rr=a['rr_all']
    candidates=pd.DataFrame(dict(left_peak_id=np.arange(1,len(gp)),right_peak_id=np.arange(2,len(gp)+1),left_h5_sample_index=gp[:-1],right_h5_sample_index=gp[1:],left_recording_time_s=ts[gp[:-1]]-ts[0],right_recording_time_s=ts[gp[1:]]-ts[0],rr_sample_index_ms=rr*1000,device_timestamp_difference_ms=np.diff(ts[gp])*1000,accepted_75_200ms=a['ok'],heart_rate_bpm=60/rr))
    tables['beat_intervals_all_candidates']=candidates
    tables['accepted_beat_intervals_4289']=candidates.loc[a['ok']].copy()
    cycles=a['cycles']
    aligned=pd.DataFrame(cycles.T,columns=[f'beat_{i+1:02d}_uv' for i in range(len(cycles))])
    aligned.insert(0,'time_from_qrs_ms',a['ct']);aligned['mean_uv']=cycles.mean(0);aligned['sample_sd_uv']=cycles.std(0,ddof=1)
    tables['aligned_30_cycles']=aligned
    # Exact values passed to the two final descriptive plots, before rendering.
    tables['instantaneous_heart_rate_plot']=pd.DataFrame(dict(stable_segment_time_s=a['ht'],heart_rate_bpm=a['hr']))
    edges=np.arange(np.floor(np.min(a['rr']*1000))-.5,np.ceil(np.max(a['rr']*1000))+1.5,1)
    counts,_=np.histogram(a['rr']*1000,bins=edges)
    tables['rr_histogram_plot']=pd.DataFrame(dict(bin_left_ms=edges[:-1],bin_right_ms=edges[1:],count=counts))
    for name,frame in tables.items():frame.to_csv(out/f'{name}.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
    return tables

if __name__=='__main__':
    a=analyze();export_csv(a,ROOT/'result/fig6/plot_data')
    print({'accepted_rr':len(a['rr']),'median_rr_ms':float(np.median(a['rr'])*1000),'median_hr':float(np.median(a['hr']))})

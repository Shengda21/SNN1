"""V7 independent statistics, reading raw episode exports and independent forward outputs."""
from pathlib import Path
import json, math
import numpy as np
import pandas as pd
from scipy.optimize import brentq

BASE=Path(__file__).resolve().parents[2]
OUT=BASE/'results/verify/V7'
ORIG=BASE/'results/sim'

def interval(x,seed=3901):
    # Crossed seed and shared-trajectory/episode resampling, per the locked protocol.
    x=np.array(x); rng=np.random.default_rng(seed)
    si=rng.integers(x.shape[0],size=(10000,x.shape[0]))
    ui=rng.integers(x.shape[1],size=(10000,x.shape[1]))
    draw=x[si[:,:,None],ui[:,None,:]].mean((1,2))
    return float(x.mean()),*np.percentile(draw,[2.5,97.5]).tolist(),int((x.mean(1)>0).sum())

def closed():
    parts=OUT/'results/sim/e39cl_holdout_parts'
    d=pd.concat([pd.read_csv(p) for p in parts.glob('*.csv')],ignore_index=True)
    assert not d.duplicated(['setting','candidate','seed','episode']).any()
    assert len(d)==4*(5*5*30+2*30)
    ev={}; checks={}; rows=[]; kms=[]; kmdetails=[]
    for event in ['fail','comp']:
        st=d.fail_step.to_numpy().copy()
        if event=='comp':
            a=np.where(d.drift_cross_step>=0,d.drift_cross_step,1000)
            b=np.where(st>=0,st,1000)
            st=np.minimum(a,b); st[st==1000]=-1
        d['event_'+event]=st>=0
        d['time_'+event]=np.where(st>=0,(st+1)/100,10.)
    checks['failure_flag_mismatches']=int(np.sum(d.failed!=d.event_fail))
    signed=np.abs(d[[f'drift_final_j{j}' for j in range(1,8)]].to_numpy()).max(1)
    signed=np.where(d.failed,np.maximum(signed,0.5),signed)
    checks['final_drift_signed_reconstruction_max_abs']=float(abs(signed-d.drift_final_max).max())
    oldpairs=pd.read_csv(ORIG/'e39cl_ho_paired.csv')
    summary=pd.read_csv(ORIG/'e39cl_ho_summary.csv')
    oldkm=pd.read_csv(ORIG/'e39cl_ho_km.csv')
    for setting,s in d.groupby('setting'):
        for name,g in s.groupby('candidate'):
            assert g.groupby('seed').episode.nunique().eq(30).all()
            for event in ['fail','comp']:
                times=g['time_'+event].to_numpy(); flags=g['event_'+event].to_numpy()
                # General product-limit Kaplan-Meier and exact step-function area.
                surv=1.; last=0.; area=0.; jumps=[]
                for t in sorted(set(times[flags])):
                    area+=surv*(t-last)
                    surv*=1-np.sum((times==t)&flags)/np.sum(times>=t)
                    jumps.append((t,surv)); last=t
                area+=surv*(10-last)
                old=summary[(summary.setting==setting)&(summary.candidate==name)].iloc[0]
                rows.append(dict(setting=setting,candidate=name,metric='RMST_'+event,original=old['rmst_'+event],recomputed=area,difference=area-old['rmst_'+event]))
                checks.setdefault('km_rmst_mean_max_abs',0.)
                checks['km_rmst_mean_max_abs']=max(checks['km_rmst_mean_max_abs'],abs(area-times.mean()))
                lab='failure' if event=='fail' else 'drift>0.5_or_failure'
                for t in np.arange(101)/10:
                    val=next((v for u,v in reversed(jumps) if u<=t),1.)
                    oldrow=oldkm[(oldkm.setting==setting)&(oldkm.candidate==name)&(oldkm.event==lab)&(abs(oldkm.t_s-t)<1e-8)].iloc[0]
                    kms.append(abs(val-oldrow.S))
                    if abs(val-oldrow.S)>1e-10:
                        kmdetails.append(dict(setting=setting,candidate=name,event=event,time=t,original_S=oldrow.S,recomputed_S=val,original_events=oldrow.n_events,recomputed_events=int(np.sum(flags&(times<=t)))))
            rows.append(dict(setting=setting,candidate=name,metric='n_failure',original=int(old.n_fail),recomputed=int(g.event_fail.sum()),difference=int(g.event_fail.sum())-int(old.n_fail)))
            rows.append(dict(setting=setting,candidate=name,metric='n_comp_final',original=int(old.n_composite_e28),recomputed=int((g.failed|(g.drift_final_max>0.5)).sum()),difference=int((g.failed|(g.drift_final_max>0.5)).sum())-int(old.n_composite_e28)))
        base=s[s.candidate=='D-S:W-Q5'].set_index(['seed','episode']).sort_index()
        for name,g in s.groupby('candidate'):
            if name.startswith(('ID','oracle','D-S:')): continue
            paired=g.set_index(['seed','episode']).sort_index()
            assert paired.index.equals(base.index)
            for metric,col in [('rmst_comp','time_comp'),('rmst_fail','time_fail'),('drift_final_max','drift_final_max'),('early_rate','early_rate')]:
                diff=(paired[col]-base[col]).to_numpy().reshape(5,30)
                p,lo,hi,pos=interval(diff)
                old=oldpairs[(oldpairs.setting==setting)&(oldpairs.a==name)&(oldpairs.metric==metric)].iloc[0]
                rows.append(dict(setting=setting,candidate=name,metric='delta_'+metric,original=old['diff'],recomputed=p,difference=p-old['diff'],ci_lo=lo,ci_hi=hi,original_lo=old.ci_lo,original_hi=old.ci_hi,seeds_positive=pos))
    checks['km_max_abs']=max(kms)
    # Decimated step traces support the crossing-step fields within 0.1s resolution.
    trace_checks=[]
    for p in parts.glob('*_drift_ts.npz'):
        z=np.load(p)
        for key in z.files:
            name,seed=key.rsplit('|',1)
            sub=d[(d.candidate==name)&(d.seed==int(seed))].copy()
            # Original exported setting order in the metadata is F15_c20,c35,c50,F0_c20.
            order=['F15_c20','F15_c35','F15_c50','F0_c20']
            for i,setting in enumerate(order):
                g=sub[sub.setting==setting].sort_values('episode')
                for k,(_,r) in enumerate(g.iterrows()):
                    vals=z[key][30*i+k]
                    hits=np.flatnonzero(vals>0.5)
                    if len(hits):
                        first=(int(hits[0])+1)*10-1
                        trace_checks.append(r.drift_cross_step>=0 and r.drift_cross_step<=first)
                    cross=int(r.drift_cross_step)
                    if cross>=0:
                        before=np.arange(9,1000,10)<cross
                        trace_checks.append(bool(np.all(vals[before][np.isfinite(vals[before])]<=0.5)))
    checks['decimated_trace_checks']=len(trace_checks);checks['decimated_trace_failures']=sum(not x for x in trace_checks)
    pd.DataFrame(rows).to_csv(OUT/'closed_comparison.csv',index=False)
    pd.DataFrame(kmdetails).to_csv(OUT/'km_boundary_differences.csv',index=False)
    (OUT/'closed_checks.json').write_text(json.dumps(checks,indent=2))
    print(checks)

def cross(grid,d):
    pos=np.flatnonzero(d[:-1]*d[1:]<0)
    if len(pos)!=1:return float('nan')
    i=pos[0]; fraction=d[i]/(d[i]-d[i+1])
    return float(np.exp(np.log(grid[i])+fraction*np.log(grid[i+1]/grid[i])))

def spectral_root(pa,pb):
    freq=np.fft.rfftfreq(256,0.01); dp=pa-pb
    def f(fc):
        a=np.exp(-2*np.pi*fc/100)
        return np.sum(dp*(1-a)**2/(1-2*a*np.cos(2*np.pi*freq/100)+a*a))*100/256
    grid=np.geomspace(1,50,4000); vals=np.array([f(fc) for fc in grid])
    ix=np.flatnonzero(vals[:-1]*vals[1:]<0)
    return brentq(f,grid[ix[0]],grid[ix[0]+1]) if len(ix)==1 else float('nan')

def boot_crossing(x,grid,seed):
    # x: [seed, trajectory, frequency], equal-size independent units.
    rng=np.random.default_rng(seed);s,u,_=x.shape
    ss=rng.integers(s,size=(10000,s)); uu=rng.integers(u,size=(10000,u))
    counts_s=np.eye(s)[ss].sum(1);counts_u=np.eye(u)[uu].sum(1)
    means=np.einsum('bs,bsf->bf',counts_s,np.einsum('bu,suf->bsf',counts_u,x))/(s*u)
    roots=np.array([cross(grid,v) for v in means])
    return np.nanpercentile(roots,[2.5,97.5]),float(np.isfinite(roots).mean())

def opened():
    zs=[np.load(OUT/f'forward_s{s}.npz') for s in range(5)]
    rows=[]
    def add(label,x,old,lo=np.nan,hi=np.nan,seed=7901):
        p,l,h,pos=interval(x,seed)
        rows.append(dict(item=label,original=old,recomputed=p,difference=p-old,ci_lo=l,ci_hi=h,original_lo=lo,original_hi=hi,seeds_positive=pos))
    def arr(key):return np.stack([z[key] for z in zs])
    f34=pd.read_csv(ORIG/'e39_front_e39_e34.csv');lf=pd.read_csv(ORIG/'e39_lf_e39_summary.csv')
    for dn in ['D-S','D-M']:
        for a,b in [('full_diff','oracle'),('full_diff','full'),('full','oracle')]:
            k=lambda f:f'front__orig_O1_0.70__{f}__{dn}__W1'
            old=f34[(f34.cond=='orig_O1_0.70')&(f34['dict']==dn)&(f34.rule=='W1')&(f34.stat=='risk_diff')&(f34.front==a)&(f34.front_ref==b)].iloc[0]
            add(f'W5 {dn} {a}-{b}',arr(k(a))-arr(k(b)),old.point,old.ci_lo,old.ci_hi)
        for target in ['P1','O1-M']:
            for a,b in [('S2d','S1'),('S2','S1'),('S2d','S2'),('S0','S1')]:
                old=lf[(lf.target==target)&(lf['dict']==dn)&(lf.rule=='W1')&(lf.design=='cross_mean')&(lf.stat==a+'-'+b)].iloc[0]
                add(f'LF {target} {dn} {a}-{b}',arr(f'lf__{target}__{dn}__{a}')-arr(f'lf__{target}__{dn}__{b}'),old.point,old.ci_lo,old.ci_hi)
    e31=pd.read_csv(ORIG/'e39_front_e39_e31.csv');e32=pd.read_csv(ORIG/'e39_front_e39_e32.csv')
    for cond in ['pr21_0.50','pr21_0.70']:
        x=arr(f'e32__{cond}__H+new_m0')-arr(f'e32__{cond}__H+STE')
        old=e32[(e32.cond==cond)&(e32.quantity=='J_W1(STE)-J_W1(new_m0)')].iloc[0]
        add(cond+' J1(STE)-J1(m0)',x,old.point,old.ci_lo,old.ci_hi)
        x=arr(f'front__{cond}__none__D-S__W1')-arr(f'front__{cond}__none__D-M__W1')
        old=e31[(e31.cond==cond)&(e31.quantity=='Delta_W1')].iloc[0]
        add(cond+' Delta1',x,old.point,old.ci_lo,old.ci_hi)
    pd.DataFrame(rows).to_csv(OUT/'open_comparison.csv',index=False)
    preds=pd.read_csv(ORIG/'e39_spec_predictions.csv');meas=pd.read_csv(ORIG/'e39_spec_e39.csv');specrows=[]
    fgrid=np.geomspace(1,50,79)
    for metric in ['phys','nmse']:
        for pair,a,b in [('main','DS_est_W1','DS_W0'),('W1_vs_W0','DS_null_W1','DS_W0'),('W5_vs_W1','DS_est_W1','DS_null_W1')]:
            curves={cand:np.mean([arr(f'curve__g{g}__{cand}__{metric}') for g in range(3)],0) for cand in [a,b]}
            c=cross(fgrid,curves[a][:,2:].mean((0,2))-curves[b][:,2:].mean((0,2)))
            ps={cand:np.mean([arr(f'psd__pred__g{g}__{cand}__{metric}') for g in range(3)],0).mean((0,1)) for cand in [a,b]}
            p=spectral_root(ps[a],ps[b])
            oldp=preds[(preds.pair==pair)&(preds.metric==metric)&(preds.level=='pooled')].iloc[0]
            oldm=meas[(meas.pair==pair)&(meas.metric==metric)&(meas.level=='pooled')].iloc[0]
            rec=dict(pair=pair,metric=metric,pred_original=oldp.f_spec,pred_recomputed=p,pred_difference=p-oldp.f_spec,measured_original=oldm.f_measured,measured_recomputed=c,measured_difference=c-oldm.f_measured,continuous=oldp.f_cont)
            bs,valid=boot_crossing((curves[a][:,2:]-curves[b][:,2:]).transpose(0,2,1),fgrid,7910)
            rec.update(measured_lo=bs[0],measured_hi=bs[1],measured_unique_fraction=valid)
            # Paired cluster intervals for 5/40 Hz use nonlinear pooled RMS in physical units.
            rng=np.random.default_rng(7902);si=rng.integers(5,size=(10000,5));ui=rng.integers(40,size=(10000,40))
            for fi,label in [(0,'5'),(1,'40')]:
                transform=np.sqrt if metric=='phys' else lambda x:x
                da=curves[a][:,fi];db=curves[b][:,fi]
                point=transform(da.mean())-transform(db.mean())
                boot=transform(da[si[:,:,None],ui[:,None,:]].mean((1,2)))-transform(db[si[:,:,None],ui[:,None,:]].mean((1,2)))
                rec.update({f'diff_{label}_original':oldm[f'diff_{label}'],f'diff_{label}_recomputed':point,f'diff_{label}_lo':np.percentile(boot,2.5),f'diff_{label}_hi':np.percentile(boot,97.5)})
            specrows.append(rec)
    pd.DataFrame(specrows).to_csv(OUT/'spectral_comparison.csv',index=False)
    print(pd.DataFrame(rows)[['item','original','recomputed','difference']].to_string(index=False))
    print(pd.DataFrame(specrows).to_string(index=False))

if __name__=='__main__':
    import sys
    closed() if sys.argv[-1]=='closed' else opened()

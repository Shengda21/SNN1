"""Check interval arithmetic separately from Monte Carlo stream variation.
Inputs: independently recomputed per-unit errors. Draw protocol: status note §1.
Uses direct resampled indices; original implementation uses count contractions.
"""
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[2]
OUT=BASE/'results/verify/V2'
def draws(seed,S,U):
    rng=np.random.default_rng(seed)
    records=[(rng.choice(S,S,replace=True),rng.choice(U,U,replace=True)) for _ in range(10000)]
    return np.stack([r[0] for r in records]),np.stack([r[1] for r in records])
def means(V,n,si,ui):
    a=V[si].mean(1)
    return np.sum(np.take_along_axis(a,ui,axis=1)*n[ui],axis=1)/n[ui].sum(1)
rows=[]
def append(item,vals,lo,hi):
    q=np.quantile(vals,[.025,.975])
    rows.append(dict(item=item,original_lo=lo,original_hi=hi,recomputed_lo=q[0],recomputed_hi=q[1],
                     lo_difference=q[0]-lo,hi_difference=q[1]-hi))
for p,cond in [('sim','orig_O1_0.70'),('sarcos','orig_O1_0.50')]:
    z=np.load(OUT/f'e34_{p}_units.npz'); n=z['n']; si,ui=draws(3401,5,len(n))
    old=pd.read_csv(BASE/'results'/p/'e34_summary.csv')
    old=old[(old.cond==cond)&(old.rule=='W1')]
    for f in ['none','diag','full','oracle']:
        for di in ['D-S','D-M','Delta']:
            a=np.stack([z[f'{f}__D-S__{s}']-z[f'{f}__D-M__{s}'] if di=='Delta' else z[f'{f}__{di}__{s}'] for s in range(5)])
            q=old[(old.front==f)&(old.stat==('Delta' if di=='Delta' else 'risk'))]
            if di!='Delta':q=q[q['dict']==di]
            q=q.iloc[0]
            append(f'E34 {p} {f} {di}',means(a,n,si,ui),q.ci_lo,q.ci_hi)
for p in ['sim','sarcos']:
    z=np.load(OUT/f'e35_{p}_units.npz');n=np.full(40,1000) if p=='sim' else np.r_[np.full(44,100),49]
    si,ui=draws(3501,5,len(n))
    old=pd.read_csv(BASE/'results'/p/'e35_summary.csv');old=old[(old['dict']=='D-M')&(old.rule=='W1')&(old.stat=='S2-S1')]
    for target in ['O1-M']+(['P1'] if p=='sim' else []):
        for design in ['dir1','dir2','cross_mean']:
            a=[]
            for s in range(5):
                d=[z[f'{target}__{di}__S2__s{s}']-z[f'{target}__{di}__S1__s{s}'] for di in ['dir1','dir2']]
                a.append(np.mean(d,0) if design=='cross_mean' else d[int(design[-1])-1])
            q=old[(old.target==target)&(old.design==design)].iloc[0]
            append(f'E35 {p} {target} {design}',means(np.stack(a),n,si,ui),q.ci_lo,q.ci_hi)
z=np.load(OUT/'e36_curves.npz');old=pd.read_csv(BASE/'results/sim/e36_test.csv');old=old[old.pair=='main']
si,ui=draws(3601,5,40);n=np.ones(40)
for metric in ['phys','nmse']:
    for fi,f in enumerate(['raw','5','40']):
        va=np.stack([np.mean([z[f'test__s{s}__g{g}__a__{metric}'][fi] for g in range(3)],0) for s in range(5)])
        vb=np.stack([np.mean([z[f'test__s{s}__g{g}__b__{metric}'][fi] for g in range(3)],0) for s in range(5)])
        a=means(va,n,si,ui);b=means(vb,n,si,ui)
        diff=np.sqrt(a)-np.sqrt(b) if metric=='phys' else a-b
        q=old[(old.metric==metric)&(old.f==f)].iloc[0]
        append(f'E36 {metric} {f}',diff,q.ci_lo,q.ci_hi)
r=pd.DataFrame(rows);r.to_csv(OUT/'bootstrap_same_draws.csv',index=False)
print('Checked intervals:',len(r),'max endpoint difference:',r[['lo_difference','hi_difference']].abs().to_numpy().max())
assert r[['lo_difference','hi_difference']].abs().to_numpy().max()<1e-7

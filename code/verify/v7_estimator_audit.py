"""Independent differences, variance, k selection and calibration-only frontend verification."""
from pathlib import Path
import json, math
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('SNN_ROOT') or Path(__file__).resolve().parents[2]); OUT=ROOT/'results/verify/V7'
def loadraw(name):
    z=np.load(ROOT/'data_sim'/(name+'.npz'))
    return np.concatenate([z[k] for k in ['q','qd','qdd']],axis=2)
train=loadraw('train_N');xm=train.reshape(-1,21).mean(0);xs=train.reshape(-1,21).std(0)+1e-8
def standardized(name):return ((loadraw(name)-xm)/xs).astype('float32')
train=((train-xm)/xs).astype('float32'); flat=train.reshape(-1,21).astype('float64')
mu=flat.mean(0); cov=np.cov(flat,rowvar=False); trainvar=flat.var(0)
def stat(x,k):
    # Explicit finite-difference stencil; never difference across trajectory boundaries.
    co=np.array([(-1)**(k-j)*math.comb(k,j) for j in range(k+1)])
    d=sum(co[j]*x[:,j:x.shape[1]-k+j].astype('float64') for j in range(k+1))
    return d.reshape(-1,21).var(0)/math.comb(2*k,k)
base={k:stat(train,k) for k in [1,2,3]};rows=[]; lfrows=[]; fronts={}
for role,name,sd,xisd in [('cal','cal_N',22,2902),('test','test_N',33,2903),('cal_P1','cal_P1',44,2904),('test_P1','test_P1',55,2905)]:
    x=standardized(name)
    variants=[('P1' if role.endswith('P1') else 'N',x,np.zeros(21))]
    if not role.endswith('P1'):
        mask=np.r_[np.ones(14,dtype='float32'),np.zeros(7,dtype='float32')]
        for rho in [0.35,0.7,1.]:
            xi=np.random.default_rng(sd*1000+int(round(rho*10000))).standard_normal(x.reshape(-1,21).shape).astype('float32').reshape(x.shape)
            variants.append((f'orig_O1_{rho:.2f}',x+xi*rho*mask,rho*rho*mask))
        xi=np.random.default_rng(xisd).standard_normal(x.reshape(-1,21).shape).reshape(x.shape)
        for n in [14,21]:
            mask=np.r_[np.ones(n),np.zeros(21-n)]
            for rho in [0.5,0.7]:variants.append((f'pr{n}_{rho:.2f}',(x.astype('float64')+rho*xi*mask).astype('float32'),rho*rho*mask))
    for cond,xn,vt in variants:
        estim={k:np.maximum(stat(xn,k)-base[k],0) for k in [1,2,3]}
        vorig=np.maximum(xn.reshape(-1,21).astype('float64').var(0)-trainvar,0)
        for j in range(21):
            rows.append(dict(role=role,cond=cond,channel=j,v_true=vt[j],v_orig=vorig[j],**{f'diff{k}':estim[k][j] for k in [1,2,3]}))
        if role in ['cal','cal_P1']:
            fronts[cond]=estim[1]
            if cond in ['orig_O1_0.70','P1']:
                for half,xx in [('full',xn),('A',xn[:50]),('B',xn[50:])]:
                    for j,v in enumerate(np.maximum(stat(xx,1)-base[1],0)):
                        lfrows.append(dict(target='O1-M' if cond!='P1' else 'P1',part=half,channel=j,recomputed=v))
t=pd.DataFrame(rows); t.to_csv(OUT/'estimator_channels.csv',index=False)
scores={str(k):float(np.max(abs(t[f'diff{k}']-t.v_true))) for k in [1,2,3]}
best=min(scores.values());selected=min(int(k) for k,v in scores.items() if v-best<.001)
L=np.load(ROOT/'results/sim/e39_front_locked.npz');checks={}
for cond,vd in fronts.items():
    if 'vdiff__'+cond not in L.files: continue
    checks[cond]={'v_max_abs':float(abs(vd-L['vdiff__'+cond]).max())}
    # Independently form C(C+V)^(-1), transpose to row-vector coordinates.
    Kt=(cov@np.linalg.inv(cov+np.diag(vd))).T
    checks[cond]['Kt_max_abs']=float(abs(Kt-L['Kt__'+cond+'__full_diff']).max())
l=pd.DataFrame(lfrows);o=pd.read_csv(ROOT/'results/sim/e39_lf_vhat.csv');m=l.merge(o,on=['target','part','channel'])
m.to_csv(OUT/'lf_variance_comparison.csv',index=False)
report={'scores':scores,'k':selected,'original_estimator_score':float(abs(t.v_orig-t.v_true).max()),'front_checks':checks,'lf_variance_max_abs':float(abs(m.recomputed-m.v_diff).max())}
(OUT/'estimator_checks.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))

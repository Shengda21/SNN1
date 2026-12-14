"""Compare independent outputs with read-only original results; local postprocessing only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[2]
OUT=BASE/'results/verify/V2'
COMPARISONS=[]
def add(item,file,col,old,new,tol=1e-7):
    diff=float(new)-float(old)
    COMPARISONS.append(dict(item=item,original=f'{file}:{col}',old=float(old),recomputed=float(new),difference=diff,
                            verdict='一致' if abs(diff)<=tol else '不一致'))
def read(p,n):return pd.read_csv(BASE/'results'/p/n)
def run():
    detail=[]
    for p,cond in [('sim','orig_O1_0.70'),('sarcos','orig_O1_0.50')]:
        old=read(p,'e34_summary.csv');old=old[(old.cond==cond)&(old.rule=='W1')]
        new=pd.read_csv(OUT/f'e34_{p}_summary.csv')
        for _,r in new.iterrows():
            a=old[(old.front==r.front)&(old.stat==('Delta' if r.stat=='Delta' else 'risk'))]
            if r.stat!='Delta':a=a[a['dict']==r.stat]
            a=a.iloc[0]
            add(f'E34 {p} {r.front} {r.stat}',f'{p}/e34_summary.csv','point',a.point,r.point)
            detail.append(dict(experiment='E34',platform=p,condition=r.front,stat=r.stat,old_lo=a.ci_lo,old_hi=a.ci_hi,new_lo=r.ci_lo,new_hi=r.ci_hi))
        oi=read(p,'e34_inputs.csv');oi=oi[oi.cond==cond]
        ni=pd.read_csv(OUT/f'e34_{p}_inputs.csv')
        for _,r in ni.iterrows():
            a=oi[oi.front==r.front].iloc[0]
            add(f'E34 {p} {r.front} 输入去除比例',f'{p}/e34_inputs.csv','removed_fraction',a.removed_fraction,r.removed,1e-10)
        nr=pd.read_csv(OUT/f'e34_{p}_rows.csv');orr=read(p,'e34_rows.csv');orr=orr[(orr.cond==cond)&(orr.rule=='W1')]
        mer=nr.merge(orr,on=['seed','dict','front'])
        print('E34',p,'perseed max risk error',abs(mer.risk-mer.risk_test).max(),'maxweight',max(np.max(abs(np.array(json.loads(r.weights_x))-json.loads(r.weights_y))) for _,r in mer.iterrows()))
        z=np.load(OUT/f'e34_{p}_fronts.npz');l=np.load(BASE/'results'/p/'e34_locked.npz')
        for f in ['diag','full','oracle']:print('front',p,f,np.max(abs(z[f'Kt_{f}']-l[f'Kt__{cond}__{f}'])))
    for p in ('sim','sarcos'):
        new=pd.read_csv(OUT/f'e35_{p}_summary.csv');old=read(p,'e35_summary.csv')
        old=old[(old['dict']=='D-M')&(old.rule=='W1')&(old.stat=='S2-S1')]
        for _,r in new.iterrows():
            a=old[(old.target==r.target)&(old.design==r.design)].iloc[0]
            add(f'E35 {p} {r.target} {r.design} D','%s/e35_summary.csv'%p,'point',a.point,r.D)
            detail.append(dict(experiment='E35',platform=p,condition=f'{r.target}/{r.design}',stat='D',old_lo=a.ci_lo,old_hi=a.ci_hi,new_lo=r.ci_lo,new_hi=r.ci_hi))
        nr=pd.read_csv(OUT/f'e35_{p}_rows.csv');orr=read(p,'e35_rows.csv');orr=orr[(orr['dict']=='D-M')&(orr.rule=='W1')]
        gaps=[];wgaps=[]
        for _,r in nr.iterrows():
            h='A' if r.design=='dir1' else 'B';other='B' if h=='A' else 'A'
            calset=f'{other}:S1' if r.source=='S1' else f'{h}:S2x:{int(r.k)}'
            a=orr[(orr.target==r.target)&(orr.seed==r.seed)&(orr.calset==calset)].iloc[0]
            gaps.append(abs(r.risk-a.risk_test));wgaps.append(max(abs(np.array(json.loads(r.weights))-json.loads(a.weights))))
        print('E35',p,'max row risk gap',max(gaps),'max weight gap',max(wgaps))
        print(new.to_string(index=False))
    new=pd.read_csv(OUT/'e36_test.csv');old=read('sim','e36_test.csv');old=old[old.pair=='main']
    for _,r in new[new.ref=='b'].iterrows():
        a=old[(old.metric==r.metric)&(old.f.astype(str)==str(r.f))].iloc[0]
        add(f'E36 {r.metric} {r.f} 差','sim/e36_test.csv','diff',a['diff'],r['diff'])
        detail.append(dict(experiment='E36',platform='sim',condition=f'{r.metric}/{r.f}',stat='diff',old_lo=a.ci_lo,old_hi=a.ci_hi,new_lo=r.ci_lo,new_hi=r.ci_hi))
    diag=pd.read_csv(OUT/'e36_predictions_diagnostics.csv');op=read('sim','e36_predictions.csv');oc=read('sim','e36_crossings.csv')
    for metric in ('phys','nmse'):
        q=diag[(diag.metric==metric)&(diag.ref=='b')&(diag.role=='pred')].iloc[0]
        a=op[(op.pair=='main')&(op.metric==metric)&(op.level=='pooled')].iloc[0]
        for k in ['r10_a','r25_a','r10_b','r25_b','S_a','W_a','S_b','W_b','L_star','f_cont','f_disc','f_emp']:
            add(f'E36 {metric} 预测 {k}','sim/e36_predictions.csv',k,a[k],q[k],1e-6)
        t=diag[(diag.metric==metric)&(diag.ref=='b')&(diag.role=='test')].iloc[0]
        o=oc[(oc.pair=='main')&(oc.metric==metric)&(oc.level=='pooled')].iloc[0]
        add(f'E36 {metric} 实测交叉点','sim/e36_crossings.csv','f_measured',o.f_measured,t.f_emp,1e-6)
    nm=pd.read_csv(OUT/'e36_ma.csv');om=read('sim','e36_predset_risks.csv');gaps=[]
    for _,r in nm[(nm.role=='pred')&(nm.cand!='b_W1')].iterrows():
        a=om[(om.seed==r.seed)&(om.group==r.group)&(om.cand==('DS_est_W1' if r.cand=='a' else 'DS_W0'))].iloc[0]
        for k in ('r10','r25'):gaps.append(abs(r[k]-a[f'{k}_{r.metric}']))
    print('E36 per seed/group MA maxgap',max(gaps))
    z=np.load(OUT/'e36_fronts.npz');l=np.load(BASE/'results/sim/e36_locked.npz')
    print('E36 front matrix maxgap',max(np.max(abs(z[k]-l[k])) for k in z.files))
    nw=pd.read_csv(OUT/'e36_weights.csv');ow=read('sim','e36_weights.csv');gaps=[]
    for _,r in nw.iterrows():
        cand={'a':'DS_est_W1','b':'DS_W0','b_W1':'DS_null_W1'}[r.cand]
        a=ow[(ow.seed==r.seed)&(ow.group==r.group)&(ow.cand==cand)].iloc[0]
        gaps.append(np.max(abs(np.array(json.loads(r.weights))-json.loads(a.weights))))
    print('E36 weights maxgap',max(gaps));print(diag.to_string(index=False));print(new.to_string(index=False))
    # Compare every stored pooled main-pair frequency against original Figure 5 data.
    cv=np.load(OUT/'e36_curves.npz');fig=read('sim','e36_fig5.csv')
    grid=np.geomspace(1,50,79);cr=[]
    for metric in ('phys','nmse'):
        curves={}
        for role in ('pred','test'):
            for cand in ('a','b'):
                curves[role,cand]=np.mean([cv[f'{role}__s{s}__g{g}__{cand}__{metric}'].mean(1) for s in range(5) for g in range(3)],axis=0)
        orig=fig[(fig.pair=='main')&(fig.metric==metric)&(fig.kind=='curve')].sort_values('f')
        dif=(curves['test','a']-curves['test','b'])[3:]
        print('E36',metric,'all 79 curve MS diff maxgap',np.max(abs(dif-orig.diff_ms.values)))
        for i,f in enumerate(grid):cr.append(dict(metric=metric,f=f,test_a=curves['test','a'][i+3],test_b=curves['test','b'][i+3],pred_a=curves['pred','a'][i+3],pred_b=curves['pred','b'][i+3]))
        for role in ('pred','test'):
            counts=[];zeros=0
            for s in range(5):
                for g in range(3):
                    diff=(cv[f'{role}__s{s}__g{g}__a__{metric}']-cv[f'{role}__s{s}__g{g}__b__{metric}']).mean(1)[3:]
                    counts.append(int(np.count_nonzero(diff[:-1]*diff[1:]<0)));zeros+=int((diff==0).sum())
            print('E36 crossings',metric,role,counts,'exact zeros',zeros)
    pd.DataFrame(cr).to_csv(OUT/'pooled_curves.csv',index=False)
    pd.DataFrame(COMPARISONS).to_csv(OUT/'comparison.csv',index=False)
    pd.DataFrame(detail).to_csv(OUT/'bootstrap_comparison.csv',index=False)
    print('COMPARISONS',len(COMPARISONS),'MISMATCHES',sum(r['verdict']=='不一致' for r in COMPARISONS))
    for f in OUT.glob('*optimizer.csv'):
        if f.stat().st_size<5:continue
        d=pd.read_csv(f)
        if len(d):print('optimizer',f.name,'N',len(d),'maxKKT',d.kkt.max(),'maxsum',d['sum'].max())
    for role in ('pred','test'):
        for metric in ('phys','nmse'):
            valid=[]
            for s in range(5):
                for g in range(3):
                    sel=nm[(nm.role==role)&(nm.metric==metric)&(nm.seed==s)&(nm.group==g)].set_index('cand')
                    a=sel.loc['a'];b=sel.loc['b'];wa=(a.r10-a.r25)/.06;wb=(b.r10-b.r25)/.06
                    sa=a.r25-wa/25;sb=b.r25-wb/25;ll=(wb-wa)/(sa-sb)
                    valid.append(min(sa,sb,wa,wb)>=0 and ll>1)
            print('E36 SW valid',role,metric,sum(valid),'/',len(valid))
    v=pd.read_csv(OUT/'e35_sim_vhat.csv')
    for target in ['O1-M','P1']:
        q=v[(v.target==target)&(v.channel<14)]
        print('E35 rhohat',target,q.groupby('half').vhat.mean().pow(.5).to_dict())
if __name__=='__main__':run()

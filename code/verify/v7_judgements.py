"""Independent review of every locked decision against exported estimates/intervals.
Primary estimates are additionally rebuilt from raw inputs by v7_recompute.py.
"""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[2]; P=ROOT/'results/sim';OUT=ROOT/'results/verify/V7'
f=pd.read_csv(P/'e39_front_e39_e34.csv');l=pd.read_csv(P/'e39_lf_e39_summary.csv')
e1=pd.read_csv(P/'e39_front_e39_e31.csv');e2=pd.read_csv(P/'e39_front_e39_e32.csv');b=pd.read_csv(P/'e39_spec_e39.csv')
def zero(r):return r.ci_lo<=0<=r.ci_hi
def lf(t,d,stat):return l[(l.target==t)&(l['dict']==d)&(l.rule=='W1')&(l.design=='cross_mean')&(l.stat==stat)].iloc[0]
def fr(d,front,ref):return f[(f.cond=='orig_O1_0.70')&(f['dict']==d)&(f.rule=='W1')&(f.stat=='risk_diff')&(f.front==front)&(f.front_ref==ref)].iloc[0]
out=[]
def add(rule,item,value):out.append(dict(rule=rule,item=item,recomputed_pass=bool(value)))
c1=[];c2=[]
for d in ['D-S','D-M']:
    a=lf('P1',d,'S2d-S1');v=zero(a) or lf('P1',d,'S2d-S2').ci_hi<0
    add('C-1','P1 S2d-S1 '+d,v);c1.append(v)
    add('C-1b','P1 no harm beyond S0 '+d,a.point<=lf('P1',d,'S0-S1').point+.0005)
    v=fr(d,'full_diff','full').ci_hi<0 and abs(fr(d,'full_diff','oracle').point)<.001
    add('C-2','O1-M W5 '+d,v);c2.append(v)
    add('C-3','O1-M S2d-S1 '+d,zero(lf('O1-M',d,'S2d-S1')))
add('C-1','P1 both dictionaries',all(c1));add('C-2','O1-M W5 both dictionaries',all(c2))
bt=[]
for _,r in b[b.level=='pooled'].iterrows():
    if r.pair not in ['main','W1_vs_W0','W5_vs_W1']:continue
    v=r.n_cross==1 and abs(r.pred_f_spec-r.f_measured)<abs(r.pred_f_cont-r.f_measured)
    add('B-1' if r.pair=='main' else 'B-2',r.pair+' '+r.metric,v)
    if r.pair=='main':bt.append(v)
add('B-1','main pair both metrics',all(bt))
r=b[(b.level=='pooled')&(b.pair=='main')&(b.metric=='phys')].iloc[0]
add('B-3','main 5/40 Hz sign reversal (phys)',r.diff_5_lo>0 and r.diff_40_hi<0)
for c in ['pr21_0.50','pr21_0.70']:
    r=e2[(e2.cond==c)&(e2.quantity=='J_W1(STE)-J_W1(new_m0)')].iloc[0]
    add('E-1',c+' J1(STE)-J1(new_m0) > 0',r.ci_lo>0)
    r=e1[(e1.cond==c)&(e1.quantity=='Delta_W1')].iloc[0]
    add('E-2',c+' Delta_W1 > 0 (SARCOS-like residual gap)',r.ci_lo>0)
    sub=f[(f.cond==c)&(f.rule=='W1')]
    # Delta_diff is the D-S-minus-D-M risk gap relative to another front.
    r=sub[(sub.stat=='Delta_diff')&(sub.front=='diag')&(sub.front_ref=='full')]
    full=sub[(sub.stat=='Delta')&(sub.front=='full')]
    if len(r)==0 or len(full)==0:
        print('AVAILABLE E3',sub.stat.unique())
    else:
        add('E-3',c+' Delta_diag-Delta_full > 0 and Delta_full CI contains 0',r.iloc[0].ci_lo>0 and zero(full.iloc[0]))
o=pd.DataFrame(out);old=pd.read_csv(P/'e39_judgement_e39.csv');m=old.merge(o,on=['rule','item'],how='outer',indicator=True)
m['agreement']=m['pass']==m.recomputed_pass
m.to_csv(OUT/'judgement_review.csv',index=False)
print(m[['rule','item','pass','recomputed_pass','agreement','_merge']].to_string(index=False))

"""Independent paired rho=.5 arm check for the upper end of the oracle improvement."""
from v2_recompute import *
d=load_data('sim');noised={}
for role,seed in [('cal',2902),('test',2903)]:
    x=d['X'][role];xi=np.random.default_rng(seed).standard_normal(x.shape);xi[:,14:]=0
    noised[role]=(x.astype('float64')+.5*xi).astype('float32')
khat,vh,cond=make_front(d,noised['cal'],'full')
vt=np.r_[np.full(14,.25),np.zeros(7)]
koracle=(d['cov']@np.linalg.inv(d['cov']+np.diag(vt))).T
rows=[]
for s in range(5):
    for di in ['D-S','D-M']:
        fw=Forward('sim',s,di,d,'cuda')
        for f,k in [('full',khat),('oracle',koracle)]:
            pc=fw(transform(noised['cal'],d,k));pt=fw(transform(noised['test'],d,k))
            w=fit(pc,d['Y']['cal']);ur,n=unitrisk(pt,d['Y']['test'],w,'sim')
            rows.append(dict(seed=s,dict=di,front=f,risk=ur.mean()))
        log('oracle .5',s,di)
dump(rows,'e34_sim_paired05_oracle_rows.csv')
dump(FIT_DIAG,'oracle05_optimizer.csv')
log('ORACLE05_DONE')

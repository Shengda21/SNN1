"""Additional independent frontend/split diagnostics; no inference or original imports."""
from v2_recompute import *

rows=[];input_intervals=[]
for p in ('sim','sarcos'):
    d=load_data(p); x=noisy(d['X']['cal'],p,'cal')
    fr={f:make_front(d,x,f) for f in ('diag','full','oracle')}
    np.savez_compressed(OUT/f'e34_{p}_fronts.npz',mu=d['mu'],cov=d['cov'],vtrain=d['v'],
                        **{f'Kt_{f}':q[0] for f,q in fr.items()})
    vtrue=np.full(21,.49 if p=='sim' else .25)
    if p=='sim': vtrue[14:]=0
    vh=fr['full'][1]
    clean=d['X']['cal'].astype('float64').var(0)-d['v']
    for subset,sel in [('q',slice(0,7)),('qd',slice(7,14)),('qdd',slice(14,21)),('all',slice(0,21))]:
        rows.append(dict(platform=p,subset=subset,vhat_mean=vh[sel].mean(),true_mean=vtrue[sel].mean(),
                         clean_variance_shift_mean=clean[sel].mean(),vhat_min=vh[sel].min(),vhat_max=vh[sel].max(),
                         n_clipped=int((vh[sel]==0).sum())))
    if p=='sim':
        out={}
        for g in range(3):
            k,v,c=make_front(d,x[g*10000:(g+1)*10000],'full')
            out[f'Kt__g{g}']=k;out[f'vhat__g{g}']=v
        np.savez_compressed(OUT/'e36_fronts.npz',**out)
    xt=noisy(d['X']['test'],p,'test');clean=d['X']['test']
    idx=np.arange(len(xt))//(1000 if p=='sim' else 100)
    n=np.bincount(idx)
    raw=np.bincount(idx,weights=((xt.astype('float64')-clean)**2).sum(1))
    rng=np.random.default_rng(2026121404);bs=rng.integers(0,len(n),(10000,len(n)))
    for f,(k,_,_) in fr.items():
        err=np.bincount(idx,weights=((transform(xt,d,k).astype('float64')-clean)**2).sum(1))
        draws=1-err[bs].sum(1)/raw[bs].sum(1)
        input_intervals.append(dict(platform=p,front=f,removed=1-err.sum()/raw.sum(),
                                    ci_lo=np.quantile(draws,.025),ci_hi=np.quantile(draws,.975)))
dump(rows,'front_diagnostics.csv')
dump(input_intervals,'input_bootstrap.csv')
# Independent analytic checks: constant sliding means and an isolated impulse cannot cross trajectories.
checks={}
constant=np.ones((2,1000,7))
checks['constant_ma10_error']=abs(ma(constant,10,np.ones(7))-1)
checks['constant_ma25_error']=abs(ma(constant,25,np.ones(7))-1)
E=np.zeros((2,1000,7));E[0,0,:]=1
cv=curve(E,np.ones(7));errs=[]
for i,f in enumerate([5.,40.]+list(FREQ),start=1):
    a=np.exp(-2*np.pi*f/100)
    expected=(1-a)**2*np.sum(a**(2*np.arange(100,1000)))/900
    errs.append(abs(cv[i,0]-expected))
checks['impulse_filter_max_error']=max(errs)
checks['impulse_other_trajectory_max']=float(np.max(np.abs(cv[:,1])))
assert max(checks.values())<1e-12
(OUT/'filter_checks.json').write_text(json.dumps(checks,indent=2))
log('FRONT_DIAGNOSTICS_DONE')

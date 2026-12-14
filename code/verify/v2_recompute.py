"""Independent V2 verification. Original imports are restricted to frozen model I/O/forward.
Run with OMP/MKL/OPENBLAS_NUM_THREADS=4, nice -n 10; no original result writes.
"""
import os
for _v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[_v] = '4'
import argparse, json, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.signal import lfilter

ROOT = Path(os.environ.get('SNN_ROOT') or Path(__file__).resolve().parents[2])
OUT = ROOT/'results/verify/V2'
OUT.mkdir(exist_ok=True, parents=True)
T0 = time.time()
def log(*s): print(round(time.time()-T0,1), *s, flush=True)

def load_data(p):
    X,Y,ids = {},{},{}
    if p == 'sim':
        for role,file in [('train','train_N'),('cal','cal_N'),('test','test_N'),('cal_P1','cal_P1'),('test_P1','test_P1')]:
            with np.load(ROOT/'data_sim'/f'{file}.npz') as z:
                x=np.concatenate([z[k] for k in ('q','qd','qdd')],axis=2)
                ids[role]=np.repeat(np.arange(x.shape[0]),x.shape[1])
                X[role]=x.reshape(-1,21); Y[role]=z['tau'].reshape(-1,7)
    else:
        tr=loadmat(ROOT/'sarcos_inv.mat')['sarcos_inv']
        te=loadmat(ROOT/'sarcos_inv_test.mat')['sarcos_inv_test']
        perm=np.random.default_rng(2025).permutation(len(tr))
        manifest=json.loads((ROOT/'runs_frozen/sarcos_split_manifest.json').read_text())
        for r,ix in [('train',perm[:35588]),('cal',perm[40036:])]:
            assert np.array_equal(ix,manifest['rows'][r])
            ids[r]=ix; X[r]=tr[ix,:21]; Y[r]=tr[ix,21:]
        X['test']=te[:,:21]; Y['test']=te[:,21:]; ids['test']=np.arange(len(te))
        assert not set(ids['train']).intersection(ids['cal'])
    xm=X['train'].mean(0); xs=X['train'].std(0)+1e-8
    ym=Y['train'].mean(0); ys=Y['train'].std(0)+1e-8
    X={r:((a-xm)/xs).astype('float32') for r,a in X.items()}
    Y={r:((a-ym)/ys).astype('float32').astype('float64') for r,a in Y.items()}
    tr=X['train'].astype('float64')
    mu=tr.mean(0); v=tr.var(0); cov=np.cov(tr,rowvar=False)
    limits=np.array([87,87,87,87,12,12,12])
    clip=((-limits-ym)/ys,(limits-ym)/ys) if p=='sim' else None
    return dict(X=X,Y=Y,ids=ids,mu=mu,v=v,cov=cov,ys=ys,clip=clip)

def noisy(x,p,role):
    rho=.7 if p=='sim' else .5
    seed={'cal':22000,'test':33000}[role]+round(rho*10000)
    e=np.random.default_rng(seed).standard_normal(x.shape).astype('float32')*rho
    if p=='sim': e[:,14:]=0
    return x+e

def make_front(d,xc,kind):
    vh=np.maximum(xc.astype('float64').var(0)-d['v'],0)
    if kind=='oracle':
        vh=np.full(21,.49 if len(d['X']['cal'])==100000 else .25)
        if len(d['X']['cal'])==100000: vh[14:]=0
    c=np.diag(np.diag(d['cov'])) if kind=='diag' else d['cov']
    # Compute column-vector gain directly; row application uses its transpose.
    a=c+np.diag(vh)
    cond=np.linalg.cond(a)
    gain=c @ (np.linalg.pinv(a,rcond=1e-10) if cond>1e10 else np.linalg.inv(a))
    return gain.T,vh,cond

def transform(x,d,k): return (d['mu']+(x.astype('float64')-d['mu'])@k).astype('float32')
def names(p,s,di):
    if di=='D-S': return [f'ds_{"sigmoid" if p=="sim" else "triangular"}_s{s}_m{i}' for i in range(5)]
    return [f'dm_{a}_s{s}' for a in ('atan','sigmoid','ste','triangular','sre')]
def clip_preds(a,d):
    a=np.asarray(a,dtype='float64')
    return np.clip(a,*d['clip']) if d['clip'] is not None else a
def saved(p,s,di,role,cond,d):
    return np.stack([clip_preds(np.load(ROOT/'runs25'/p/m/f'pred_{role}_{cond}.npy'),d) for m in names(p,s,di)])

class Forward:
    def __init__(self,p,s,di,d,device='cpu'):
        # Explicitly permitted original functions; no experiment helper is imported.
        sys.path.insert(0,str(ROOT/'code'))
        import torch
        from dump_preds import load_member
        from common.models import predict
        torch.set_num_threads(4); torch.set_num_interop_threads(1) if not getattr(Forward,'threads',False) else None
        Forward.threads=True
        self.predict=predict; self.device=torch.device(device); self.d=d
        self.models=[load_member(str(ROOT/'runs25'/p),m,21,7,self.device) for m in names(p,s,di)]
    def __call__(self,x):
        return np.stack([clip_preds(self.predict(m,x,self.device,batch=8192),self.d) for m in self.models])

FIT_DIAG=[]
def fit(P,Y,budget=True):
    # Independent constrained quadratic optimizer (SLSQP), not original face enumeration.
    A=P.reshape(len(P),-1).T; y=Y.ravel()
    h=A.T@A/len(y); g=A.T@y/len(y)
    fun=lambda w: float(w@h@w-2*g@w)
    jac=lambda w: 2*(h@w-g)
    con={'type':'ineq' if budget else 'eq','fun':lambda w:1-w.sum(),'jac':lambda w:-np.ones_like(w)}
    r=minimize(fun,np.full(len(P),.9/len(P) if budget else 1/len(P)),jac=jac,
               method='SLSQP',bounds=[(0,None)]*len(P),constraints=[con],options={'ftol':1e-14,'maxiter':1000})
    if not r.success: raise RuntimeError(r.message)
    w=r.x
    # KKT stationarity on positive coordinates plus dual feasibility.
    grad=jac(w); active=w>1e-7
    lam=-np.mean(grad[active]) if (not budget or w.sum()>1-1e-7) else 0.
    kkt=max(np.max(np.abs((grad+lam)[active])) if active.any() else 0,np.max(np.maximum(-(grad+lam)[~active],0)) if (~active).any() else 0)
    FIT_DIAG.append(dict(kkt=float(kkt),sum=float(w.sum()),success=bool(r.success)))
    return w
def combine(P,w): return np.tensordot(w,P,axes=(0,0))
def unitrisk(P,Y,w,p):
    row=((combine(P,w)-Y)**2).mean(1)
    if p=='sim': return row.reshape(-1,1000).mean(1),np.full(len(row)//1000,1000)
    ix=np.arange(len(row))//100; n=np.bincount(ix)
    return np.bincount(ix,weights=row)/n,n
def boot(V,n,seed):
    # Paired seed x unit resampling, independent random stream from original.
    rng=np.random.default_rng(seed); S,U=V.shape
    si=rng.integers(0,S,(10000,S)); ui=rng.integers(0,U,(10000,U))
    vs=V[si].mean(1); weights=n[ui]
    vals=(np.take_along_axis(vs,ui,axis=1)*weights).sum(1)/weights.sum(1)
    return np.quantile(vals,[.025,.975]).tolist()
def dump(rows,name): pd.DataFrame(rows).to_csv(OUT/name,index=False)

def e34(p,device):
    d=load_data(p); xc=noisy(d['X']['cal'],p,'cal'); xt=noisy(d['X']['test'],p,'test')
    cond='O1_0.7' if p=='sim' else 'O1_0.5'
    fronts={f:make_front(d,xc,f) for f in ('diag','full','oracle')}
    np.savez_compressed(OUT/f'e34_{p}_fronts.npz',mu=d['mu'],cov=d['cov'],vtrain=d['v'],
                        **{f'Kt_{f}':q[0] for f,q in fronts.items()})
    input_rows=[]; raw=((xt.astype('float64')-d['X']['test'])**2).sum(1).mean()
    for f,(k,v,c) in fronts.items():
        err=((transform(xt,d,k).astype('float64')-d['X']['test'])**2).sum(1).mean()
        input_rows.append(dict(platform=p,front=f,raw=raw,error=err,removed=1-err/raw,condition=c))
    # Clean calibration variation and cross term explain Vhat errors, including clean acceleration channels.
    eps=xc.astype('float64')-d['X']['cal']
    clean=d['X']['cal'].astype('float64'); ec=eps-eps.mean(0)
    table=[]
    for j in range(21):
        table.append(dict(channel=j,train_var=d['v'][j],clean_cal_var=clean[:,j].var(),noise_var=eps[:,j].var(),
                          cross=2*np.mean((clean[:,j]-clean[:,j].mean())*ec[:,j]),vhat=fronts['full'][1][j]))
    dump(table,f'e34_{p}_variance.csv'); dump(input_rows,f'e34_{p}_inputs.csv')
    rows=[]; units={}
    for s in range(5):
        for di in ('D-S','D-M'):
            fw=Forward(p,s,di,d,device)
            for f in ('none','diag','full','oracle'):
                if f=='none': pc=saved(p,s,di,'cal',cond,d); pt=saved(p,s,di,'test',cond,d)
                else:
                    pc=fw(transform(xc,d,fronts[f][0])); pt=fw(transform(xt,d,fronts[f][0]))
                w=fit(pc,d['Y']['cal']); ur,n=unitrisk(pt,d['Y']['test'],w,p)
                units[f'{f}__{di}__{s}']=ur
                rows.append(dict(platform=p,seed=s,dict=di,front=f,risk=np.average(ur,weights=n),weights=json.dumps(w.tolist())))
                log('E34',p,s,di,f,rows[-1]['risk'])
            del fw
    dump(rows,f'e34_{p}_rows.csv')
    summary=[]
    for f in ('none','diag','full','oracle'):
        for di in ('D-S','D-M','Delta'):
            vs=np.stack([units[f'{f}__D-S__{s}']-units[f'{f}__D-M__{s}'] if di=='Delta' else units[f'{f}__{di}__{s}'] for s in range(5)])
            lo,hi=boot(vs,n,2026121401)
            summary.append(dict(platform=p,front=f,stat=di,point=np.average(vs.mean(0),weights=n),ci_lo=lo,ci_hi=hi,per_seed=json.dumps(np.average(vs,weights=n,axis=1).tolist())))
    dump(summary,f'e34_{p}_summary.csv'); np.savez_compressed(OUT/f'e34_{p}_units.npz',n=n,**units)

def e35(device,p='sim'):
    d=load_data(p); xn=d['X']['cal']; yn=d['Y']['cal']; half=len(xn)//2
    rows=[]; units={}; split=[]; vrows=[]
    targets=[('O1-M','cal','test',1)]+([('P1','cal_P1','test_P1',2)] if p=='sim' else [])
    for target,role,testrole,code in targets:
        x=noisy(xn,p,'cal') if target=='O1-M' else d['X'][role]
        vh=[np.maximum(x[i*half:(i+1)*half].astype('float64').var(0)-d['v'],0) for i in range(2)]
        for i,v in enumerate(vh):
            for j in range(21): vrows.append(dict(target=target,half='AB'[i],channel=j,vhat=v[j]))
        for i in range(2):
            ix=np.arange(i*half,(i+1)*half); ids=np.unique(d['ids'][role][ix])
            split.append(dict(target=target,half='AB'[i],n_rows=len(ix),ids=json.dumps(ids.tolist()),intersection=0))
        assert not set(d['ids'][role][:half]).intersection(d['ids'][role][half:])
        for s in range(5):
            fw=Forward(p,s,'D-M',d,device)
            noisecond='O1_0.7' if p=='sim' else 'O1_0.5'
            pc=saved(p,s,'D-M',role,noisecond if target=='O1-M' else 'N',d)
            pt=saved(p,s,'D-M',testrole,noisecond if target=='O1-M' else 'N',d)
            for i in range(2):
                H=slice(i*half,(i+1)*half); L=slice((1-i)*half,(2-i)*half)
                w1=fit(pc[:,L],d['Y'][role][L]); u1,n=unitrisk(pt,d['Y'][testrole],w1,p)
                units[f'{target}__dir{i+1}__S1__s{s}']=u1
                rows.append(dict(target=target,seed=s,design=f'dir{i+1}',source='S1',k=-1,risk=np.average(u1,weights=n),weights=json.dumps(w1.tolist())))
                sims=[]
                for k in range(5):
                    xi=np.random.default_rng([3510,code,i,k]).standard_normal((half,21))
                    synth=(xn[H].astype('float64')+xi*np.sqrt(vh[1-i])).astype('float32')
                    pp=fw(synth); w2=fit(pp,yn[H]); u2,_=unitrisk(pt,d['Y'][testrole],w2,p); sims.append(u2)
                    rows.append(dict(target=target,seed=s,design=f'dir{i+1}',source='S2',k=k,risk=np.average(u2,weights=n),weights=json.dumps(w2.tolist())))
                    del pp
                units[f'{target}__dir{i+1}__S2__s{s}']=np.mean(sims,axis=0)
                log('E35',target,s,f'dir{i+1}',float(np.average(np.mean(sims,axis=0)-u1,weights=n)))
            del fw,pc,pt
            dump(rows,f'e35_{p}_rows_partial.csv')
    summary=[]
    for target in [t[0] for t in targets]:
        for direction in ('dir1','dir2','cross_mean'):
            dd=[]
            for s in range(5):
                vs=[units[f'{target}__{di}__S2__s{s}']-units[f'{target}__{di}__S1__s{s}'] for di in ('dir1','dir2')]
                dd.append(np.mean(vs,axis=0) if direction=='cross_mean' else vs[int(direction[-1])-1])
            a=np.stack(dd); lo,hi=boot(a,n,2026121402)
            summary.append(dict(target=target,design=direction,D=np.average(a.mean(0),weights=n),ci_lo=lo,ci_hi=hi,per_seed=json.dumps(np.average(a,weights=n,axis=1).tolist())))
    dump(summary,f'e35_{p}_summary.csv'); dump(rows,f'e35_{p}_rows.csv'); dump(split,f'e35_{p}_split.csv');dump(vrows,f'e35_{p}_vhat.csv')
    np.savez_compressed(OUT/f'e35_{p}_units.npz',**units)

FREQ=np.geomspace(1,50,79)
def ma(E,L,scale):
    # FIR convolution along time, with zero startup discarded for BOTH windows at index 24.
    z=lfilter(np.ones(L)/L,[1],E,axis=1)
    return ((z[:,24:]*scale)**2).mean()
def curve(E,scale):
    result=[]
    for f in [None,5.,40.]+list(FREQ):
        if f is None: z=E
        else:
            # Explicit state recurrence for every independent trajectory (zero initial state).
            a=np.exp(-2*np.pi*f/100); z=np.empty_like(E); state=np.zeros((len(E),7))
            for t in range(E.shape[1]):
                state=a*state+(1-a)*E[:,t]; z[:,t]=state
        result.append(((z[:,100:]*scale)**2).mean(axis=(1,2)))
    return np.stack(result)
def crossing(diff):
    pairs=np.flatnonzero(diff[:-1]*diff[1:]<0)
    ans=[]
    for i in pairs:
        q=-diff[i]/(diff[i+1]-diff[i]); ans.append(float(FREQ[i]*(FREQ[i+1]/FREQ[i])**q))
    return ans
def derived(a10,a25,b10,b25):
    wa=(a10-a25)/.06; wb=(b10-b25)/.06
    sa=a25-wa/25; sb=b25-wb/25; L=(wb-wa)/(sa-sb)
    return dict(r10_a=a10,r25_a=a25,r10_b=b10,r25_b=b25,S_a=sa,W_a=wa,S_b=sb,W_b=wb,L_star=L,
                f_cont=100/(np.pi*L),f_disc=100/(2*np.pi)*np.log((L+1)/(L-1)))
def e36(device):
    d=load_data('sim'); xc=noisy(d['X']['cal'],'sim','cal'); xt=noisy(d['X']['test'],'sim','test')
    fronts=[make_front(d,xc[g*10000:(g+1)*10000],'full')[0] for g in range(3)]
    rows=[]; weights=[]; units={}; ma_values={}
    for s in range(5):
        fw=Forward('sim',s,'D-S',d,device)
        rawc=saved('sim',s,'D-S','cal','O1_0.7',d); rawt=saved('sim',s,'D-S','test','O1_0.7',d)
        for g in range(3):
            ix=np.r_[g*10000:(g+1)*10000,30000:100000]
            pc=fw(transform(xc[ix],d,fronts[g])); pt=fw(transform(xt,d,fronts[g]))
            wa=fit(pc[:,:10000],d['Y']['cal'][ix[:10000]])
            wb=fit(rawc[:,ix[:10000]],d['Y']['cal'][ix[:10000]],budget=False)
            wn=fit(rawc[:,ix[:10000]],d['Y']['cal'][ix[:10000]])
            for cand,w in [('a',wa),('b',wb),('b_W1',wn)]: weights.append(dict(seed=s,group=g,cand=cand,weights=json.dumps(w.tolist()),sum=w.sum()))
            for role in ('pred','test'):
                yy=d['Y']['cal'][30000:] if role=='pred' else d['Y']['test']
                pa=pc[:,10000:] if role=='pred' else pt
                pb=rawc[:,30000:] if role=='pred' else rawt
                for cand,P,w in [('a',pa,wa),('b',pb,wb),('b_W1',pb,wn)]:
                    E=(combine(P,w)-yy).reshape(-1,1000,7)
                    for metric,scale in [('phys',d['ys']),('nmse',np.ones(7))]:
                        r10=ma(E,10,scale); r25=ma(E,25,scale)
                        ma_values[(role,s,g,cand,metric)]=(r10,r25)
                        rows.append(dict(role=role,seed=s,group=g,cand=cand,metric=metric,r10=r10,r25=r25))
                        # b_W1 is a sensitivity check; same test curves, skip prediction curves to save work.
                        if cand!='b_W1' or role=='test': units[f'{role}__s{s}__g{g}__{cand}__{metric}']=curve(E,scale)
            log('E36',s,g)
            del pc,pt
        del fw,rawc,rawt
        dump(rows,'e36_ma_partial.csv')
    dump(rows,'e36_ma.csv');dump(weights,'e36_weights.csv')
    predictions=[]; tests=[]; crossing_rows=[]
    for metric in ('phys','nmse'):
        for ref in ('b','b_W1'):
            for role in ('pred','test'):
                a=np.mean([ma_values[(role,s,g,'a',metric)] for s in range(5) for g in range(3)],axis=0)
                b=np.mean([ma_values[(role,s,g,ref,metric)] for s in range(5) for g in range(3)],axis=0)
                rec=derived(*a,*b)
                rec.update(role=role,ref=ref,metric=metric)
                if ref=='b' or role=='test':
                    cv={c:np.stack([np.mean([units[f'{role}__s{s}__g{g}__{c}__{metric}'] for g in range(3)],axis=0) for s in range(5)]) for c in ('a',ref)}
                    cross=crossing((cv['a']-cv[ref]).mean(axis=(0,2))[3:])
                    rec.update(f_emp=cross[0] if len(cross)==1 else np.nan,n_cross=len(cross))
                    for s in range(5):
                        cx=crossing((cv['a'][s]-cv[ref][s]).mean(1)[3:])
                        crossing_rows.append(dict(role=role,ref=ref,metric=metric,seed=s,frequencies=json.dumps(cx)))
                    if role=='test':
                        for fi,f in enumerate(('raw','5','40')):
                            va=cv['a'][:,fi]; vb=cv[ref][:,fi]
                            point=np.sqrt(va.mean())-np.sqrt(vb.mean()) if metric=='phys' else (va-vb).mean()
                            rng=np.random.default_rng(2026121403)
                            si=rng.integers(0,5,(10000,5)); ti=rng.integers(0,40,(10000,40))
                            aa=np.take_along_axis(va[si].mean(1),ti,axis=1).mean(1)
                            bb=np.take_along_axis(vb[si].mean(1),ti,axis=1).mean(1)
                            vals=np.sqrt(aa)-np.sqrt(bb) if metric=='phys' else aa-bb
                            per=np.sqrt(va.mean(1))-np.sqrt(vb.mean(1)) if metric=='phys' else (va-vb).mean(1)
                            tests.append(dict(metric=metric,ref=ref,f=f,diff=point,ci_lo=np.quantile(vals,.025),ci_hi=np.quantile(vals,.975),per_seed=json.dumps(per.tolist())))
                predictions.append(rec)
    dump(predictions,'e36_predictions_diagnostics.csv'); dump(tests,'e36_test.csv');dump(crossing_rows,'e36_crossings_perseed.csv')
    np.savez_compressed(OUT/'e36_curves.npz',**units)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['bench','e34_sim','e34_sarcos','e35','e35_sarcos','e36']);ap.add_argument('--device',default='cpu');a=ap.parse_args()
    if a.stage=='bench':
        d=load_data('sim');fw=Forward('sim',0,'D-M',d,a.device);t=time.time();fw(d['X']['cal'][:10000]);log('bench 5 models 10000 rows',time.time()-t)
    elif a.stage.startswith('e34_'):e34(a.stage[4:],a.device)
    elif a.stage=='e35':e35(a.device)
    elif a.stage=='e35_sarcos':e35(a.device,'sarcos')
    else:e36(a.device)
    forbidden=[m for m in sys.modules if m.startswith(('e2','e3'))]
    assert not forbidden, forbidden
    dump(FIT_DIAG,f'{a.stage}_optimizer.csv'); log('DONE',a.stage)
if __name__=='__main__': main()

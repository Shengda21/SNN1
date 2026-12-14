"""Independent V7 reconstruction. Only permitted frozen forward and environment are imported.
Run on server with nice 10 and OMP/MKL/OPENBLAS_NUM_THREADS=4. No original results are written.
"""
import os, sys, json, time, hashlib, re
from pathlib import Path
import numpy as np
from scipy.signal import lfilter

ROOT = Path(os.environ.get('SNN_ROOT') or Path(__file__).resolve().parents[2])
OUT = ROOT/'results/verify/V7'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT/'code'))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def raw(path):
    z=np.load(path)
    return np.concatenate([z[k] for k in ('q','qd','qdd')],axis=-1), z['tau']

def standard_data():
    xt,yt=raw(ROOT/'data_sim/train_N.npz')
    xm=xt.reshape(-1,21).mean(0); xs=xt.reshape(-1,21).std(0)+1e-8
    ym=yt.reshape(-1,7).mean(0); ys=yt.reshape(-1,7).std(0)+1e-8
    def load(path):
        x,y=raw(path)
        return ((x-xm)/xs).astype('float32'), ((y-ym)/ys).astype('float32')
    train=((xt-xm)/xs).astype('float32')
    return train,ym,ys,load

def noisy(x,seed):
    mask=np.r_[np.ones(14,dtype='float32'),np.zeros(7,dtype='float32')]
    return x + np.random.default_rng(seed).standard_normal(x.reshape(-1,21).shape).astype('float32').reshape(x.shape)*0.7*mask

def diffvar(x):
    d=(x[:,1:].astype('float64')-x[:,:-1].astype('float64')).reshape(-1,21)
    return (np.mean(d*d,0)-np.mean(d,0)**2)/2

def model_predict(name,x,ym,ys):
    import torch
    from common.models import SNN,MLP
    p=ROOT/'runs25/sim'/name
    cfg=json.loads((p/'config.json').read_text())
    m=MLP(21,7) if cfg['surrogate']=='none' else SNN(21,7,hidden=cfg.get('hidden',128),surrogate=cfg['surrogate'],width=cfg['width'],learnable_width=cfg['learnable_width'])
    m.load_state_dict(torch.load(p/'model.pt',map_location='cpu',weights_only=True)); m.eval()
    x=np.asarray(x,'float32').reshape(-1,21)
    out=[]
    with torch.inference_mode():
        for i in range(0,len(x),4096):
            out.append(m(torch.from_numpy(x[i:i+4096]))[-1].numpy())
    pred=np.concatenate(out).astype('float64')
    lim=np.array([87,87,87,87,12,12,12])
    return np.clip(pred,(-lim-ym)/ys,(lim-ym)/ys)

def bank(names,x,ym,ys):
    return np.stack([model_predict(n,x,ym,ys) for n in names])

def combine(p,w):
    return np.einsum('m,mnd->nd',w,p)

def risk(pred,y):
    return ((pred.reshape(y.shape)-y.astype('float64'))**2).mean((1,2))

def native_psd(e,ys):
    # Welch from individual windowed FFTs, periodic Hann; no detrending.
    e=e[:,100:]
    window=0.5-0.5*np.cos(2*np.pi*np.arange(256)/256)
    seg=np.stack([e[:,i:i+256] for i in range(0,e.shape[1]-255,128)],axis=1)
    fft=np.fft.rfft(seg*window[None,None,:,None],axis=2)
    ps=(fft.real**2+fft.imag**2)/(100*np.sum(window**2))
    ps[:,:,1:-1]*=2
    ps=ps.mean(1)
    return {'nmse':ps.mean(2),'phys':(ps*ys[None,None,:]**2).mean(2)}

def curves(e,ys):
    fgrid=np.r_[5.,40.,np.geomspace(1,50,79)]
    ans={k:[] for k in ('phys','nmse')}
    for fc in fgrid:
        a=np.exp(-2*np.pi*fc/100)
        z=lfilter([1-a],[1,-a],e,axis=1)[:,100:]
        ans['nmse'].append((z*z).mean((1,2)))
        ans['phys'].append(((z*ys)**2).mean((1,2)))
    return {k:np.array(v) for k,v in ans.items()}

def audit():
    evidence={}
    log=(ROOT/'logs/e39_eval.log').read_text()
    first=log.splitlines()[0]
    checks={}
    for f,h in re.findall(r'([\w.]+)=([0-9a-f]{64})',first):
        checks[f]={'logged':h,'current':sha(ROOT/'code'/f)}
    for line in log.splitlines()[1:3]:
        for f,h in re.findall(r'([\w.]+)=([0-9a-f]{64})',line):
            p=ROOT/('data_sim_e39' if line.startswith('DATA ') else 'results/sim')/f
            checks[f]={'logged':h,'current':sha(p)}
    checks['e39_lock.md']={'logged':first.split()[2],'current':sha(ROOT/'prereg/e39_lock.md')}
    evidence['hashes']=checks
    evidence['e39_log']={'start':log.count('START '),'end':log.count('END '),'done':log.count('E39_EVAL_DONE')}
    cl=[]
    for p in sorted((ROOT/'logs').glob('e39cl_ho_*.log')):
        s=p.read_text(); cl.append({'file':p.name,'done':s.count('E39CL_DONE'),'traceback':'Traceback' in s,'first':s.splitlines()[0]})
    evidence['cl_logs']=cl
    evidence['cl_lock_sha']=sha(ROOT/'prereg/e39cl_lock.md')
    evidence['cl_current_hashes']={f:sha(ROOT/'code'/f) for f in ['e39cl_closedloop.py','e39cl_launch.sh','e39cl_holdout.env','e39cl_analyze.py','e39cl_stats.py','e39cl_seed_audit.py']}
    evidence['cl_metadata']=[json.loads(p.read_text()) for p in sorted((ROOT/'results/sim/e39cl_holdout_parts').glob('*_meta.json'))]
    evidence['stat_times']={str(p.relative_to(ROOT)):{'mtime':p.stat().st_mtime,'ctime':p.stat().st_ctime} for p in [ROOT/'prereg/e39_lock.md',ROOT/'prereg/e39cl_lock.md',ROOT/'logs/e39_eval.log',ROOT/'results/sim/e39_front_locked.npz',ROOT/'results/sim/e39_lf_locked.npz']}
    # Independent reference re-sampling is expressly permitted by the task.
    from sim.panda_env import PandaSim,sample_reference
    sim=PandaSim(str(ROOT/'mujoco_menagerie/franka_emika_panda'),0.)
    def refs(seed,n):
        rng=np.random.default_rng(seed)
        return [sample_reference(rng,lo=sim.lo,hi=sim.hi) for _ in range(n)]
    def rh(r):
        return hashlib.sha256(b''.join(np.asarray(r['params'][k],dtype='float64').tobytes() for k in ('A','f','ph','c'))).hexdigest()
    def ph(r):
        return hashlib.sha256(np.asarray(r['q'],dtype='float64').tobytes()).hexdigest()
    # Counts from raw role arrays, not the original audit's computed outputs.
    old=[]
    for sd,name in [(100,'train_N'),(200,'dev_N'),(300,'cal_N'),(400,'test_N'),(500,'closed_refs')]:
        z=np.load(ROOT/'data_sim'/(name+'.npz')); key='q' if 'q' in z else 'ref_q'
        old.extend(refs(sd,len(z[key])))
    old+=refs(70001,40)
    op=refs(71001,40); closed=refs(85001,30)
    for label,new,previous in [('open',op,old+closed),('closed',closed,old+op)]:
        evidence[label+'_reference']={'n_previous':len(previous),'duplicates_params':len(set(map(rh,new))&set(map(rh,previous))), 'duplicates_paths':len(set(map(ph,new))&set(map(ph,previous))), 'n_unique':len(set(map(rh,new))), 'min_start_sup':min(np.max(abs(r['q'][0]-p['q'][0])) for r in new for p in previous)}
    evidence['open_reference']['min_path_sup']=min(np.max(abs(r['q']-p['q'])) for r in op for p in old+closed)
    z=np.load(ROOT/'data_sim_e39/test_N.npz')
    evidence['open_reference']['raw_ref_max_abs']=float(abs(np.stack([r['q'] for r in op])-z['ref_q']).max())
    evidence['closed_reference']['q0_meta_max_abs']=float(abs(np.stack([r['q'][0] for r in closed])-np.array(evidence['cl_metadata'][0]['q0'])).max())
    (OUT/'audit.json').write_text(json.dumps(evidence,indent=2,default=float))

def compute():
    import torch
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    t=time.time(); train,ym,ys,load=standard_data()
    cal,ycal=load(ROOT/'data_sim/cal_N.npz'); calp,_=load(ROOT/'data_sim/cal_P1.npz')
    test,ytest=load(ROOT/'data_sim_e39/test_N.npz'); p1,yp1=load(ROOT/'data_sim_e39/test_P1.npz')
    calo=noisy(cal,29000); testo=noisy(test,[71101,7000,0])
    base=diffvar(train); mu=train.reshape(-1,21).astype('float64').mean(0)
    vv={label:np.maximum(diffvar(x)-base,0) for label,x in [('N',cal),('P1',calp),('O1-M',calo)]}
    np.savez(OUT/'variance.npz',base=base,**vv)
    L=np.load(ROOT/'results/sim/e39_front_locked.npz'); LF=np.load(ROOT/'results/sim/e39_lf_locked.npz'); B=np.load(ROOT/'results/sim/e36_locked.npz')
    for s in range(5):
        dst=OUT/f'forward_s{s}.npz'
        if dst.exists(): continue
        names=[f'ds_sigmoid_s{s}_m{i}' for i in range(5)]+[f'dm_{k}_s{s}' for k in ['atan','sigmoid','ste','triangular','sre']]
        result={}
        for cond,x,y in [('P1',p1,yp1),('orig_O1_0.70',testo,ytest),('pr21_0.50',None,ytest),('pr21_0.70',None,ytest)]:
            if x is None:
                rho=float(cond.split('_')[1]); xi=np.random.default_rng([71101,99999]).standard_normal(test.shape)
                x=(test.astype('float64')+rho*xi).astype('float32')
            p=bank(names,x,ym,ys)
            for di,dn in enumerate(['D-S','D-M']):
                pp=p[di*5:di*5+5]
                for rule in ['W0','Wc','W1']:
                    w=L[f'W__{cond}__none__s{s}__{dn}__{rule}']
                    result[f'front__{cond}__none__{dn}__{rule}']=risk(combine(pp,w),y)
                if cond in ['P1','orig_O1_0.70']:
                    target='P1' if cond=='P1' else 'O1-M'
                    for src,keys in {'S0':['A:S0','B:S0'],'S1':['A:S1','B:S1'],'S2':[f'{h}:S2x:{k}' for h in 'AB' for k in range(5)],'S2d':[f'{h}:S2xd:{k}' for h in 'AB' for k in range(5)]}.items():
                        rr=[risk(combine(pp,LF[f'W__{target}__{key}__s{s}__{dn}__W1']),y) for key in keys]
                        result[f'lf__{target}__{dn}__{src}']=np.mean(rr,0)
            if cond.startswith('pr21'):
                H=[5,6,8,9]
                for group,ids in [('H',H),('H+STE',H+[7]),('H+new_m0',H+[0])]:
                    w=L[f'W__{cond}__none__s{s}__E32:{group}__W1']
                    result[f'e32__{cond}__{group}']=risk(combine(p[ids],w),y)
            if cond=='orig_O1_0.70':
                raw_test=p[:5].copy()
        for front in ['full','full_diff','oracle']:
            Kt=L[f'Kt__orig_O1_0.70__{front}']; xf=mu+(testo.reshape(-1,21).astype('float64')-mu)@Kt
            p=bank(names,xf,ym,ys)
            for di,dn in enumerate(['D-S','D-M']):
                w=L[f'W__orig_O1_0.70__{front}__s{s}__{dn}__W1']
                result[f'front__orig_O1_0.70__{front}__{dn}__W1']=risk(combine(p[di*5:di*5+5],w),ytest)
        for phase,x,y,nT in [('pred',calo[30:],ycal[30:],70),('test',testo,ytest,40)]:
            praw=bank(names[:5],x,ym,ys) if phase=='pred' else raw_test
            for g in range(3):
                Kt=B[f'Kt__g{g}']; xf=mu+(x.reshape(-1,21).astype('float64')-mu)@Kt
                pest=bank(names[:5],xf,ym,ys)
                for cand,pp in [('DS_W0',praw),('DS_null_W1',praw),('DS_est_W1',pest)]:
                    w=B[f'W__s{s}__g{g}__{cand}']; e=combine(pp,w).reshape(nT,1000,7)-y.astype('float64')
                    ps=native_psd(e,ys)
                    for metric,v in ps.items(): result[f'psd__{phase}__g{g}__{cand}__{metric}']=v
                    if phase=='test':
                        for metric,v in curves(e,ys).items(): result[f'curve__g{g}__{cand}__{metric}']=v
        np.savez_compressed(dst,**result)
        print('FORWARD_SEED_DONE',s,'seconds',round(time.time()-t,2),flush=True)

if __name__=='__main__':
    if sys.argv[-1]=='audit': audit()
    else: compute()

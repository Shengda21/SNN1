"""V1 independent recomputation. No experiment-analysis modules imported.
Original SNN constructor is used ONLY in the explicitly requested initialization check.
Data normalization/noise/forward/risk/optimization/bootstrap are implemented here.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_v] = '4'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize

SUR = ['atan', 'sigmoid', 'ste', 'triangular', 'sre']
BASE = Path(os.environ.get('SNN_ROOT') or Path(__file__).resolve().parents[2])

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def data(platform):
    if platform == 'sim':
        raw = {}
        units = {}
        for role in ['train', 'dev', 'cal', 'test']:
            with np.load(BASE/'data_sim'/f'{role}_N.npz') as z:
                x = np.concatenate([z[k] for k in ['q', 'qd', 'qdd']], axis=2)
                raw[role] = (x.reshape(-1, 21), z['tau'].reshape(-1, 7))
                units[role] = np.repeat(np.arange(x.shape[0]), x.shape[1])
        checks = {'role_sizes': {r: len(v[0]) for r,v in raw.items()}}
    else:
        def mat(f):
            z = loadmat(BASE/f)
            return np.asarray(z[next(k for k in z if not k.startswith('_'))], dtype=np.float64)
        tr, te = mat('sarcos_inv.mat'), mat('sarcos_inv_test.mat')
        idx = np.random.default_rng(2025).permutation(len(tr))
        split = {'train':idx[:35588], 'dev':idx[35588:40036], 'cal':idx[40036:]}
        raw = {r:(tr[i,:21],tr[i,21:]) for r,i in split.items()}
        raw['test'] = (te[:,:21],te[:,21:])
        units = {r:np.arange(len(v[0]))//100 for r,v in raw.items()}
        manifest = json.loads((BASE/'runs_frozen/sarcos_split_manifest.json').read_text())
        checks = {'role_sizes':{r:len(v[0]) for r,v in raw.items()},
                  'manifest_match':all(np.array_equal(v,manifest['rows'][r]) for r,v in split.items()),
                  'train_dev_cal_disjoint':len(set(np.concatenate(list(split.values())))) == len(tr)}
    xm, xs = raw['train'][0].mean(0), raw['train'][0].std(0)+1e-8
    ym, ys = raw['train'][1].mean(0), raw['train'][1].std(0)+1e-8
    X = {r:((v[0]-xm)/xs).astype('float32') for r,v in raw.items()}
    Y = {r:((v[1]-ym)/ys).astype('float32').astype('float64') for r,v in raw.items()}
    checks.update({'y_mean':ym.tolist(),'y_std':ys.tolist(),
                   'unit_counts':{r:np.bincount(u).tolist() for r,u in units.items()},
                   'label_hashes':{r:digest(y) for r,y in Y.items()}})
    # Detect exact duplicate trajectory/row inputs between roles without trusting role names.
    sets = {}
    for r,(x,y) in raw.items():
        if platform == 'sim':
            sets[r] = {digest(x[units[r]==u]) for u in np.unique(units[r])}
        else:
            sets[r] = {digest(row) for row in np.concatenate([x,y],axis=1)}
    checks['exact_cross_role_duplicates'] = {a+'/'+b:len(sets[a]&sets[b]) for a,b in [('train','cal'),('train','test'),('cal','test'),('dev','test')]}
    return X,Y,units,ym,ys,checks

def noisy(x, role, rho, platform):
    seed = {'cal':22000,'test':33000}[role] + round(rho*10000)
    noise = np.random.default_rng(seed).standard_normal(x.shape).astype('float32') * rho
    if platform == 'sim':
        noise[:,14:] = 0
    return x+noise

def solve(p, y):
    # p [members, rows, joints]; objective and derivatives from flattened raw arrays.
    a = p.reshape(len(p),-1)
    phi, g = a@a.T/a.shape[1], a@y.ravel()/a.shape[1]
    m = len(p)
    def opt(equal):
        cons = {'type':'eq' if equal else 'ineq',
                'fun':(lambda w:w.sum()-1) if equal else (lambda w:1-w.sum()),
                'jac':(lambda w:np.ones(m)) if equal else (lambda w:-np.ones(m))}
        res = minimize(lambda w:w@phi@w-2*g@w, np.ones(m)/m,
                       jac=lambda w:2*(phi@w-g), bounds=[(0,1)]*m,
                       constraints=cons, method='SLSQP',
                       options={'ftol':1e-14,'maxiter':2000})
        if not res.success:
            raise RuntimeError(res.message)
        w = res.x
        # Refine the support selected by SLSQP, then certify full KKT conditions.
        active = np.flatnonzero(w>1e-8)
        if not len(active):
            assert not equal
            residual = float(np.maximum(g,0).max())
            assert residual < 1e-7
            return np.zeros(m),residual
        h = phi[np.ix_(active,active)]
        boundary = equal or w.sum()>1-1e-8
        if boundary:
            k = np.block([[h,np.ones((len(active),1))],[np.ones((1,len(active))),np.zeros((1,1))]])
            coeff = np.linalg.lstsq(k,np.r_[g[active],1.],rcond=None)[0][:-1]
        else:
            coeff = np.linalg.lstsq(h,g[active],rcond=None)[0]
        refined = np.zeros(m); refined[active] = coeff
        if coeff.min()>=-1e-12 and (boundary or refined.sum()<=1+1e-12):
            w = np.maximum(refined,0)
        grad = phi@w-g
        lam = -float(np.mean(grad[w>1e-8])) if boundary else 0.
        residual = max(float(np.max(np.abs((grad+lam)[w>1e-8]))),
                       float(np.max(np.maximum(-(grad+lam),0))),
                       max(0.,-lam) if not equal else 0.,
                       abs(w.sum()-1) if equal else max(0.,w.sum()-1))
        assert residual < 1e-7, residual
        return w,residual
    u,k0 = opt(True); v,k1 = opt(False)
    q = u@phi@u
    raw = float(u@g/q) if q>1e-12 else 1.
    c = float(np.clip(raw,0,1))
    weights = {'W0':u,'Wc':c*u,'W1':v}
    rc = {r:float(np.mean((np.einsum('m,mnd->nd',w,p)-y)**2)) for r,w in weights.items()}
    assert rc['W1']<=rc['Wc']+1e-8 and rc['Wc']<=rc['W0']+1e-8
    return weights, {'c':c,'c_raw':raw,'q_cal':float(q),'kkt0':k0,'kkt1':k1,'cal_risks':rc}

def evaluate(p,y,units,weights):
    starts = np.r_[0,np.flatnonzero(np.diff(units))+1]
    n = np.diff(np.r_[starts,len(y)])
    out = {}
    for rule,w in weights.items():
        perrow = np.mean((np.einsum('m,mnd->nd',w,p)-y)**2,axis=1)
        out[rule] = np.add.reduceat(perrow,starts)/n
    return out,n

def bootstrap(values,n,reps,seed):
    # Each replicate explicitly draws five seeds and U units with replacement.
    # All contrasts in a replicate share the SAME seed and unit indices.
    rng = np.random.default_rng(seed)
    sims = {k:np.empty(reps) for k in values}
    for b in range(reps):
        si = rng.integers(0,5,5)
        ui = rng.integers(0,len(n),len(n))
        for k,z in values.items():
            sims[k][b] = np.average(z[np.ix_(si,ui)].mean(0),weights=n[ui])
    return {k:{'point':float(np.average(z.mean(0),weights=n)),
               'ci':np.quantile(sims[k],[.025,.975]).tolist(),
               'seed_values':np.average(z,axis=1,weights=n).tolist(),
               'prob_positive':float(np.mean(sims[k]>0))} for k,z in values.items()}

def forward_independent(state, x):
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        x = torch.as_tensor(x,dtype=torch.float32)
        mem = [torch.zeros((len(x),128)) for _ in range(4)]+[torch.zeros((len(x),7))]
        for _ in range(5):
            signal = x
            for j,prefix in enumerate(['lif1','lif2','lif3','li4','li5']):
                cur = F.linear(signal,state[f'fc{j+1}.weight'],state[f'fc{j+1}.bias'])
                mem[j] = state[f'{prefix}.beta'].clamp(0,1)*mem[j]+cur
                if j<3:
                    spike = (mem[j]>state[f'{prefix}.thr']).float()
                    mem[j] = mem[j]-spike*state[f'{prefix}.thr']
                    signal = spike if j<2 else torch.tanh(mem[j])
                else:
                    signal = mem[j]
        return mem[-1].numpy()

def init_check(platform,names):
    import torch
    # Sole original-code import: model CONSTRUCTION, explicitly authorized by V1.4.
    sys.path.insert(0,str(BASE/'code'))
    from common.models import SNN
    torch.set_num_threads(4)
    records = []
    for name in names:
        cfg = json.loads((BASE/'runs25'/platform/name/'config.json').read_text())
        seed = cfg['seed']
        torch.manual_seed(seed)
        model = SNN(21,7,surrogate=cfg['surrogate'],width=cfg['width'])
        h = hashlib.sha256()
        for k,v in model.state_dict().items():
            h.update(k.encode());h.update(v.detach().numpy().tobytes())
        gen = torch.Generator().manual_seed(seed)
        hb = hashlib.sha256()
        nt = 80000 if platform=='sim' else 35588
        for _ in range(3):
            ix = torch.randperm(nt,generator=gen).numpy()[:(nt//512)*512]
            hb.update(ix.astype('int64').tobytes())
        records.append({'member':name,'seed':seed,'width':cfg['width'],'init_hash':h.hexdigest(),'batch_hash_3epochs':hb.hexdigest()})
    return records

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--boot',type=int,default=20000)
    args=ap.parse_args();outdir=Path(args.out);outdir.mkdir(parents=True,exist_ok=True)
    import torch
    torch.set_num_threads(4)
    for platform,rhos,strong in [('sim',[.7,1.0],'sigmoid'),('sarcos',[.5,.7],'triangular')]:
        X,Y,unit,ym,ys,checks = data(platform)
        names = [f'dm_{s}_s{k}' for k in range(5) for s in SUR]+[f'ds_{strong}_s{k}_m{i}' for k in range(5) for i in range(5)]
        runs=BASE/'runs25'/platform
        report={'platform':platform,'data':checks,'initialization':init_check(platform,names),'conditions':{}}
        mu=X['train'].astype(float).mean(0);cov=np.cov(X['train'].astype(float).T);vtr=X['train'].astype(float).var(0)
        for ci,rho in enumerate(rhos):
            cond=['O1-M','O1-H'][ci];label=f'O1_{rho}'
            result={'groups':[],'prediction_checks':[],'noise':{}}
            groups=[]
            for k in range(5):
                dm=[f'dm_{s}_s{k}' for s in SUR]
                h=[x for x in dm if '_ste_' not in x]
                groups.extend([(k,'D-S',[f'ds_{strong}_s{k}_m{i}' for i in range(5)]),(k,'D-M',dm),(k,'H',h)])
                groups.extend((k,f'new_m{i}',h+[f'ds_{strong}_s{k}_m{i}']) for i in range(5))
                groups.append((k,'latin',[f'dm_{s}_s{(k+j)%5}' for j,s in enumerate(SUR)]))
            P={};P5={};xn={}
            xc=noisy(X['cal'],'cal',rho,platform)
            vest=np.maximum(xc.astype(float).var(0)-vtr,0)
            front=np.linalg.solve((cov+np.diag(vest)).T,cov.T).T
            result['frontend']={'estimated_noise_variance':vest.tolist(),'matrix_hash':digest(front)}
            for role in ['cal','test']:
                xn[role]=noisy(X[role],role,rho,platform)
                xhat=(mu+(xn[role].astype(float)-mu)@front.T).astype('float32')
                result['noise'][role]={'input_hash':digest(xn[role]),'seed':(22000 if role=='cal' else 33000)+round(rho*10000),
                    'noise_std':(xn[role]-X[role]).std(0).tolist()}
                P[role]=np.stack([np.load(runs/name/f'pred_{role}_{label}.npy').astype(float) for name in names])
                P5[role]=np.stack([np.load(runs/name/f'pred_{role}_{label}__wfe.npy').astype(float) for name in names])
                assert P[role].shape==(50,len(Y[role]),7) and np.isfinite(P[role]).all()
                sample=np.unique(np.r_[np.linspace(0,len(Y[role])-1,32,dtype=int),0,99,100,len(Y[role])-1])
                for j,name in enumerate(names):
                    state=torch.load(runs/name/'model.pt',map_location='cpu',weights_only=True)
                    for variant,x,p in [('raw',xn[role],P[role]),('wfe',xhat,P5[role])]:
                        pred=forward_independent(state,x[sample])
                        err=np.abs(pred-p[j,sample])
                        result['prediction_checks'].append({'member':name,'role':role,'variant':variant,'n_sample':len(sample),'max_abs':float(err.max()),'mean_abs':float(err.mean())})
                if platform=='sim':
                    lim=np.array([87,87,87,87,12,12,12]);lo=(-lim-ym)/ys;hi=(lim-ym)/ys
                    result[f'clipped_{role}']=int(np.sum((P[role]<lo)|(P[role]>hi)))
                    P[role]=np.clip(P[role],lo,hi);P5[role]=np.clip(P5[role],lo,hi)
            unitrisk={}
            for k,kind,members in groups:
                idx=[names.index(m) for m in members]
                weights,fit=solve(P['cal'][idx],Y['cal'])
                risks,n=evaluate(P['test'][idx],Y['test'],unit['test'],weights)
                # Perturb test labels and execute full fit->evaluate path again.
                shuffled=Y['test'][np.random.default_rng(581731).permutation(len(Y['test']))]
                weights2,fit2=solve(P['cal'][idx],Y['cal'])
                permrisk,_=evaluate(P['test'][idx],shuffled,unit['test'],weights2)
                isolation=all(np.array_equal(weights[r],weights2[r]) for r in weights) and fit['c']==fit2['c']
                assert isolation
                record={'seed':k,'kind':kind,'members':members,**fit,'weights':{r:w.tolist() for r,w in weights.items()},
                    'risks':{r:float(np.average(v,weights=n)) for r,v in risks.items()},'isolation_exact':isolation,
                    'permuted_test_R0':float(np.average(permrisk['W0'],weights=n))}
                if kind in ['D-S','D-M']:
                    ww,ff=solve(P5['cal'][idx],Y['cal']);rr,_=evaluate(P5['test'][idx],Y['test'],unit['test'],ww)
                    record['W5']=float(np.average(rr['W1'],weights=n));record['W5_weights']=ww['W1'].tolist()
                result['groups'].append(record);unitrisk[(k,kind)]=risks
            vals={}
            for r in ['W0','Wc','W1']:
                S=np.stack([unitrisk[k,'D-S'][r] for k in range(5)]);M=np.stack([unitrisk[k,'D-M'][r] for k in range(5)])
                vals['R_S_'+r]=S;vals['R_M_'+r]=M;vals['Delta_'+r]=S-M
                vals['J_'+r]=np.stack([unitrisk[k,'H'][r]-unitrisk[k,'D-M'][r] for k in range(5)])
                for i in range(5):
                    vals[f'new_m{i}_J_'+r]=np.stack([unitrisk[k,'H'][r]-unitrisk[k,f'new_m{i}'][r] for k in range(5)])
                vals['latin_R_'+r]=np.stack([unitrisk[k,'latin'][r] for k in range(5)])
            vals['G_c']=vals['Delta_W0']-vals['Delta_Wc'];vals['G_w']=vals['Delta_Wc']-vals['Delta_W1']
            vals['STE_minus_new_m0_J1']=vals['J_W1']-vals['new_m0_J_W1']
            vals['new_mean_J_W1']=np.mean([vals[f'new_m{i}_J_W1'] for i in range(5)],axis=0)
            result['identity_max_abs']=float(np.max(np.abs(vals['Delta_W0']-vals['Delta_W1']-vals['G_c']-vals['G_w'])))
            result['summary']=bootstrap(vals,n,args.boot,981702+ci+(0 if platform=='sim' else 100))
            # Larger independent run for the borderline significance claim only.
            if platform=='sim' and ci==0:
                result['borderline_sensitivity']=bootstrap({'Delta_Wc':vals['Delta_Wc'],'G_w':vals['G_w']},n,100000,777193)
            np.savez(outdir/f'V1_{platform}_{cond}_unitrisk.npz',n=n,**vals)
            report['conditions'][cond]=result
            print(platform,cond,{k:result['summary'][k] for k in ['Delta_W0','Delta_Wc','Delta_W1','G_c','G_w','J_W1','new_m0_J_W1']},flush=True)
            (outdir/f'V1_{platform}.json').write_text(json.dumps(report,indent=2))
            del P,P5
    (outdir/'V1_run_meta.json').write_text(json.dumps({'bootstrap_reps':args.boot,'numpy':np.__version__,'torch':torch.__version__,'python':sys.version,'threads':4,'gpu_used':False},indent=2))

if __name__=='__main__':main()

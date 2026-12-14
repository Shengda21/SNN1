"""Independent E37 audit. No project imports; CPU only; never accesses E38.

Data/architecture conventions: frozen loader docstrings and supplied E37 plan.
Optimizers: scipy SLSQP (W0), scipy NNLS (W1); no original solver/moments.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '4'
import json, csv, itertools, math, time
from pathlib import Path
import numpy as np
import torch
from scipy.io import loadmat
from scipy.optimize import minimize, nnls
from scipy.stats import t as student_t

torch.set_num_threads(4)
BASE = Path(os.environ.get('SNN_ROOT') or Path(__file__).resolve().parents[2])
OUT = BASE/'results'/'verify'/'V4'
OUT.mkdir(parents=True, exist_ok=True)
THETAS = (0.8, 1.0, 1.2)
ROWS = {}
def emit(name, row): ROWS.setdefault(name, []).append(row)
def readj(path): return json.loads(Path(path).read_text())
def flush():
    for name, rows in ROWS.items():
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (OUT / (name+'.csv')).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print('saved', {k:len(v) for k,v in ROWS.items()}, flush=True)

def rawdata(platform):
    if platform == 'sim':
        raw = {}
        for role in ('train','dev','cal','test'):
            with np.load(BASE/'data_sim'/f'{role}_N.npz') as z:
                raw[role] = (np.concatenate([z[k] for k in ('q','qd','qdd')], axis=2).reshape(-1,21), z['tau'].reshape(-1,7))
        split_ok = True
    else:
        def mat(name):
            a=loadmat(BASE/name); return np.asarray(next(v for k,v in a.items() if not k.startswith('_')), dtype=np.float64)
        tr,te=mat('sarcos_inv.mat'),mat('sarcos_inv_test.mat')
        perm=np.random.default_rng(2025).permutation(len(tr))
        inds={'train':perm[:35588], 'dev':perm[35588:40036], 'cal':perm[40036:]}
        manifest=readj(BASE/'runs_frozen/sarcos_split_manifest.json')
        split_ok=all(np.array_equal(inds[r],manifest['rows'][r]) for r in inds)
        assert split_ok
        raw={r:(tr[ix,:21],tr[ix,21:]) for r,ix in inds.items()}; raw['test']=(te[:,:21],te[:,21:])
        assert len(set(inds['train']) & set(inds['cal'])) == 0
        assert len(set(inds['dev']) & set(inds['cal'])) == 0
    xm=raw['train'][0].mean(0); xs=raw['train'][0].std(0)+1e-8
    ym=raw['train'][1].mean(0); ys=raw['train'][1].std(0)+1e-8
    X={r:((v[0]-xm)/xs).astype('float32') for r,v in raw.items()}
    Y={r:((v[1]-ym)/ys).astype('float32') for r,v in raw.items()}
    emit('data',dict(platform=platform,split_manifest_match=split_ok,**{f'n_{r}':len(v) for r,v in Y.items()},standardization='train only; ddof=0; std+1e-8; cast float32',y_std=json.dumps(ys.tolist())))
    return X,Y,ym,ys

def init_weights(seed,theta):
    # Independent generic dense graph. All default Linear draws precede Xavier draws.
    torch.manual_seed(seed)
    sizes=(21,128,128,128,128,7)
    layers=[torch.nn.Linear(a,b) for a,b in zip(sizes[:-1],sizes[1:])]
    p={}
    for i,layer in enumerate(layers,1):
        torch.nn.init.xavier_uniform_(layer.weight); torch.nn.init.zeros_(layer.bias)
        p[f'fc{i}.weight']=layer.weight; p[f'fc{i}.bias']=layer.bias
        prefix=f'lif{i}' if i<=3 else f'li{i}'
        p[prefix+'.beta']=torch.nn.Parameter(torch.full((sizes[i],),0.9))
        p[prefix+'.thr']=torch.nn.Parameter(torch.full((sizes[i],),float(theta if i==3 else 1)))
    return p

def spike(v,family):
    # Surrogate via primitive's derivative, not the original custom backward.
    if family == 'ste': primitive=v
    else: primitive=torch.where(v < -0.5, -torch.ones_like(v)*0.25,
                 torch.where(v > 0.5,torch.ones_like(v)*0.25,v-v*v.abs()))
    return (v>0).to(v.dtype)+(primitive-primitive.detach())

def network(x,p,family,detach=False,trace=False):
    state=[torch.zeros(len(x),128) for _ in range(4)]+[torch.zeros(len(x),7)]
    outputs=[]; pre3=[]
    for step in range(5):
        signal=x
        for i in range(5):
            idx=i+1; prefix=f'lif{idx}' if idx<=3 else f'li{idx}'
            cur=torch.nn.functional.linear(signal,p[f'fc{idx}.weight'],p[f'fc{idx}.bias'])
            pre=state[i]*p[prefix+'.beta'].clamp(0,1)+cur
            if i<3:
                s=spike(pre-p[prefix+'.thr'],family)
                state[i]=pre-(s.detach() if detach else s)*p[prefix+'.thr']
                signal=s if i<2 else torch.tanh(state[i])
                if i==2: pre3.append(pre)
            else:
                state[i]=pre; signal=pre
        outputs.append(state[-1])
    return torch.stack(outputs),pre3

def local_checks(platform,X,Y):
    ix=torch.randperm(len(X['train']),generator=torch.Generator().manual_seed(0))[:512]
    x=torch.tensor(X['train'][ix]); y=torch.tensor(Y['train'][ix])
    for family,theta,det in itertools.product(('ste','tri'),THETAS,(False,True)):
        p=init_weights(0,theta)
        pred,pre=network(x,p,family,det)
        loss=((pred-y[None])**2).mean(); loss.backward()
        # Isolated third reset on actual first-batch integrated voltages.
        z=torch.stack([v.detach() for v in pre]).requires_grad_(); thr=p['lif3.thr'].detach()
        s=spike(z-thr,family); post=z-(s.detach() if det else s)*thr
        deriv=torch.autograd.grad(post.sum(),z)[0]
        analytic=torch.ones_like(z) if det else 1-thr*(torch.ones_like(z) if family=='ste' else (1-(z-thr).abs()/0.5).clamp(min=0))
        row=dict(platform=platform,family=family,theta=theta,detach=det,loss=float(loss.detach()),derivative_mean=float(deriv.mean()),derivative_min=float(deriv.min()),derivative_max=float(deriv.max()),derivative_error=float((deriv-analytic).abs().max()))
        for i in range(1,6):
            row[f'grad_fc{i}']=math.sqrt(sum(float((p[f'fc{i}.{k}'].grad.double()**2).sum()) for k in ('weight','bias')))
        row['grad_thr3']=float(p['lif3.thr'].grad.norm())
        if not det:
            log=readj(BASE/'runs'/platform/f'w37_{family}_t{theta:.1f}_s0'/'e37_log.json')
            row['loss_log_delta']=row['loss']-log['first_batch_loss']
            row['max_fc_norm_log_delta']=max(abs(row[f'grad_fc{i}']-log['grad_first_batch'][f'fc{i}']) for i in range(1,6))
            # First Adam step must move the later parameters even with zero fc1..fc3.
            before={k:v.detach().clone() for k,v in p.items()}
            opt=torch.optim.Adam(list(p.values()),lr=0.001)
            torch.nn.utils.clip_grad_norm_(list(p.values()),1.0); opt.step()
            for i in range(1,6): row[f'update_fc{i}']=max(float((p[f'fc{i}.{k}']-before[f'fc{i}.{k}']).abs().max().detach()) for k in ('weight','bias'))
            row['update_thr3']=float((p['lif3.thr']-before['lif3.thr']).abs().max().detach())
        emit('local',row)

def mean_ci(values):
    a=np.asarray(values,dtype=float); n=len(a)
    # Enumerate all seed bootstrap resamples (3125 for n=5), no RNG Monte Carlo.
    if n>1:
        b=np.array([a[list(ix)].mean() for ix in itertools.product(range(n),repeat=n)])
        lo,hi=np.quantile(b,[0.025,0.975]); half=student_t.ppf(.975,n-1)*a.std(ddof=1)/np.sqrt(n)
    else: lo=hi=half=float('nan')
    return dict(mean=float(a.mean()),ci_lo=float(lo),ci_hi=float(hi),t_lo=float(a.mean()-half),t_hi=float(a.mean()+half),n=n)

def audit_members(platform,X,Y):
    inputkeys=['seed','surrogate','width','learnable_width','snapshot_cycles','aug_sigma','platform','n_params']
    cellkeys=['family','hwhm','peak_normalized','peak','surrogate','width','hwhm_layers','membrane_noise','aug_scale','activation','detach_reset','learnable_width','snapshot_cycles','aug_sigma','aug_family','dev_sel','lr','batch','max_epochs','patience','model_class','hidden','surrogate_layers','layer_params','n_params']
    expected={f'w37_{f}_t{t:.1f}_s{s}' for f,t,s in itertools.product(('ste','tri'),THETAS,range(5))}
    actual={p.name for p in (BASE/'runs'/platform).glob('w37_*') if p.is_dir()}
    assert expected==actual,(expected-actual,actual-expected)
    emit('inventory',dict(platform=platform,expected=len(expected),actual=len(actual),missing='[]',unexpected='[]'))
    for family,theta,seed in itertools.product(('ste','tri'),THETAS,range(5)):
        mid=f'w37_{family}_t{theta:.1f}_s{seed}'; folder=BASE/'runs'/platform/mid
        old=BASE/'runs25'/platform/f'dm_{"ste" if family=="ste" else "triangular"}_s{seed}'
        cfg=readj(folder/'config.json'); ocfg=readj(old/'config.json')
        control=readj(BASE/'runs'/platform/f'w37_{family}_t1.0_s{seed}'/'config.json')
        log=readj(folder/'e37_log.json'); hist=np.array(readj(folder/'history.json'))
        sd=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
        assert set(sd)==set(init_weights(seed,theta))
        diffs={k:[cfg.get(k),ocfg.get(k)] for k in inputkeys if cfg.get(k)!=ocfg.get(k)}
        celldiffs={k:[cfg.get(k),control.get(k)] for k in cellkeys if cfg.get(k)!=control.get(k)}
        assert not diffs and not celldiffs,(mid,diffs,celldiffs)
        assert cfg['thr_init']==[1,1,theta] and cfg['seed']==seed
        initok=all(abs(log['init']['thr'][i]['min']-np.float32(theta if i==2 else 1))<1e-12 and log['init']['thr'][i]['min']==log['init']['thr'][i]['max'] for i in range(3))
        finalerr=max(abs(float(sd[f'lif{i+1}.thr'].double().mean())-log['best']['thr'][i]['mean']) for i in range(3))
        dev=np.load(folder/'pred_dev_N.npy').astype(float); devmse=float(np.mean((dev-Y['dev'].astype(float))**2))
        epoch=int(hist[:,2].argmin()); best=float(hist[epoch,2])
        emit('members',dict(platform=platform,member=mid,family=family,theta=theta,seed=seed,config_diff=json.dumps(diffs),cell_diff=json.dumps(celldiffs),init_log_ok=initok,final_threshold_log_delta=finalerr,best_dev=best,best_epoch=epoch+1,epochs=len(hist),best_dev_config_delta=best-cfg['best_dev'],best_epoch_config_delta=epoch-cfg['best_epoch'],dev_prediction_mse=devmse,dev_mse_history_delta=devmse-best,failed_gt05=best>0.5,max_dev=float(hist[:,2].max()),history_finite=bool(np.isfinite(hist).all()),init_thr3=float(log['init']['thr'][2]['mean'])))
        assert initok and finalerr<1e-12 and abs(best-cfg['best_dev'])<1e-10
        if theta==1:
            osd=torch.load(old/'model.pt',map_location='cpu',weights_only=True)
            weightdiff=max(float((sd[k]-osd[k]).abs().max()) for k in sd)
            for file in sorted(folder.glob('pred_test_O1_*.npy')):
                a=np.load(file); b=np.load(old/file.name)
                emit('repro',dict(platform=platform,member=mid,file=file.name,pred_max_abs=float(np.max(np.abs(a-b))),pred_bitwise=bool(np.array_equal(a,b)),weight_max_abs=weightdiff,weight_bitwise=all(torch.equal(sd[k],osd[k]) for k in sd),history_bitwise=bool(np.array_equal(hist,np.array(readj(old/'history.json'))))))
        # Check stored M predictions against independently generated orig-noise inputs.
        if seed==0:
            for role in ('cal','test'):
                rho=0.7 if platform=='sim' else 0.5
                noise=np.random.default_rng((22 if role=='cal' else 33)*1000+round(rho*10000)).standard_normal(X[role].shape).astype('float32')*rho
                if platform=='sim': noise[:,14:]=0
                xx=X[role]+noise
                with torch.no_grad(): pred,_=network(torch.tensor(xx[:512]),sd,family)
                saved=np.load(folder/f'pred_{role}_O1_{rho}.npy')[:512]
                emit('prediction_inputs',dict(platform=platform,member=mid,role=role,n=512,max_abs=float(np.max(np.abs(pred[-1].numpy()-saved))),rmse=float(np.sqrt(np.mean((pred[-1].numpy()-saved)**2))),noise_seed=(22 if role=='cal' else 33)*1000+round(rho*10000)))
    print(platform,'design/repro/inputs done',flush=True)

def solve_weights(A,y,rule):
    if rule=='W1':
        w,res=nnls(A,y,maxiter=1000); solver='scipy.nnls'
        # NNLS is exactly the sum<=1 solution here if its mass is <=1.
        if w.sum()>1+1e-10: return solve_weights(A,y,'W0')
    else:
        gram=A.T@A/len(y); cross=A.T@y/len(y)
        opt=minimize(lambda w: float(w@gram@w-2*w@cross),np.full(A.shape[1],1/A.shape[1]),jac=lambda w:2*(gram@w-cross),bounds=[(0,None)]*A.shape[1],constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)},method='SLSQP',options={'ftol':1e-13,'maxiter':1000})
        assert opt.success,opt.message
        w=opt.x; solver='scipy.SLSQP'
    grad=2*A.T@(A@w-y)/len(y)
    active=w>1e-7
    lam=-grad[active].mean() if rule=='W0' else 0
    kkt=max(np.max(np.abs(grad[active]+lam)),max(0,float(-np.min(grad[~active]+lam))) if (~active).any() else 0)
    return w,solver,float(kkt)

def compute_outputs(platform,Y,ym,ys):
    rho=0.7 if platform=='sim' else 0.5
    limit=np.array([87,87,87,87,12,12,12])
    clip_counts={}
    def prediction(root,mid,role):
        p=np.load(BASE/root/platform/mid/f'pred_{role}_O1_{rho}.npy').astype(float)
        assert p.shape==Y[role].shape and np.isfinite(p).all()
        if platform=='sim':
            q=np.clip(p,(-limit-ym)/ys,(limit-ym)/ys)
            clip_counts[(root,mid,role)]=int(np.count_nonzero(p!=q)); return q
        return p
    beta={}
    failed={(r['family'],r['theta'],r['seed']):r['failed_gt05'] for r in ROWS['members'] if r['platform']==platform}
    yt=Y['test'].astype(float); yc=Y['cal'].astype(float)
    for family,theta,seed in itertools.product(('ste','tri'),THETAS,range(5)):
        mid=f'w37_{family}_t{theta:.1f}_s{seed}'
        p=prediction('runs',mid,'test')
        beta[family,theta,seed]=float(np.sum(p*yt)/np.sum(yt*yt))
        emit('beta',dict(platform=platform,member=mid,family=family,theta=theta,seed=seed,beta=beta[family,theta,seed],risk=float(np.mean((p-yt)**2)),failed_gt05=failed[family,theta,seed]))
    for theta in THETAS:
        d=[beta['ste',theta,s]-beta['tri',theta,s] for s in range(5)]
        emit('paired',dict(platform=platform,what=f'd_{theta:.1f}',values=json.dumps(d),**mean_ci(d)))
        if theta!=1:
            contrast=[d[s]-(beta['ste',1.,s]-beta['tri',1.,s]) for s in range(5)]
            emit('paired',dict(platform=platform,what=f'd_{theta:.1f}-d_1.0',values=json.dumps(contrast),**mean_ci(contrast)))
    stable=[s for s in range(5) if not failed['ste',1.2,s]]
    for subset,seeds in [('stable',stable),('failed',[s for s in range(5) if s not in stable])]:
        for theta in THETAS:
            d=[beta['ste',theta,s]-beta['tri',theta,s] for s in seeds]
            emit('sensitivity',dict(platform=platform,subset=subset,seeds=json.dumps(seeds),what=f'd_{theta:.1f}',**mean_ci(d)))
            if theta!=1:
                c=[beta['ste',theta,s]-beta['tri',theta,s]-beta['ste',1.,s]+beta['tri',1.,s] for s in seeds]
                emit('sensitivity',dict(platform=platform,subset=subset,seeds=json.dumps(seeds),what=f'd_{theta:.1f}-d_1.0',**mean_ci(c)))
    for seed in range(5):
        mids=[f'dm_{fam}_s{seed}' for fam in ('atan','sigmoid','triangular','sre')]
        Hcal=np.stack([prediction('runs25',m,'cal').reshape(-1) for m in mids],axis=1)
        Htest=np.stack([prediction('runs25',m,'test').reshape(-1) for m in mids],axis=1)
        for theta in THETAS:
            mid=f'w37_ste_t{theta:.1f}_s{seed}'
            Mcal=np.column_stack([Hcal,prediction('runs',mid,'cal').reshape(-1)])
            Mtest=np.column_stack([Htest,prediction('runs',mid,'test').reshape(-1)])
            row=dict(platform=platform,seed=seed,theta=theta)
            for rule in ('W0','W1'):
                for name,cal,test in [('H',Hcal,Htest),('M',Mcal,Mtest)]:
                    w,solver,kkt=solve_weights(cal,yc.reshape(-1),rule)
                    row[f'weights_{name}_{rule}']=json.dumps(w.tolist());row[f'kkt_{name}_{rule}']=kkt
                    row[f'R_{name}_{rule}']=float(np.mean((test@w-yt.reshape(-1))**2))
                    row[f'Rcal_{name}_{rule}']=float(np.mean((cal@w-yc.reshape(-1))**2))
                    row[f'sum_{name}_{rule}']=float(w.sum());row[f'solver_{name}_{rule}']=solver
                row[f'J_{rule}']=row[f'R_H_{rule}']-row[f'R_M_{rule}']
            emit('j',row)
    for theta in THETAS:
        rs=[r for r in ROWS['j'] if r['platform']==platform and r['theta']==theta]
        for rule in ('W0','W1'):
            emit('j_summary',dict(platform=platform,theta=theta,quantity='J_'+rule,**mean_ci([r['J_'+rule] for r in rs])))
    emit('clip',dict(platform=platform,nonzero_files=sum(v>0 for v in clip_counts.values()),max_clipped_values=max(clip_counts.values(),default=0)))
    print(platform,'beta/J done',flush=True)

if __name__=='__main__':
    for platform in ('sim','sarcos'):
        print('start',platform,time.strftime('%H:%M:%S'),flush=True)
        X,Y,ym,ys=rawdata(platform)
        local_checks(platform,X,Y)
        audit_members(platform,X,Y)
        compute_outputs(platform,Y,ym,ys)
        flush()

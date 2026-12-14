"""Independent E38 audit. No imports of experiment or previous verification modules.
Run on the training host with CPU only, nice 10, <=4 threads. Inputs are read-only.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='4'
import argparse, csv, hashlib, json, re, time
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import lfilter

ROOT = Path(os.environ.get('SNN_ROOT') or Path(__file__).resolve().parents[2])
OUT=ROOT/'results/verify/V5'
OUT.mkdir(parents=True,exist_ok=True)
RULES=['W0','Wc','W1']
SUR=['atan','sigmoid','ste','triangular','sre']
ROWS=[]

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def savecsv(name, rows):
    if not rows:return
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT/name,'w',newline='') as f:
        w=csv.DictWriter(f,cols);w.writeheader();w.writerows(rows)

def readcsv(p):
    with open(p,newline='') as f:return list(csv.DictReader(f))

def data(platform):
    if platform=='sim':
        tr=np.load(ROOT/'data_sim/train_N.npz')
        xtr=np.concatenate([tr[k] for k in ('q','qd','qdd')],axis=2).reshape(-1,21)
        ytr=tr['tau'].reshape(-1,7)
        te=np.load(ROOT/'data_sim_e38/test_N.npz')
        x=np.concatenate([te[k] for k in ('q','qd','qdd')],axis=2).reshape(-1,21)
        y=te['tau'].reshape(-1,7)
        sub=np.repeat(np.arange(40),1000)
    else:
        def mat(p):
            a=loadmat(p);return a[next(k for k in a if not k.startswith('_'))].astype('float64')
        tr=mat(ROOT/'sarcos_inv.mat');te=mat(ROOT/'sarcos_inv_test.mat')
        ix=np.random.default_rng(2025).permutation(len(tr))[:35588]
        xtr,ytr=tr[ix,:21],tr[ix,21:]
        x,y=te[:,:21],te[:,21:];sub=np.arange(len(te))//100
    xm,xs=xtr.mean(0),xtr.std(0)+1e-8
    ym,ys=ytr.mean(0),ytr.std(0)+1e-8
    xn=((x-xm)/xs).astype('float32');yn=((y-ym)/ys).astype('float32').astype('float64')
    mu=((xtr-xm)/xs).astype('float32').astype('float64').mean(0)
    return dict(X=xn,Y=yn,sub=sub,n=np.bincount(sub).astype(float),xm=xm,xs=xs,ym=ym,ys=ys,mu=mu)

def clip(p,d,platform):
    if platform=='sarcos':return np.asarray(p,dtype='float64')
    lim=np.array([87,87,87,87,12,12,12])
    return np.maximum((-lim-d['ym'])/d['ys'],np.minimum((lim-d['ym'])/d['ys'],np.asarray(p,dtype='float64')))

def members(platform,s):
    st='sigmoid' if platform=='sim' else 'triangular'
    dm=[f'dm_{a}_s{s}' for a in SUR]
    ds=[f'ds_{st}_s{s}_m{i}' for i in range(5)]
    h=[m for m in dm if '_ste_' not in m]
    return {'D-S':ds,'D-M':dm,'H':h,'H+STE':h+[f'dm_ste_s{s}'],'H+new_m0':h+ds[:1]}

def loss(p,w,d):
    pred=np.tensordot(w,p,axes=(0,0))
    e=np.square(pred-d['Y']).mean(1)
    return np.bincount(d['sub'],weights=e)/d['n']

def stat(v,n,seed=2026121405,B=10000,rms=False):
    # Independently resample shared seed and unit lists, weighting partial blocks by row count.
    v=np.asarray(v)
    if v.ndim==2:v=v[...,None]
    rng=np.random.default_rng(seed)
    si=rng.choice(v.shape[0],(B,v.shape[0]),replace=True)
    ui=rng.choice(v.shape[1],(B,v.shape[1]),replace=True)
    out=np.empty((B,v.shape[2]))
    for i in range(0,B,200):
        ss=si[i:i+200];uu=ui[i:i+200]
        vals=v[ss[:,:,None],uu[:,None,:]]
        nn=n[uu]
        out[i:i+200]=(vals*nn[:,None,:,None]).sum((1,2))/(v.shape[0]*nn.sum(1)[:,None])
    pt=(v*n[None,:,None]).sum((0,1))/(v.shape[0]*n.sum())
    if rms:
        pt=np.array([np.sqrt(pt[0])-np.sqrt(pt[1])])
        out=(np.sqrt(out[:,0])-np.sqrt(out[:,1]))[:,None]
    return pt,np.quantile(out,[.025,.975],axis=0)

def add(name,v,n,orig=None,**extra):
    pt,ci=stat(v,n)
    r=dict(item=name,point=float(pt[0]),ci_lo=float(ci[0,0]),ci_hi=float(ci[1,0]),**extra)
    if orig is not None:r.update(original=float(orig),difference=float(pt[0])-float(orig))
    ROWS.append(r);return r

def predfile(platform,cond,ns,front='raw'):
    if platform=='sim':p=ROOT/f'data_e38/sim/preds_test38__{front}__{cond}.npz'
    elif cond=='N':p=ROOT/f'data_e38/sarcos/preds_N__{front}__N.npz'
    else:p=ROOT/f'data_e38/sarcos/preds_seed{ns}__{front}__{cond}.npz'
    z=np.load(p);return [str(a) for a in z['names']],z['P']

def e31e32(platform):
    d=data(platform);res=ROOT/f'results/{platform}'
    fits=readcsv(res/'e31_seeds.csv');fits2=readcsv(res/'e32_rows.csv')
    cond='O1_0.7' if platform=='sim' else 'O1_0.5'
    noises=[70101] if platform=='sim' else range(70201,70211)
    allr=[];noise_rows=[]
    for ns in noises:
        names,p=predfile(platform,cond,ns);p=clip(p,d,platform);rr={}
        assert np.isfinite(p).all()
        for s in range(5):
            for group,mids in members(platform,s).items():
                if group in ('D-S','D-M'):
                    row=next(r for r in fits if r['cond']=='O1-M' and int(r['seed'])==s and r['dict']==group)
                else:
                    var={'H':'none','H+STE':'STE','H+new_m0':'new_m0'}[group]
                    row=next(r for r in fits2 if r['cond']=='O1-M' and int(r['seed'])==s and r['variant']==var)
                for rule in RULES:rr[s,group,rule]=loss(p[[names.index(m) for m in mids]],np.array(json.loads(row['w_'+rule])),d)
        allr.append(rr)
        delta={r:np.stack([rr[s,'D-S',r]-rr[s,'D-M',r] for s in range(5)]) for r in RULES}
        for q,v in [('Delta0',delta['W0']),('Deltac',delta['Wc']),('Delta1',delta['W1']),('G_c',delta['W0']-delta['Wc'])]:
            rec=dict(platform=platform,noise=ns,item=q,point=float((v*d['n']).sum()/(5*d['n'].sum())))
            if q=='G_c':
                _,ci=stat(v,d['n']);rec.update(ci_lo=float(ci[0,0]),ci_hi=float(ci[1,0]))
            noise_rows.append(rec)
    av={k:np.mean([r[k] for r in allr],axis=0) for k in allr[0]}
    de={r:np.stack([av[s,'D-S',r]-av[s,'D-M',r] for s in range(5)]) for r in RULES}
    old=readcsv(res/'e38_e31_paired.csv')
    # Numeric columns are discovered from the supplied result schema, never used in the computation.
    for q,v in [('Delta0',de['W0']),('Deltac',de['Wc']),('Delta1',de['W1']),('G_c',de['W0']-de['Wc']),('G_w',de['Wc']-de['W1'])]:
        orig=next((r for r in old if r['cond']=='O1-M' and r.get('quantity',r.get('what'))==q),None)
        add(f'{platform}.E31.{q}',v,d['n'],None if orig is None else orig['point'])
    for group in ('H+STE','H+new_m0'):
        v=np.stack([av[s,'H','W1']-av[s,group,'W1'] for s in range(5)])
        add(f'{platform}.E32.J1.{group}',v,d['n'])
    # Clean nominal difficulty, independently read raw physical labels and old member predictions.
    names,p=predfile(platform,'N',noises[0]);p=clip(p,d,platform)
    if platform=='sim':
        yold=np.load(ROOT/'data_sim/test_N.npz')['tau'].reshape(-1,7)
        dold=dict(d,Y=((yold-d['ym'])/d['ys']).astype('float32').astype(float))
        vnew=[];vold=[]
        for s in range(5):
            row=next(r for r in fits if r['cond']=='N' and int(r['seed'])==s and r['dict']=='D-S')
            mids=members(platform,s)['D-S'];w=np.array(json.loads(row['w_W0']))
            vnew.append(loss(p[[names.index(m) for m in mids]],w,d))
            pp=np.stack([np.load(ROOT/f'runs25/sim/{m}/pred_test_N.npy') for m in mids])
            vold.append(loss(clip(pp,d,platform),w,dold))
        add('sim.N.DS.new',vnew,d['n']);add('sim.N.DS.old',vold,d['n'])
    savecsv(f'e31_noise_{platform}.csv',noise_rows)
    np.savez_compressed(OUT/f'e31e32_units_{platform}.npz',**{f'{s}__{g}__{r}':v for (s,g,r),v in av.items()})
    print('E31/E32',platform,'done',flush=True)

def forward(platform,name,X):
    # Independent CPU inference from state-dict tensors. No network class is imported.
    import torch
    torch.set_num_threads(4)
    sd=torch.load(ROOT/f'runs25/{platform}/{name}/model.pt',map_location='cpu',weights_only=True)
    out=[]
    with torch.no_grad():
        for start in range(0,len(X),8192):
            xb=torch.from_numpy(np.asarray(X[start:start+8192],dtype='float32'))
            n=len(xb);h=sd['fc1.bias'].shape[0]
            mem=[torch.zeros((n,h)) for _ in range(4)]+[torch.zeros((n,7))]
            for _ in range(5):
                z=xb
                for i in range(5):
                    j=i+1;layer=f'lif{j}' if j<=3 else f'li{j}'
                    current=torch.nn.functional.linear(z,sd[f'fc{j}.weight'],sd[f'fc{j}.bias'])
                    mem[i]=sd[layer+'.beta'].clamp(0,1)*mem[i]+current
                    if i<3:
                        z=(mem[i]>sd[layer+'.thr']).float()
                        mem[i]=mem[i]-z*sd[layer+'.thr']
                    elif i==3:z=mem[i]
                    else:z=mem[i]
                    if i==2:z=torch.tanh(mem[i])
            out.append(mem[4].numpy().copy())
    return np.concatenate(out)

def e34():
    platform='sarcos';d=data(platform);L=np.load(ROOT/'results/sarcos/e34_locked.npz')
    vals={f:[] for f in ['none','diag','full']};inference=[]
    for ns in range(70201,70211):
        raw=np.load(ROOT/f'data_e38/sarcos/inputs_test_seed{ns}.npz')['raw__O1_0.5']
        for front in vals:
            names,p=predfile(platform,'O1_0.5',ns,'wfe' if front=='full' else 'raw')
            if front=='diag':
                xx=(d['mu']+(raw.astype(float)-d['mu'])@L['Kt__orig_O1_0.50__diag']).astype('float32')
            rr=[]
            for s in range(5):
                risks={}
                for group in ('D-S','D-M'):
                    mids=members(platform,s)[group]
                    if front=='diag':pp=np.stack([forward(platform,m,xx) for m in mids]).astype(float)
                    else:pp=p[[names.index(m) for m in mids]].astype(float)
                    w=L[f'W__orig_O1_0.50__{front}__s{s}__{group}__W1']
                    risks[group]=loss(pp,w,d)
                rr.append(risks['D-S']-risks['D-M'])
            vals[front].append(rr)
        print('E34 seed',ns,'done',flush=True)
    for f,v in vals.items():add('sarcos.E34.Delta.'+f,np.mean(v,axis=0),d['n'])
    np.savez_compressed(OUT/'e34_units.npz',**{f:np.array(v) for f,v in vals.items()})

def e35(platform):
    d=data(platform);L=np.load(ROOT/f'results/{platform}/e35_locked.npz')
    noises=[70101] if platform=='sim' else range(70201,70211)
    targets=['O1-M','P1'] if platform=='sim' else ['O1-M']
    out=[];unit={}
    for target in targets:
        dd=dict(d)
        cond=('O1_0.7' if platform=='sim' else 'O1_0.5') if target=='O1-M' else 'P1_N'
        if target=='P1':
            yy=np.load(ROOT/'data_sim_e38/test_P1.npz')['tau'].reshape(-1,7)
            dd['Y']=((yy-d['ym'])/d['ys']).astype('float32').astype(float)
        for ns in noises:
            names,p=predfile(platform,cond,ns);p=clip(p,d,platform)
            for group in ('D-M','D-S'):
                for rule in RULES:
                    dirs=[]
                    for half,other in [('A','B'),('B','A')]:
                        vs=[]
                        for s in range(5):
                            pp=p[[names.index(m) for m in members(platform,s)[group]]]
                            r1=loss(pp,L[f'W__{target}__{other}:S1__s{s}__{group}__{rule}'],dd)
                            r2=np.mean([loss(pp,L[f'W__{target}__{half}:S2x:{k}__s{s}__{group}__{rule}'],dd) for k in range(5)],axis=0)
                            vs.append(r2-r1)
                        dirs.append(np.array(vs))
                    for design,v in zip(['dir1','dir2','cross_mean'],dirs+[np.mean(dirs,axis=0)]):
                        key=f'{target}.{group}.{rule}.{design}'
                        unit.setdefault(key,[]).append(v)
    for key,vs in unit.items():add(f'{platform}.E35.{key}',np.mean(vs,axis=0),d['n'])
    np.savez_compressed(OUT/f'e35_units_{platform}.npz',**{k:np.array(v) for k,v in unit.items()})
    print('E35',platform,'done',flush=True)

def crossings(grid,v):
    ids=np.flatnonzero(v[:-1]*v[1:]<0)
    ans=[]
    for i in ids:
        frac=-v[i]/(v[i+1]-v[i])
        ans.append(float(np.exp((1-frac)*np.log(grid[i])+frac*np.log(grid[i+1]))))
    ans.extend(float(grid[i]) for i in np.flatnonzero(v==0))
    return ans

def e36():
    d=data('sim');L=np.load(ROOT/'results/sim/e36_locked.npz')
    inp=np.load(ROOT/'data_e38/sim/inputs_test38.npz')['raw__O1_0.7']
    names,p=predfile('sim','O1_0.7',70101);p=clip(p,d,'sim')
    grid=np.geomspace(1,50,79);freq=[None,5,40]+list(grid)
    ms={m:np.zeros((5,3,3,len(freq),40)) for m in ['phys','nmse']}
    checks=[]
    for s in range(5):
        mids=members('sim',s)['D-S'];raw=p[[names.index(m) for m in mids]]
        for g in range(3):
            xx=(d['mu']+(inp.astype(float)-d['mu'])@L[f'Kt__g{g}']).astype('float32')
            pp=clip(np.stack([forward('sim',m,xx) for m in mids]),d,'sim')
            for ci,cand in enumerate(['DS_est_W1','DS_W0','DS_null_W1']):
                e=(np.tensordot(L[f'W__s{s}__g{g}__{cand}'],pp if ci==0 else raw,axes=(0,0))-d['Y']).reshape(40,1000,7)
                for fi,f in enumerate(freq):
                    if f is None:z=e
                    else:
                        a=np.exp(-2*np.pi*f/100)
                        # scipy's generic digital filtering primitive, per trajectory, zero history.
                        z=lfilter([1-a],[1,-a],e,axis=1)
                    ms['nmse'][s,g,ci,fi]=np.square(z[:,100:]).mean((1,2))
                    ms['phys'][s,g,ci,fi]=np.square(z[:,100:]*d['ys']).mean((1,2))
        print('E36 outer',s,'done',flush=True)
    rr=[];cr=[]
    for metric,z in ms.items():
        av=z.mean(1)
        for b,ref in [(1,'DS_W0'),(2,'DS_W1')]:
            for fi,f in enumerate(['raw','5','40']):
                va,vb=av[:,0,fi],av[:,b,fi]
                if metric=='phys':pt,ci=stat(np.stack([va,vb],axis=-1),np.ones(40),rms=True)
                else:pt,ci=stat(va-vb,np.ones(40))
                row=dict(item=f'sim.E36.{ref}.{metric}.{f}',point=float(pt[0]),ci_lo=float(ci[0,0]),ci_hi=float(ci[1,0]))
                ROWS.append(row);rr.append(row)
            levels=[('pooled',z.mean((0,1,4)))]
            levels += [(f'seed{s}',z[s].mean((0,3))) for s in range(5)]
            levels += [(f'seed{s}_g{g}',z[s,g].mean(-1)) for s in range(5) for g in range(3)]
            for lev,a in levels:
                cs=crossings(grid,a[0,3:]-a[b,3:])
                cr.append(dict(ref=ref,metric=metric,level=lev,n_cross=len(cs),crossing=cs[0] if len(cs)==1 else None))
    savecsv('e36_crossings.csv',cr)
    np.savez_compressed(OUT/'e36_ms.npz',**ms)

def audit():
    lock=(OUT/'e38_lock_reference.md').read_text(encoding='utf-8-sig')
    hashes=[]
    for line in lock.splitlines():
        m=re.search(r'\| ([0-9a-f]{64}) \|',line)
        if not m:continue
        expected=m.group(1)
        paths=re.findall(r'`((?:code|data_sim_e38|data_e38|results)/[^`]+)`',line)
        if not paths:continue
        p=paths[0]
        if p.endswith('/') or '*' in p:continue
        pp=ROOT/p
        actual=sha(pp) if pp.is_file() else 'MISSING'
        hashes.append(dict(path=p,expected=expected,actual=actual,match=actual==expected,mtime=pp.stat().st_mtime if pp.exists() else None))
    savecsv('hashes.csv',hashes)
    files=sorted(p for p in (ROOT/'data_e38').rglob('*') if p.suffix in ('.npy','.npz'))
    listing='\n'.join(f'{sha(p)}  {p.relative_to(ROOT/"data_e38")}' for p in files)+'\n'
    (OUT/'data_hash_listing.txt').write_text(listing)
    aud=json.loads((ROOT/'data_e38/sim/e38_sim_traj_audit.json').read_text())
    new=np.load(ROOT/'data_sim_e38/test_N.npz')['ref_q']
    old=[];counts={}
    for role in ['train','dev','cal','test']:
        a=np.load(ROOT/f'data_sim/{role}_N.npz')['ref_q'];old.extend(a);counts[role]=len(a)
    closed=np.load(ROOT/'data_sim/closed_refs.npz')['q'];old.extend(closed);counts['closed']=len(closed)
    mind=min(np.max(np.abs(a-b)) for a in new for b in old)
    oldhash=[hashlib.sha256(a.tobytes()).hexdigest() for a in old]
    newhash=[hashlib.sha256(a.tobytes()).hexdigest() for a in new]
    # Verify generator distributions and param hashes via an independent sampler and XML joint limits.
    import xml.etree.ElementTree as ET
    xml=ET.parse(ROOT/'mujoco_menagerie/franka_emika_panda/panda_nohand.xml')
    limits=[]
    for i in range(7):
        joint=next(x for x in xml.iter('joint') if x.attrib.get('name')==f'joint{i+1}')
        rngstr=joint.attrib.get('range')
        if rngstr is None:
            cl=joint.attrib.get('class','panda');default=next(x for x in xml.iter('default') if x.attrib.get('class')==cl)
            rngstr=default.find('joint').attrib['range']
        limits.append([float(v) for v in rngstr.split()])
    limits=np.array(limits);lo=limits[:,0]+.15;hi=limits[:,1]-.15
    home=np.array([0,0,0,-1.57079,0,1.57079,-.7853]);tt=np.arange(1000)/100
    def sample(seed,n):
        rng=np.random.default_rng(seed);hs=[];qs=[];pars=[]
        for _ in range(n):
            amp=rng.uniform(.05,.30,(7,3));fr=rng.uniform(.10,.40,(7,3));ph=rng.uniform(0,2*np.pi,(7,3));c=home+rng.uniform(-.2,.2,7)
            room=np.minimum(c-lo,hi-c)
            amp*=np.minimum(1,room/np.maximum(amp.sum(1),1e-9))[:,None]
            hh=hashlib.sha256()
            for ar in (amp,fr,ph,c):hh.update(np.ascontiguousarray(ar,dtype='float64').tobytes())
            hs.append(hh.hexdigest())
            qs.append((c[:,None]+np.sum(amp[:,:,None]*np.sin(2*np.pi*fr[:,:,None]*tt+ph[:,:,None]),axis=1)).T)
            pars.append(dict(A_min=float(amp.min()),A_max=float(amp.max()),f_min=float(fr.min()),f_max=float(fr.max()),center_deviation=float(abs(c-home).max())))
        return hs,np.array(qs),pars
    nh,nq,pars=sample(70001,40);oh=[];repro=[]
    for role,seed in [('train',100),('dev',200),('cal',300),('test',400),('closed',500)]:
        hh,qq,_=sample(seed,counts[role]);oh.extend(hh)
        target=closed if role=='closed' else np.load(ROOT/f'data_sim/{role}_N.npz')['ref_q']
        repro.append(dict(role=role,max_diff=float(abs(qq-target).max())))
    facts=dict(trajectory_audit=aud,counts=counts,path_duplicates=len(set(oldhash)&set(newhash)),min_sup_distance=float(mind),
        regenerated_param_hashes_match=nh==aud['new_param_sha256'],regenerated_param_duplicates=len(set(nh)&set(oh)),
        new_ref_max_diff=float(abs(nq-new).max()),old_ref_repro=repro,params=pars,
        server_lock_exists=(ROOT/'prereg/e38_lock.md').exists(),data_listing_hash=hashlib.sha256(listing.encode()).hexdigest(),
        symlinks={f:str((ROOT/f'data_sim_e38/{f}.npz').resolve()) for f in ['train_N','dev_N','cal_N','cal_P1']})
    formats={}
    for prefix in ('','./','data_e38/','results/verify/data_e38/'):
        txt='\n'.join(f'{sha(p)}  {prefix}{p.relative_to(ROOT/"data_e38")}' for p in files)+'\n'
        formats[prefix]=hashlib.sha256(txt.encode()).hexdigest()
    facts['aggregate_hash_formats']=formats
    (OUT/'audit.json').write_text(json.dumps(facts,indent=2))
    seed_hits=[]
    for folder in [ROOT/'code',ROOT/'code']:
        for p in folder.rglob('*'):
            if p.suffix not in ('.py','.sh','.json') or 'verify' in p.parts or '__pycache__' in p.parts:continue
            try:txt=p.read_text(errors='replace')
            except OSError:continue
            for i,line in enumerate(txt.splitlines(),1):
                if re.search(r'(?<!\d)(?:70001|70101|7020[1-9]|70210)(?!\d)',line):
                    seed_hits.append(dict(path=str(p),line=i,text=line[:500]))
    savecsv('seed_search.csv',seed_hits)
    print('audit done',len(hashes),'hash rows; mismatches',sum(not r['match'] for r in hashes),flush=True)

def inputs():
    rows=[]
    for plat in ['sim','sarcos']:
        d=data(plat);L=np.load(ROOT/f'results/{plat}/e34_locked.npz')
        seeds=[70101] if plat=='sim' else range(70201,70211)
        for ns in seeds:
            z=np.load(ROOT/'data_e38/sim/inputs_test38.npz' if plat=='sim' else ROOT/f'data_e38/sarcos/inputs_test_seed{ns}.npz')
            for cond,rho,kind in ([('O1_0.7',.7,0)] if plat=='sim' else [('O1_0.5',.5,0),('O1qqd_0.5',.5,1)]):
                mask=np.ones(21,dtype='float32');mask[14:]=0 if plat=='sim' or kind else 1
                noise=np.random.default_rng([ns,round(rho*1e4),kind]).standard_normal(d['X'].shape).astype('float32')*rho*mask
                xx=d['X']+noise
                label='orig_'+cond.split('_')[0]+'_'+format(rho,'.2f')
                xxfe=(d['mu']+(xx.astype(float)-d['mu'])@L[f'Kt__{label}__full']).astype('float32')
                rows.append(dict(platform=plat,seed=ns,cond=cond,raw_maxdiff=float(abs(xx-z['raw__'+cond]).max()),full_maxdiff=float(abs(xxfe-z['wfe__'+cond]).max())))
        if plat=='sim':
            xi=np.load(ROOT/'data_e38/sim/xi_test38.npy')
            rows.append(dict(platform=plat,cond='xi',raw_maxdiff=float(abs(xi-np.random.default_rng([70101,99999]).standard_normal(d['X'].shape)).max())))
        # Test the independently coded forward against an existing frozen prediction.
        names,p=predfile(plat,'O1_0.7' if plat=='sim' else 'O1_0.5',seeds[0])
        xx=np.load(ROOT/'data_e38/sim/inputs_test38.npz' if plat=='sim' else ROOT/f'data_e38/sarcos/inputs_test_seed{seeds[0]}.npz')['raw__O1_0.7' if plat=='sim' else 'raw__O1_0.5']
        for name in members(plat,0)['D-S'][:1]+['dm_ste_s0']:
            pp=forward(plat,name,xx[:8192]);old=p[names.index(name),:8192]
            rows.append(dict(platform=plat,cond='independent_forward',member=name,maxdiff=float(abs(pp-old).max()),rmsdiff=float(np.sqrt(np.mean((pp-old)**2)))))
    savecsv('inputs.csv',rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['audit','inputs','e31','e34','e35','e36']);ap.add_argument('--platform',default='sim');a=ap.parse_args()
    if a.stage=='audit':audit()
    elif a.stage=='inputs':inputs()
    elif a.stage=='e31':e31e32(a.platform)
    elif a.stage=='e34':e34()
    elif a.stage=='e35':e35(a.platform)
    elif a.stage=='e36':e36()
    savecsv(f'{a.stage}_{a.platform}_summary.csv',ROWS)

if __name__=='__main__':main()

"""V3 independent frozen-prediction audit. No project imports; CPU only."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat

ROOT = Path(os.environ.get('SNN_ROOT') or Path(__file__).resolve().parents[2])
OUT = ROOT/'results/verify/V3'
OUT.mkdir(parents=True, exist_ok=True)

def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

rows, meta = [], {}
for platform in ['sim', 'sarcos']:
    if platform == 'sim':
        train = np.load(ROOT/'data_sim/train_N.npz')['tau']
        raw = {r: np.load(ROOT/f'data_sim/{r}_N.npz')['tau'] for r in ['test', 'cal']}
        shapes = {r: list(v.shape) for r,v in raw.items()}
        train = train.reshape(-1, 7)
        raw = {r:v.reshape(-1,7) for r,v in raw.items()}
        splitcheck = 'separate train_N/cal_N/test_N files; fixed-length trajectories'
    else:
        def matfile(name):
            m = loadmat(ROOT/name)
            return np.asarray(m[next(k for k in m if not k.startswith('_'))], dtype=np.float64)
        tr, te = matfile('sarcos_inv.mat'), matfile('sarcos_inv_test.mat')
        p = np.random.default_rng(2025).permutation(len(tr))
        inds = {'train':p[:35588], 'dev':p[35588:40036], 'cal':p[40036:]}
        manifest = json.loads((ROOT/'runs_frozen/sarcos_split_manifest.json').read_text())
        assert all(np.array_equal(inds[r], manifest['rows'][r]) for r in inds)
        assert len(set(np.concatenate(list(inds.values())))) == len(tr)
        train = tr[inds['train'],21:]
        raw = {'test':te[:,21:], 'cal':tr[inds['cal'],21:]}
        shapes = {r:list(v.shape) for r,v in raw.items()}
        splitcheck = 'manifest exactly matched; train/dev/cal disjoint and exhaustive; official test separate'
    mu, sd = train.mean(axis=0), train.std(axis=0)+1e-8
    # Match the documented data representation, while all metric arithmetic is float64.
    Y = {r:((v-mu)/sd).astype(np.float32).astype(np.float64) for r,v in raw.items()}
    meta[platform] = dict(train_rows=len(train), role_shapes=shapes, y_mean=mu.tolist(),
                          y_std=sd.tolist(), split_check=splitcheck, normalizer_fit='train only')
    members = [(ROOT/f'runs25/{platform}'/f'dm_{family}_s{s}',family,s,'E15')
               for family in ['ste','atan','sigmoid','sre','triangular'] for s in range(5)]
    members += [(ROOT/f'runs/{platform}'/f'{prefix}_s{s}',prefix,s,'E19')
                for prefix in ['w16_tri_h0.25','w19_steL1','w19_steL23'] for s in range(3)]
    for member, family, seed, task in members:
        cfg=json.loads((member/'config.json').read_text())
        for role in ['test','cal']:
            cond='O1_0.7' if platform=='sim' else 'O1_0.5'
            file=member/f'pred_{role}_{cond}.npy'
            f=np.load(file).astype(np.float64)
            y=Y[role]
            assert f.shape==y.shape and np.isfinite(f).all() and np.isfinite(y).all()
            unclip=f.copy()
            if platform=='sim':
                limit=np.array([87.,87.,87.,87.,12.,12.,12.])
                f=np.maximum(np.minimum(f,(limit-mu)/sd),(-limit-mu)/sd)
            beta=float(np.sum(f*y)/np.sum(y*y))
            nu=f-beta*y
            rows.append(dict(platform=platform,task=task,member=member.name,family=family,seed=seed,
                role=role,cond=cond,pred_file=str(file),n_rows=len(y),beta=beta,
                nu2=float(np.mean(nu**2)),nu2_sum_joints=float(np.sum(nu**2)/len(y)),
                orthogonality=float(np.mean(nu*y)),R=float(np.mean((f-y)**2)),
                beta_unclipped=float(np.sum(unclip*y)/np.sum(y*y)),clip_fraction=float(np.mean(f!=unclip)),
                beta_physical=float(np.sum((f*sd+mu)*raw[role])/np.sum(raw[role]**2)),
                beta_reversed_rows=float(np.sum(f*y[::-1])/np.sum(y*y)),
                best_epoch=cfg.get('best_epoch'),model_class=cfg.get('model_class','original'),
                max_epochs=cfg.get('max_epochs','unspecified'),patience=cfg.get('patience','unspecified'),
                dev_sel=cfg.get('dev_sel','unspecified'),config_seed=cfg['seed']))
        print(platform,member.name,'done',flush=True)
write_csv(OUT/'prediction_metrics.csv',rows)
(OUT/'data_audit.json').write_text(json.dumps(meta,indent=2))
print('COMPLETE',len(rows),'rows',flush=True)

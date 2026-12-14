"""Independent V3 CSV arithmetic and comparisons; standard library + numpy only."""
import csv
import json
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/verify'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def save(name, rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def groups(rows, keys):
    out=defaultdict(list)
    for r in rows:out[tuple(r[k] for k in keys)].append(r)
    return out
def yes(v):
    assert v in ['True','False']
    return v=='True'
def duplicate_count(rows,keys):
    return sum(n-1 for n in Counter(tuple(r[k] for k in keys) for r in rows).values())

M=read(OUT/'V3_prediction_metrics.csv')
compare=[]
for plat in ['sim','sarcos']:
    d=ROOT/'results'/plat
    refs={suffix:read(d/f'e15_members{suffix}.csv') for suffix in ['', '_new','_w19']}
    for r in M:
        if r['platform']!=plat:continue
        suffix='' if r['task']=='E15' else ('_new' if r['family'].startswith('w16') else '_w19')
        cond=r['cond'].replace('_',':',1)
        found=[x for x in refs[suffix] if x['member']==r['member'] and x['role']==r['role'] and x['cond']==cond]
        assert len(found)==1,(plat,r['member'],r['role'],len(found))
        for metric in ['beta','nu2','R']:
            orig=float(found[0][metric]); value=float(r[metric])
            compare.append(dict(platform=plat,task=r['task'],member=r['member'],role=r['role'],metric=metric,
                 original_file=f'results/{plat}/e15_members{suffix}.csv',original=orig,recomputed=value,
                 difference=value-orig,verdict='一致' if abs(value-orig)<1e-10 else '不一致'))
save('V3_prediction_comparison.csv',compare)

fam=[]; placement=[]
for (plat,family),rs in groups([r for r in M if r['role']=='test' and r['task']=='E15'],['platform','family']).items():
    fam.append(dict(platform=plat,family=family,n=len(rs),seeds=','.join(r['seed'] for r in rs),
        beta=mean(float(r['beta']) for r in rs),nu2=mean(float(r['nu2']) for r in rs),
        beta_cal=mean(float(r['beta']) for r in M if r['platform']==plat and r['family']==family and r['role']=='cal'),
        beta_physical=mean(float(r['beta_physical']) for r in rs),
        beta_reversed=mean(float(r['beta_reversed_rows']) for r in rs)))
for plat in ['sim','sarcos']:
    origs=read(ROOT/f'results/{plat}/e19_placement.csv')
    for prefix, label in [('w16_tri_h0.25','all-window'),('w19_steL1','steL1'),('w19_steL23','steL23'),('dm_ste','all-STE')]:
        rs=[r for r in M if r['platform']==plat and r['role']=='test' and r['member'].startswith(prefix+'_s') and int(r['seed'])<3]
        assert len(rs)==3 and sorted(int(r['seed']) for r in rs)==[0,1,2]
        ref=next(x for x in origs if x['config'].startswith(label+' ('))
        val=mean(float(r['beta']) for r in rs)
        placement.append(dict(platform=plat,config=label,seeds='0,1,2',n=3,beta_original=float(ref['beta_mean']),
            beta=val,difference=val-float(ref['beta_mean']),beta_sd=np.std([float(r['beta']) for r in rs],ddof=1),
            best_epochs=','.join(r['best_epoch'] for r in rs),protocol=rs[0]['model_class']))
save('V3_E15_families.csv',fam);save('V3_E19_placement.csv',placement)

sim=ROOT/'results/sim'
E=read(sim/'e28_episodes.csv'); sums=read(sim/'e28_summary.csv')
audit={'E28_duplicate_keys':duplicate_count(E,['c_bd','cond','candidate','seed','episode_type','episode']),
       'E28_failed_vs_failstep_mismatch':sum(yes(r['failed'])!=(int(r['fail_step'])>=0) for r in E)}
admit=[]
for (cbd,cond,cand,etype),rs in groups(E,['c_bd','cond','candidate','episode_type']).items():
    failed=sum(yes(r['failed']) for r in rs)
    drift=sum(float(r['drift_final_max'])>.5 for r in rs)
    compound=sum(yes(r['failed']) or float(r['drift_final_max'])>.5 for r in rs)
    summary=next(x for x in sums if float(x['c_bd'])==float(cbd) and x['cond']==cond and x['candidate']==cand)
    v=dict(c_bd=cbd,cond=cond,candidate=cand,episode_type=etype,n=len(rs),n_seeds=len(set(r['seed'] for r in rs)),
        failed=failed,fail_rate=failed/len(rs),drift_gt_0p5=drift,compound_count=compound,compound_rate=compound/len(rs),
        limit_hit=sum(yes(r['limit_hit']) for r in rs),mean_drift=mean(float(r['drift_final_max']) for r in rs),
        fail_or_limit=sum(yes(r['failed']) or yes(r['limit_hit']) for r in rs),
        failure_at_exact_0p5=sum(yes(r['failed']) and float(r['drift_final_max'])==.5 for r in rs),
        original_fail=float(summary[etype+'_fail']),difference_fail=failed/len(rs)-float(summary[etype+'_fail']),
        original_drift_gt_0p5=float(summary['free_drift_gt_0p5']) if etype=='free' else '')
    admit.append(v)
save('V3_E28_rates.csv',admit)
primary=[]
for candidate in ['D-M:W-Q5','D-S+null:W-Q5','D-S|est:W-Q5']:
    a=[r for r in E if r['cond']=='O1M' and float(r['c_bd'])==20 and r['episode_type']=='free' and r['candidate']==candidate]
    b=[r for r in E if r['cond']=='O1M' and float(r['c_bd'])==20 and r['episode_type']=='free' and r['candidate']=='D-S:W-Q5']
    aa={(r['seed'],r['episode']):r for r in a};bb={(r['seed'],r['episode']):r for r in b}
    assert aa.keys()==bb.keys()
    diff=mean(float(aa[k]['drift_final_max'])-float(bb[k]['drift_final_max']) for k in aa)
    p=next(r for r in read(sim/'e28_paired.csv') if float(r['c_bd'])==20 and r['cond']=='O1M' and r['a']==candidate and r['metric']=='drift_final_max')
    primary.append(dict(candidate=candidate,n_pairs=len(aa),difference=diff,original=float(p['diff']),
        comparison_gap=diff-float(p['diff']),n_seeds_larger=sum(
            mean(float(aa[k]['drift_final_max'])-float(bb[k]['drift_final_max']) for k in aa if k[0]==s)>0
            for s in sorted(set(k[0] for k in aa)))))
save('V3_E28_primary.csv',primary)

T=read(sim/'e29_tracking.csv'); S=read(sim/'e29_tracking_summary.csv');track=[]
audit['E29_duplicate_keys']=duplicate_count(T,['seed','cond','group','controller','episode'])
audit['E29_joint_rmse_max_gap']=max(abs(float(r['rmse'])-np.sqrt(mean(float(r[f'rmse_j{j}'])**2 for j in range(1,8)))) for r in T)
for (cond,controller),rs in groups(T,['cond','controller']).items():
    byseed=groups(rs,['seed'])
    value=mean(mean(float(r['rmse']) for r in v) for v in byseed.values())
    ref=next(r for r in S if r['cond']==cond and r['controller']==controller)
    track.append(dict(cond=cond,controller=controller,fb=rs[0]['fb'],ff_input=rs[0]['ff_input'],n=len(rs),n_seeds=len(byseed),
        n_groups=len(set(r['group'] for r in rs)),n_episodes=len(set(r['episode'] for r in rs)),
        rmse_mrad=value*1000,original_mrad=float(ref['rmse'])*1000,difference_mrad=(value-float(ref['rmse']))*1000,
        pooled_rms_mrad=np.sqrt(mean(float(r['rmse'])**2 for r in rs))*1000,fail_rate=mean(yes(r['failed']) for r in rs)))
save('V3_E29_tracking.csv',track)

F=read(sim/'e27_filtered.csv'); ES=read(sim/'e27_ext_summary.csv'); EP=read(sim/'e27_ext_episodes.csv')
audit['E27_ext_duplicate_keys']=duplicate_count(EP,['seed','cond','setting','group','candidate','filter','traj'])
ext=[]
for setting in ['a','b']:
    rs=[r for r in ES if r['cond']=='O1M' and r['candidate']=='B-N' and r['filter']=='5Hz' and r['joint']=='all' and r['setting']==setting and r['seed'] in ['0','1','2','3','4']]
    eps=[r for r in EP if r['cond']=='O1M' and r['candidate']=='B-N' and r['filter']=='5Hz' and r['setting']==setting]
    cells=groups(eps,['seed','group'])
    cell_rms={k:float(np.sqrt(mean(float(r['rmse_all'])**2 for r in v))) for k,v in cells.items()}
    seeds=sorted(set(k[0] for k in cells))
    fromepisodes=mean(mean(v for k,v in cell_rms.items() if k[0]==s) for s in seeds)
    ext.append(dict(setting=setting,cond='O1M',candidate='B-N',filter='5Hz',joint='all',n_seed=len(rs),
        n_episode_rows=len(eps),rmse_err=mean(float(r['rmse_err']) for r in rs),
        rmse_vs_true=mean(float(r['rmse_vs_true']) for r in rs),from_episode_rmse=fromepisodes,
        episode_minus_summary=fromepisodes-mean(float(r['rmse_err']) for r in rs)))
save('V3_E27_rounding.csv',ext)
audit['E27_MLP_zero_torque_5Hz_RMS']=mean(float(r['rmse_Nm']) for r in F if r['cond']=='O1M' and r['candidate']=='B-N' and r['fc']=='5.0' and r['joint']=='all')
audit['prediction_max_abs_difference']=max(abs(r['difference']) for r in compare)
audit['E19_max_abs_difference']=max(abs(r['difference']) for r in placement)
audit['E28_max_fail_difference']=max(abs(r['difference_fail']) for r in admit)
audit['E29_max_abs_difference_mrad']=max(abs(r['difference_mrad']) for r in track)
(OUT/'V3_checks.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(audit,indent=2,ensure_ascii=False))
print('E15',json.dumps(fam,ensure_ascii=False))
print('E19',json.dumps(placement,ensure_ascii=False))
print('E27',json.dumps(ext,ensure_ascii=False))
print('E29',json.dumps([r for r in track if r['cond']=='O1M' and r['controller'] in ['D-M:W-Q5','D-M:W-QG5','D-S:W-Q5','B-N']],ensure_ascii=False))

"""V8: read-only manuscript claim audit; independent CSV/episode calculations.
No original experiment modules are imported. Run from the project root.
"""
import csv
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/verify/V8'
OUT.mkdir(parents=True, exist_ok=True)
SECTIONS = ['abstract', 'intro', 'protocol', 'calibration', 'bandwidth', 'conclusion']
FILES = [f'manuscript/sections/nc_{s}.tex' for s in SECTIONS] + ['manuscript/highlights.tex', 'manuscript/fig/nc_fig4.pdf']
HASHES = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in FILES}


def read(name):
    with (ROOT / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def pick(name, **filters):
    selected = [r for r in read(name) if all(r[k] == str(v) for k, v in filters.items())]
    assert len(selected) == 1, (name, filters, len(selected))
    return selected[0]


def line(section, needle):
    p = f'manuscript/sections/nc_{section}.tex'
    hits = [i for i, s in enumerate((ROOT / p).read_text(encoding='utf-8').splitlines(), 1) if needle in s]
    assert hits, (p, needle)
    return f'{p}:{hits[0]}'


rows = []


def number(label, section, needle, shown, source, column, filters, digits=None, value=None, status=None):
    r = pick(source, **filters)
    v = float(r[column]) if value is None else value
    delta = float(shown) - v
    expected = v if digits is None else round(v, digits)
    if status is None:
        status = '一致' if abs(delta) < 1e-12 else ('舍入差' if abs(float(shown) - expected) < 1e-12 else '不一致')
    rows.append(dict(item=label, location=line(section, needle), manuscript=shown, source=source,
                     column=column, filters=json.dumps(filters, ensure_ascii=False), unrounded=v,
                     difference=delta, verdict=status))


BASE = 'results/sim/'
for cond, rho, vals in [('pr21_0.50', .5, [-.0012, -.0020, -.0005, -.0031]),
                        ('pr21_0.70', .7, [.0010, -.0002, .0025, -.0006])]:
    f = dict(cond=cond, quantity='J_W1(STE)-J_W1(new_m0)')
    for c, sh in zip(['point', 'ci_lo', 'ci_hi'], vals[:3]):
        number(f'21通道 rho={rho} STE−m0 {c}', 'calibration', 'Perturbing all 21', sh,
               BASE+'e39_front_e39_e32.csv', c, f, 4)
    number(f'21通道 rho={rho} Delta1', 'calibration', 'Perturbing all 21', vals[3],
           BASE+'e39_front_e39_e31.csv', 'point', dict(cond=cond, quantity='Delta_W1'), 4)
    number(f'21通道 rho={rho} 通道数', 'calibration', 'Perturbing all 21', 21,
           BASE+'e39_front_e39_e31.csv', 'n_ch', dict(cond=cond, quantity='Delta_W1'))
    number(f'21通道 rho={rho} 噪声标准差', 'calibration', 'Perturbing all 21', rho,
           BASE+'e39_front_e39_e31.csv', 'rho', dict(cond=cond, quantity='Delta_W1'))

for d, sh, old in [('D-S', .00002, .0065), ('D-M', -.000007, .0062)]:
    for front, shown, digits in [('full_diff', sh, 5 if d == 'D-S' else 6), ('full', old, 4)]:
        number(f'O1-M {d} {front}−oracle', 'calibration', 'H9 holds', shown,
               BASE+'e39_front_e39_e34.csv', 'point', dict(cond='orig_O1_0.70', stat='risk_diff',
                    **{'dict': d}, rule='W1', front=front, front_ref='oracle'), digits)
for d, vals, old in [('D-S', [.0041, .0009, .0086], .0057), ('D-M', [.0014, -.0009, .0048], .0041)]:
    f = dict(target='P1', **{'dict': d}, rule='W1', design='cross_mean', stat='S2d-S1')
    for c, sh in zip(['point', 'ci_lo', 'ci_hi'], vals):
        number(f'P1 {d} S2d−S1 {c}', 'calibration', 'H9 holds', sh,
               BASE+'e39_lf_e39_summary.csv', c, f, 4)
    f['stat'] = 'S2-S1'
    number(f'P1 {d} 原 S2−S1', 'calibration', 'H9 holds', old,
           BASE+'e39_lf_e39_summary.csv', 'point', f, 4)
f = dict(target='O1-M', **{'dict': 'D-M'}, rule='Wc', design='cross_mean')
for stat, sh in [('S2-S1', .00131), ('S2d-S1', -.00006)]:
    number('E38 Wc D-M '+stat, 'calibration', 'H9 holds', sh,
           BASE+'e39_lf_e38_summary.csv', 'point', dict(**f, stat=stat), 5)
for block, sh in [('q', .489), ('qd', .491)]:
    number('O1-M '+block+' 组平均差分方差', 'calibration', 'H9 holds', sh,
           BASE+'e39_vhat_dev_blocks.csv', 'diff1', dict(cond='orig_O1_0.70', role='cal', block=block), 3)

spec = dict(pair='main', metric='phys', level='pooled')
for col, shown, digits in [('f_measured',16.8,1), ('err_f_spec',2.4,1), ('err_f_cont',.6,1),
                          ('meas_boot_lo',11.9,1), ('meas_boot_hi',23.1,1)]:
    number('E39 主对物理 '+col, 'bandwidth', 'E39 tested', shown, BASE+'e39_spec_e39.csv', col, spec, digits)
r = pick(BASE+'e39_spec_e39.csv', **spec)
number('E39 交叉点区间宽 about 11 Hz', 'bandwidth','E39 tested',11, BASE+'e39_spec_e39.csv',
       'meas_boot_hi',spec,0,value=float(r['meas_boot_hi'])-float(r['meas_boot_lo']))
for name, val in [('W5_vs_W1',9), ('W1_vs_W0',31)]:
    number('E39 拆分对 '+name,'bandwidth','Split into',val,BASE+'e39_spec_e39.csv','f_measured',
           dict(pair=name,metric='phys',level='pooled'),0)
for test, val in [('orig',16.3),('e38',15.2),('e39',16.8)]:
    src = BASE+ ('e39_spec_e39.csv' if test=='e39' else f'e39_spec_dev_{test}.csv')
    number('三套轨迹交叉点 '+test,'bandwidth','E39 tested',val,src,'f_measured',spec,1)
for cutoff, vals in [(5,[.465,.299,.632]),(40,[-.359,-.503,-.218])]:
    for suffix, val in zip(['','_lo','_hi'],vals):
        number(f'E39 反转 {cutoff} Hz{suffix}','bandwidth','On a third set',val,
               BASE+'e39_spec_e39.csv',f'diff_{cutoff}'+suffix,spec,3)

for setting,nfail,ncomp in [('F0_c20',2,10),('F15_c20',1,1)]:
    for col,shown in [('n',30),('n_fail',nfail),('n_composite_e28',ncomp)]:
        number('精确 ID '+setting+' '+col,'bandwidth','An exploratory',shown,
               BASE+'e39cl_ho_summary.csv',col,dict(setting=setting,candidate='ID-exact'))
number('反馈低通截止 Hz','bandwidth','An exploratory',15, BASE+'e39cl_ho_summary.csv','filter_hz',
       dict(setting='F15_c20',candidate='ID-exact'))
for cand,short in [('D-M:W-Q5',.26),('D-S+null:W-Q5',.29),('D-S|est:W-Q5',1.56)]:
    f=dict(setting='F15_c20',a=cand,b='D-S:W-Q5',metric='rmst_comp')
    # Middle candidate is not printed separately; retain only the endpoints as manuscript numbers.
    if cand!='D-S+null:W-Q5':
        r=pick(BASE+'e39cl_ho_paired.csv',**f)
        number(cand+' RMST 缩短量','bandwidth','An exploratory',short,BASE+'e39cl_ho_paired.csv',
               'diff',f,2,value=-float(r['diff']))
    number(cand+' 所有五个种子更短','bandwidth','An exploratory',5,BASE+'e39cl_ho_paired.csv',
           'seeds_a_smaller',f)

# Independent closed-loop calculation from original per-run records, not derived t_comp columns.
raw=[]
with tarfile.open(ROOT/'results/verify/V7/closed_raw.tar.gz') as archive:
    for member in archive.getmembers():
        if member.isfile() and member.name.endswith('.csv'):
            raw.extend(csv.DictReader(io.StringIO(archive.extractfile(member).read().decode('utf-8-sig'))))
assert len(raw)==3240
keys=[(r['setting'],r['candidate'],r['seed'],r['episode']) for r in raw]
assert len(keys)==len(set(keys))
rawchecks=[]
for setting in ['F0_c20','F15_c20']:
    z=[r for r in raw if r['setting']==setting and r['candidate']=='ID-exact']
    for metric, value in [('n',len(z)),('n_fail',sum(int(r['fail_step'])>=0 for r in z)),
                          ('n_composite_e28',sum(int(r['fail_step'])>=0 or max(abs(float(r[f'drift_final_j{j}'])) for j in range(1,8))>.5 for r in z))]:
        orig=float(pick(BASE+'e39cl_ho_summary.csv',setting=setting,candidate='ID-exact')[metric])
        rawchecks.append(dict(setting=setting,candidate='ID-exact',metric=metric,original=orig,recomputed=value,difference=value-orig))

def time_comp(r):
    steps=[int(r[k]) for k in ['fail_step','drift_cross_step'] if int(r[k])>=0]
    return min([10.]+[(s+1)/100 for s in steps])

base={(r['seed'],r['episode']):r for r in raw if r['setting']=='F15_c20' and r['candidate']=='D-S:W-Q5'}
for cand in ['D-M:W-Q5','D-S+null:W-Q5','D-S|est:W-Q5']:
    z=[r for r in raw if r['setting']=='F15_c20' and r['candidate']==cand]
    delta=np.array([time_comp(r)-time_comp(base[r['seed'],r['episode']]) for r in z])
    per_seed=[np.mean([time_comp(r)-time_comp(base[r['seed'],r['episode']]) for r in z if r['seed']==s]) for s in sorted(set(r['seed'] for r in z))]
    orig=pick(BASE+'e39cl_ho_paired.csv',setting='F15_c20',a=cand,b='D-S:W-Q5',metric='rmst_comp')
    value=float(delta.mean())
    rawchecks.append(dict(setting='F15_c20',candidate=cand,metric='delta_rmst_comp',original=float(orig['diff']),
                          recomputed=value,difference=value-float(orig['diff']),per_seed=per_seed))
    assert all(x<0 for x in per_seed)

# Development/calibration variance group checks; these are group means, not per-channel bounds.
variance=[]
for cond in ['N','P1','orig_O1_0.70']:
    for block in ['q','qd','qdd']:
        r=pick(BASE+'e39_vhat_dev_blocks.csv',cond=cond,role='cal_P1' if cond=='P1' else 'cal',block=block)
        variance.append(dict(cond=cond,block=block,orig=float(r['orig']),diff1=float(r['diff1']),v_true=float(r['v_true'])))
lfv=read(BASE+'e39_lf_vhat.csv')
rho=[]
for part in ['A','B']:
    z=[r for r in lfv if r['target']=='P1' and r['part']==part and int(r['channel'])<14]
    assert len(z)==14
    rho.append(dict(part=part,rho_orig=float(np.sqrt(np.mean([float(r['v_orig']) for r in z]))),
                    rho_diff=float(np.sqrt(np.mean([float(r['v_diff']) for r in z])))))
    number('P1 半组 '+part+' 原估计 rho','calibration','H9 holds',.280 if part=='A' else .253,
           BASE+'e39_lf_vhat.csv','v_orig',dict(target='P1',part=part,channel='0'),3,
           value=rho[-1]['rho_orig'])
    rows[-1]['filters'] = json.dumps(dict(target='P1',part=part,channel='0..13',aggregate='sqrt(mean(v_orig))'))

def strip_tex(s):
    s=re.sub(r'(?m)%.*$','',s)
    s=s.replace('\\,',' ')
    return s.strip()

texts={s:strip_tex((ROOT/f'manuscript/sections/nc_{s}.tex').read_text(encoding='utf-8')) for s in SECTIONS}
highlights=re.findall(r'\\item (.*)',(ROOT/'manuscript/highlights.tex').read_text(encoding='utf-8'))
formatting=dict(abstract_space_words=len(texts['abstract'].split()),
    abstract_hyphen_split_words=len(texts['abstract'].replace('-',' ').split()),
    highlights=[dict(characters=len(h),text=h) for h in highlights],
    conclusion_digit_tokens=re.findall(r'\d+(?:\.\d+)?',re.sub(r'\\cite\{[^}]*\}','',texts['conclusion'])),
    abstract_results=['0.0210','0.0254','5 Hz'],intro_result_repeats=[],
    repeated_design_count='five surrogates appears in abstract, introduction and conclusion')

with (OUT/'numeric_claims.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with (OUT/'raw_closed_recheck.json').open('w',encoding='utf-8') as f:
    json.dump(dict(n_raw=len(raw),checks=rawchecks),f,ensure_ascii=False,indent=2)
(OUT/'format_checks.json').write_text(json.dumps(formatting,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'variance_groups.json').write_text(json.dumps(dict(groups=variance,rho=rho),ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'input_hashes.json').write_text(json.dumps(HASHES,indent=2),encoding='utf-8')
assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in HASHES.items())
print(json.dumps(dict(n_numeric_claims=len(rows),verdicts={s:sum(r['verdict']==s for r in rows) for s in set(r['verdict'] for r in rows)},
                     formatting=formatting,rawchecks=rawchecks,rho=rho),ensure_ascii=False,indent=2))

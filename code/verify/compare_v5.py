"""Join independently recomputed statistics to the original published CSV cells."""
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/verify/V5'
def read(p):
    with open(p,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def one(file,**kw):
    a=[r for r in read(ROOT/file) if all(r.get(k)==str(v) for k,v in kw.items())]
    if len(a)!=1:raise ValueError((file,kw,len(a)))
    return a[0]
rows=[]
for p in sorted(OUT.glob('*_summary.csv')):
    for r in read(p):
        name=r['item'];z=name.split('.');plat=z[0];base=f'results/{plat}/'
        if '.E31.' in name:
            f=base+'e38_e31_paired.csv';q={'Delta0':'Delta_W0','Deltac':'Delta_Wc','Delta1':'Delta_W1'}.get(z[2],z[2])
            o=one(f,cond='O1-M',quantity=q);col='point';sel=f'cond=O1-M,quantity={q}'
        elif '.E32.' in name:
            f=base+'e38_e32_summary.csv';o=one(f,cond='O1-M',quantity='J_W1',variant=z[3]);col='point';sel=f'cond=O1-M,J_W1,{z[3]}'
        elif '.E34.' in name:
            f=base+'e34_summary_e38.csv';o=one(f,test='noise_mean',cond='orig_O1_0.50',stat='Delta',dict='DS-DM',rule='W1',front=z[3],front_ref='');col='point';sel=f'noise_mean,O1-M,Delta,W1,{z[3]}'
        elif '.E35.' in name:
            f=base+'e35_summary_e38.csv';target=z[2]+('@n70101' if plat=='sim' else '@mean')
            o=one(f,target=target,dict=z[3],rule=z[4],design=z[5],stat='S2-S1');col='point';sel=f'{target},{z[3]},{z[4]},{z[5]},S2-S1'
        elif '.E36.' in name:
            if z[2]=='DS_W0':
                f=base+'e36_test_e38.csv';o=one(f,pair='main',metric=z[3],f=z[4]);col='diff';sel=f'main,{z[3]},{z[4]}'
            else:
                f=base+'e36_ref_w1_e38.csv';o=one(f,kind='endpoint',b='DS_null_W1',metric=z[3],f=z[4]);col='diff';sel=f'endpoint,DS_null_W1,{z[3]},{z[4]}'
        else:
            # Clean-risk audit compared against the supplied task's rounded values.
            f='notes/e30_33_status.md';o={'point':.0356 if z[-1]=='new' else .0277};col='point';sel='第8节N风险，四位小数'
        point=float(r['point']);orig=float(o[col]);dif=point-orig
        rows.append(dict(item=name,source=f,column=col,selector=sel,original=orig,recomputed=point,difference=dif,
                         original_ci_lo=o.get('ci_lo',''),original_ci_hi=o.get('ci_hi',''),
                         ci_lo=r['ci_lo'],ci_hi=r['ci_hi'],verdict='一致' if abs(dif)<1e-7 else ('舍入差' if '.N.' in name and abs(dif)<5e-5 else '不一致')))
for r in read(OUT/'e31_noise_sarcos.csv'):
    if r['item']!='G_c':continue
    f='results/sarcos/e38_e31_noise.csv';o=one(f,cond='O1-M',noise=r['noise'],quantity='G_c');dif=float(r['point'])-float(o['point'])
    rows.append(dict(item='sarcos.E31.G_c.noise'+r['noise'],source=f,column='point',selector='O1-M,'+r['noise'],original=float(o['point']),
                     recomputed=float(r['point']),difference=dif,original_ci_lo=o['ci_lo'],original_ci_hi=o['ci_hi'],ci_lo=r.get('ci_lo',''),ci_hi=r.get('ci_hi',''),verdict='一致' if abs(dif)<1e-7 else '不一致'))
if (OUT/'e36_crossings.csv').exists():
    for r in read(OUT/'e36_crossings.csv'):
        if r['level']!='pooled':continue
        if r['ref']=='DS_W0':
            f='results/sim/e36_crossings_e38.csv';o=one(f,pair='main',metric=r['metric'],level='pooled');col='f_measured'
        else:
            f='results/sim/e36_ref_w1_e38.csv';o=one(f,kind='crossing_measured',b='DS_null_W1',metric=r['metric'],level='pooled');col='f_cross'
        delta=float(r['crossing'])-float(o[col])
        rows.append(dict(item=f'sim.E36.{r["ref"]}.{r["metric"]}.crossing',source=f,column=col,selector='pooled',original=float(o[col]),
                         recomputed=float(r['crossing']),difference=delta,verdict='一致' if abs(delta)<1e-4 else '不一致'))
with open(OUT/'comparisons.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
print('Comparisons:',len(rows),'max differences by experiment:')
for label in ['E31','E32','E34','E35','E36']:
    vals=[abs(r['difference']) for r in rows if label in r['item']];print(label,max(vals) if vals else None)
print('Mismatches:',[r for r in rows if r['verdict']=='不一致'])

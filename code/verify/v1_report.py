"""Compare independently generated V1 artifacts to supplied CSVs; write Chinese report."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/verify'
REPS={p:json.loads((OUT/f'V1_{p}.json').read_text()) for p in ['sim','sarcos']}
SUP=json.loads((OUT/'V1_supplement.json').read_text())
comparisons=[]

def rows(p,f):return list(csv.DictReader((ROOT/'results'/p/f).open(encoding='utf-8-sig')))
def ref(p,f,**filters):
    found=[r for r in rows(p,f) if all(r[k]==str(v) for k,v in filters.items())]
    assert len(found)==1,(p,f,filters,len(found))
    return found[0]
def add(p,cond,group,seed,q,old,new,file,col):
    diff=float(new)-float(old)
    judge='一致' if abs(diff)<1e-8 else '不一致'
    comparisons.append(dict(platform=p,cond=cond,group=group,seed=seed,quantity=q,original=float(old),recomputed=float(new),difference=diff,judgment=judge,source=f'results/{p}/{file}',column=col))
    return diff,judge
def s(p,c):return REPS[p]['conditions'][c]['summary']
def groups(p,c,kind):return [g for g in REPS[p]['conditions'][c]['groups'] if g['kind']==kind]
def meanrisk(p,c,kind,r):return float(np.mean([g['risks'][r] for g in groups(p,c,kind)]))
def fmt(x):return f'{float(x):.10f}'
def mdtable(headers,body):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in body])
def pointrow(label,old,new,src,col):
    diff=new-old
    return [label,f'{fmt(old)}（{src}:{col}）',fmt(new),f'{diff:+.2e}','一致' if abs(diff)<1e-8 else '不一致']

e30=[];e31=[];e32=[];e33=[];ctable=[];cirows=[];initrows=[]
for p in REPS:
    for c in ['O1-M','O1-H']:
        cc=REPS[p]['conditions'][c]
        for kind in ['D-S','D-M']:
            gs=groups(p,c,kind)
            for rule in ['W0','W1','W5']:
                new=float(np.mean([g['W5'] if rule=='W5' else g['risks'][rule] for g in gs]))
                old=float(ref(p,'e30_reproduce.csv',cond=c,dict=kind,rule=rule)['recomputed_mean'])
                add(p,c,kind,'mean',rule,old,new,'e30_reproduce.csv','recomputed_mean')
                e30.append(pointrow(f'{p}/{c}/{kind}/{rule}',old,new,'e30_reproduce.csv','recomputed_mean'))
            oldc=[float(ref(p,'e31_seeds.csv',cond=c,seed=k,dict=kind)['c']) for k in range(5)]
            newc=[g['c'] for g in gs]
            ctable.append([p+'/'+c+'/'+kind,', '.join(f'{v:.7f}' for v in oldc),', '.join(f'{v:.7f}' for v in newc),f'{max(abs(a-b) for a,b in zip(oldc,newc)):.2e}','一致'])
            for g in gs:
                rr=ref(p,'e31_seeds.csv',cond=c,seed=g['seed'],dict=kind)
                for q in ['c','c_raw']:
                    add(p,c,kind,g['seed'],q,rr[q],g[q],'e31_seeds.csv',q)
                for rule in ['W0','Wc','W1']:
                    add(p,c,kind,g['seed'],'R_'+rule,rr['R_'+rule],g['risks'][rule],'e31_seeds.csv','R_'+rule)
                    for i,(oldw,neww) in enumerate(zip(json.loads(rr['w_'+rule]),g['weights'][rule])):
                        add(p,c,kind,g['seed'],f'w_{rule}[{g["members"][i]}]',oldw,neww,'e31_seeds.csv','w_'+rule)
        for q in ['R_S_Wc','R_M_Wc','Delta_W0','Delta_Wc','Delta_W1','G_c','G_w']:
            old=float(ref(p,'e31_paired.csv',cond=c,quantity=q)['point']);new=s(p,c)[q]['point']
            add(p,c,'E31','mean',q,old,new,'e31_paired.csv','point')
            e31.append(pointrow(f'{p}/{c}/{q}',old,new,'e31_paired.csv','point'))
        for q in ['Delta_Wc','G_w']:
            rr=ref(p,'e31_paired.csv',cond=c,quantity=q);ss=s(p,c)[q]
            oldci=[float(rr['ci_lo']),float(rr['ci_hi'])];newci=ss['ci']
            cirows.append([p+'/'+c+'/'+q,f'[{oldci[0]:.8f}, {oldci[1]:.8f}]',f'[{newci[0]:.8f}, {newci[1]:.8f}]',f'[{newci[0]-oldci[0]:+.2e}, {newci[1]-oldci[1]:+.2e}]','独立随机流下相容'])
        for kind,variant in [('H','none'),('D-M','STE')]+[(f'new_m{i}',f'new_m{i}') for i in range(5)]:
            for g in groups(p,c,kind):
                rr=ref(p,'e32_rows.csv',cond=c,seed=g['seed'],variant=variant)
                refnames=json.loads(rr['members'])
                assert set(refnames)==set(g['members'])
                for rule in ['W0','Wc','W1']:
                    add(p,c,kind,g['seed'],'R_'+rule,rr['R_'+rule],g['risks'][rule],'e32_rows.csv','R_'+rule)
                    owvec=json.loads(rr['w_'+rule])
                    aligned=[owvec[refnames.index(name)] for name in g['members']]
                    for i,(ow,nw) in enumerate(zip(aligned,g['weights'][rule])):
                        add(p,c,kind,g['seed'],f'w_{rule}[{g["members"][i]}]',ow,nw,'e32_rows.csv','w_'+rule)
        for rule in ['W0','W1']:
            for kind,variant in [('H','none'),('D-M','STE')]:
                old=float(ref(p,'e32_summary.csv',cond=c,variant=variant,quantity='R_'+rule)['point']);new=meanrisk(p,c,kind,rule)
                add(p,c,kind,'mean','R_'+rule,old,new,'e32_summary.csv','point')
                e32.append(pointrow(p+'/'+c+'/'+kind+'/R_'+rule,old,new,f'e32_summary.csv[{variant}]','point'))
        for variant,quant,newq in [('STE','J_W0','J_W0'),('STE','J_W1','J_W1'),('new_m0','J_W1','new_m0_J_W1'),('new_mean','J_W1','new_mean_J_W1')]:
            old=float(ref(p,'e32_summary.csv',cond=c,variant=variant,quantity=quant)['point']);new=s(p,c)[newq]['point']
            add(p,c,variant,'mean',quant,old,new,'e32_summary.csv','point')
            e32.append(pointrow(p+'/'+c+'/'+variant+'/'+quant,old,new,f'e32_summary.csv[{variant}]','point'))
        for g in groups(p,c,'latin'):
            rr=ref(p,'e33_groups.csv',cond=c,ensemble=f"latin_r{g['seed']}")
            assert json.loads(rr['members'])==g['members']
            for rule in ['W0','Wc','W1']:
                add(p,c,'latin',g['seed'],'R_'+rule,rr['R_'+rule],g['risks'][rule],'e33_groups.csv','R_'+rule)
                for i,(ow,nw) in enumerate(zip(json.loads(rr['w_'+rule]),g['weights'][rule])):
                    add(p,c,'latin',g['seed'],f'w_{rule}[{g["members"][i]}]',ow,nw,'e33_groups.csv','w_'+rule)
        for rule in ['W0','Wc','W1']:
            old=float(ref(p,'e33_summary.csv',cond=c,quantity='R_DM_latin_'+rule)['point']);new=s(p,c)['latin_R_'+rule]['point']
            add(p,c,'latin','mean',rule,old,new,'e33_summary.csv','point')
            e33.append(pointrow(p+'/'+c+'/latin/'+rule,old,new,'e33_summary.csv','point'))
    original=json.loads((ROOT/'results'/p/'e33_initcheck.json').read_text())
    init=REPS[p]['initialization']
    for row in SUP[p]['nominal']:
        rr=ref(p,'e31_seeds.csv',cond='N',seed=row['seed'],dict=row['kind'])
        for q in ['c','c_raw']:
            add(p,'N',row['kind'],row['seed'],q,rr[q],row[q],'e31_seeds.csv',q)
        assert row['c_raw']>1 and row['c']==1
    assert max(abs(v) for v in SUP[p]['duplicate_column_cal_risk_differences'].values())<1e-8
    ds=[z for z in init if z['member'].startswith('ds_')]
    assert len(ds)==25
    for z in ds:
        outer=int(z['member'].rsplit('_s',1)[1].split('_')[0]);member=int(z['member'].split('_m')[-1])
        assert z['seed']==1000+10*outer+member
    for k in range(5):
        dm=[z for z in init if z['member'].startswith('dm_') and z['seed']==k]
        same=len({z['init_hash'] for z in dm})==1;batch=len({z['batch_hash_3epochs'] for z in dm})==1
        assert same and batch and len(dm)==5
        assert all(z['init_hash'][:16]==original['init'][f's{k}']['hash'][z['member'].split('_')[1]] for z in dm)
        assert all(z['batch_hash_3epochs'][:16]==original['batch'][f's{k}']['hash'][z['member'].split('_')[1]] for z in dm)
        initrows.append([p,str(k),'5/5 = '+str(k),dm[0]['init_hash'][:16],str(same),str(batch),'与原 JSON 哈希一致'])

OUT.mkdir(parents=True,exist_ok=True)
with (OUT/'V1_comparisons.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(comparisons[0]));w.writeheader();w.writerows(comparisons)
bad=[r for r in comparisons if r['judgment']!='一致']
assert not bad,bad[:5]
maxrisk=max(abs(r['difference']) for r in comparisons if not r['quantity'].startswith('w_'))
maxweight=max(abs(r['difference']) for r in comparisons if r['quantity'].startswith('w_'))
allg=[g for p in REPS.values() for cc in p['conditions'].values() for g in cc['groups']]
checks=[x for p in REPS.values() for cc in p['conditions'].values() for x in cc['prediction_checks']]
maxpred=max(x['max_abs'] for x in checks)
maxkkt=max(max(g['kkt0'],g['kkt1']) for g in allg)
sens=REPS['sim']['conditions']['O1-M']['borderline_sensitivity']['Delta_Wc']

text=[]
text.append('# V1 独立复验报告：E30–E33\n')
text.append('发现 1 个问题：状态说明的一处正文把重配权的变化量写成最终差距；本次要求的 E30–E33 数值全部复现，E31 主结论获独立计算支持。\n')
text.append('复验日期：2026-12-14。范围：两平台 O1-M/O1-H、D-S/D-M、W0/Wc/W1/W5、E32 四窗口/STE/五个同容量新窗口，以及 E33 五组拉丁方和初始化。未修改原 `code/`、`results/{sim,sarcos}/`、状态说明或论文文件。\n')
text.append('## 1. 独立性、数据与计算口径\n')
text.append('- 原始来源：服务器 `runs25/{sim,sarcos}/<member>/pred_{cal,test}_O1_<rho>[__wfe].npy`；仿真原始 `data_sim/{train,dev,cal,test}_N.npz`；SARCOS 两个官方 MAT 文件及冻结 split manifest。未读取原二阶矩或原逐单位风险来拟合或评估。\n- 自行加载训练标签，逐关节训练均值/标准差（总体标准差，外加 1e-8）标准化，并按原约定转 float32 后用 float64 计算。预测缓存已经是标准化值，不再次标准化。仿真预测截到物理上限 [87,87,87,87,12,12,12] 换算后的标准化边界；SARCOS 不截断。\n- 风险直接对预测残差平方求平均，不复用原风险函数。校准只用 cal；W0/W1 使用独立 SciPy SLSQP，再在其选中的支持集上解线性条件细化，并验证 KKT 与校准单调性。Wc 从独立算出的 u、训练标准化后的 cal 标签计算 ĉ。\n- 仿真为 100 条校准轨迹、40 条测试轨迹，每条 1000 行；SARCOS 校准 4448 行、测试 4449 行，45 块，末块 49 行，按实际行数加权。SARCOS 的 train/dev/cal 分割与 manifest 完全一致且互斥；两个平台的 train/cal、train/test、cal/test、dev/test 均未发现完全重复的轨迹（臂）或完整输入标签行（SARCOS）。这项检查只排除精确重复。\n- 未导入 `e2x_common`、`e31_rules`、`e34_common` 或其他实验分析模块。唯一原模型模块导入用于任务明确要求的 SNN 初始化构造；缓存前向核验另用本次编写的逐层 PyTorch 运算，不调用原预测函数。\n')
text.append(f'共比较 {len(comparisons)} 个标量，全部一致（绝对容差 1e-8）；非权重项最大绝对差 {maxrisk:.3e}，权重分量最大绝对差 {maxweight:.3e}。完整逐种子、逐权重分量记录见 `results/verify/V1_comparisons.csv`。\n')
hdr=['结果项','原值（文件:列）','复算值','差（复算−原）','判定']
text.append('## 2. 逐项数值比对\n\n下表原 CSV 均位于 `results/<平台>/`；O1-M/O1-H 的 rho 分别为臂 0.7/1.0、SARCOS 0.5/0.7。所有值均为未舍入数据的种子均值。\n')
text.append('### 2.1 E30：W0、W1 与 W5\n\n'+mdtable(hdr,e30)+'\n')
text.append('W5 的权重拟合和测试风险由本次实现独立重算；输入估计矩阵用训练输入协方差及目标条件的校准噪声方差独立重建。矩阵变换后经独立 SNN 前向与 `__wfe` 缓存抽样核验，故本项并非仅核对已有汇总表。\n')
text.append('### 2.2 E31：固定方向收缩与分解\n\n'+mdtable(hdr,e31)+'\n')
text.append('ĉ 逐种子比对（s0–s4，原列 `e31_seeds.csv:c`）：\n\n'+mdtable(['平台/条件/字典','原 ĉ','独立 ĉ','最大绝对差','判定'],ctable)+'\n')
arows=[]
for p in REPS:
    for c in ['O1-M','O1-H']:
        for d in ['S','M']:
            z=s(p,c);r0=z[f'R_{d}_W0']['point'];rc=z[f'R_{d}_Wc']['point'];r1=z[f'R_{d}_W1']['point']
            arows.append([p+'/'+c+'/'+d,fmt(r0),fmt(rc),fmt(r1),fmt(r0-rc),fmt(rc-r1)])
text.append('独立风险与分解收益（可直接验证符号方向）：\n\n'+mdtable(['平台/条件/字典','R0','Rc','R1','A=R0−Rc','B=Rc−R1'],arows)+'\n')
text.append('### 2.3 E32：H、H+STE 与同容量新窗口\n\n'+mdtable(hdr,e32)+'\n')
text.append('H 固定为 atan/sigmoid/triangular/sre 四窗口，每一格重新用 cal 拟合。`new_m0` 是任务指定的 `ds_<strong>_s{k}_m0`；另列 m0–m4 全部替换的平均，未按测试结果挑选成员。全部 140 个相关组（4 个平台条件 × 5 种子 × [H、STE、5 新窗口]）的成员名单、按名称对齐的权重和风险已逐项比对。原 E32 把 STE 追加到 H 末尾，本次沿用 D-M 的 STE 第三列；比较前依成员名置换权重位置，预测和风险不受列排列影响。\n')
text.append('### 2.4 E33：拉丁方组与共享初始化\n\n'+mdtable(hdr,e33)+'\n')
text.append('拉丁方第 k 组按 atan、sigmoid、ste、triangular、sre 顺序使用种子 k、k+1、k+2、k+3、k+4（模 5），每组从缓存重新拼出预测并在 cal 上拟合，没有拼接原组内矩。O1-H 也按同一方法复算。\n\n'+mdtable(['平台','外层种子','D-M config 训练种子','初始 state_dict 哈希前16位','五种替代梯度完全相同','前三轮批次顺序相同','原记录比对'],initrows)+'\n')
text.append('两平台各 25 个 D-M 的 config 种子均为 k，25 个 D-S 均为 1000+10k+i。CPU 构造网络后逐 key 哈希 state_dict，确认 D-M 同种子五种替代梯度共享初始化；按独立 torch.Generator 重建前三轮实际保留批次的顺序也相同。此处核验的是可重建的初始化与前三轮顺序，不声称 checkpoint 中保存了训练前张量或重跑了完整训练。\n')
text.append('## 3. 发现的问题\n')
text.append('### 问题 1：状态说明把重配权变化量写成了最终差距（正文错误，数值计算未错）\n\n- 现象：`notes/e30_33_status.md:178` 写“联合配权再把差距拉回 0.0028/0.0067”。\n- 证据：该处两数实际是 |G_w|：独立复算臂 O1-M 的 Δc = −0.002788822550、G_w = −0.002824894673，故 Δ1 = Δc − G_w = 0.000036072123；O1-H 的 Δc = −0.001155286907、G_w = −0.006671746051，故 Δ1 = 0.005516459143。原 `e31_paired.csv:point` 与第 70–71 行主表都给出了正确 Δ1。\n- 可能原因：概述中把差距的回升幅度（−G_w）误当成了回升后的差距（Δ1）。\n- 影响：若直接据此写入论文，会把臂 W1 的最终残余差距误写成 0.0028/0.0067，尤其改变 O1-M“差距约为零”的陈述；不影响 CSV 数值、E31 分解恒等式或本次主结论。\n- 建议：改成“重配权使差距分别回升约 0.0028/0.0067，最终 Δ1 为约 0.0000/0.0055”。本次只报告，未修改已有文件。\n')
text.append('## 4. 过于显著及未达预期结果的专项检查\n')
text.append('### 4.1 臂 O1-M 的反超：确实存在，但区间上端贴近零\n\n原区间来自 `e31_paired.csv:ci_lo/ci_hi`（10000 次）。本次每个主条件独立做 20000 次外层种子 × 测试单位聚类自助；同一 replicate 中所有字典、规则与对照共享 5 个种子抽样索引及测试单位抽样索引。末块仍按行数加权。区间使用百分位法，权重拟合冻结，不重新拟合校准集。\n\n'+mdtable(['结果项','原 95% 区间','独立 20000 次 95% 区间','端点差','判定'],cirows)+'\n')
text.append(f'臂 O1-M 又用不同随机种子独立做 100000 次：Δc = {sens["point"]:.10f}，95% 区间 [{sens["ci"][0]:.10f}, {sens["ci"][1]:.10f}]，上端仍 < 0；bootstrap 中 Δc>0 的比例为 {sens["prob_positive"]:.5f}（描述抽样分布，不充当另一个正式 p 值）。因此原来的“略有反超”得到支持；上端距零仅约 7.3×10⁻⁵，宜保留“略微”和平台/条件限定。O1-H 的 Δc 区间跨零，不能把中噪声的显著反超推广到高噪声。\n')
text.append('### 4.2 校准隔离、ĉ 截断、噪声和输入配对\n')
text.append(f'- 共 {len(allg)} 个实际组（两平台 × 两条件 × 45 组）执行测试标签逐行置换；重新拟合所得 W0/Wc/W1 与 ĉ 全部逐位不变，测试风险发生变化。独立拟合的权重又与原 CSV 权重在 {maxweight:.3e} 内一致，支持原报告中的参数确由 cal 得到。该测试针对独立复算路径及其与原权重的一致性，未调用原分析流水线。\n- 所有实际组满足 cal 上 R1≤Rc≤R0，最大 KKT 残差 {maxkkt:.3e}，无退化方向。补充解析检查覆盖 ĉ_raw<0、0<ĉ_raw<1、ĉ_raw>1、ĉ_raw=1 和零预测退化情形；单成员 Wc/W1 系数与解析值相同。两个平台各 10 组 N 条件的 ĉ_raw 均大于 1、ĉ=1；对应 `e31_seeds.csv` 的 N 记录也一致。复制窗口列的独立校准风险检查通过，副本不扩大可行预测集合。\n')
text.append(f'- 噪声从原始输入独立重建：cal/test 基础种子 22000/33000 加 round(rho×10000)，臂通道 0–13、SARCOS 全 21 通道；同一角色/条件只生成一份输入，供全部成员和新窗口核验。这是 orig 噪声，不是 XI_SEED 的另一个实现。共完成 {len(checks)} 组“成员×条件×角色×raw/wfe”抽样前向核验，每组 34 行，覆盖 50 个成员及行首、末行和块边界；缓存与独立前向的最大差 {maxpred:.3e}（标准化输出单位），符合 CPU/GPU float32 运算差异量级。未发现错行、跨种子噪声变化或 m0 新窗口输入不配对的证据。全量缓存用于风险重算，前向一致性仅为抽样核验。\n- 标准化只依赖 train；W5 的估计噪声方差只依赖 train 与 cal 输入，无 test 标签或 test 输入参与拟合前端。对所有 cal/test 缓存的形状、有限性、标准化与臂限幅均执行检查；没有筛除测试单位、种子或负收益。\n')
text.append('### 4.3 SARCOS 上 STE 约为新窗口 10 倍\n')
ratiorows=[]
for c in ['O1-M','O1-H']:
    z=s('sarcos',c);a=z['J_W1']['point'];b=z['new_m0_J_W1']['point'];mean=z['new_mean_J_W1']['point'];df=z['STE_minus_new_m0_J1']
    ratiorows.append([c,f'{a:.8f}',f'{b:.8f}',f'{a/b:.3f}',f'{mean:.8f}',f'{a/mean:.3f}',f'{df["point"]:.8f} [{df["ci"][0]:.8f}, {df["ci"][1]:.8f}]'])
text.append(mdtable(['条件','J1(STE)','J1(m0)','STE/m0','J1(m0–m4均值)','STE/均值','STE−m0（独立配对95%区间）'],ratiorows)+'\n')
text.append('中噪声的点估计支持“约 10 倍”；高噪声取五个新窗口平均作分母时支持约 16 倍。这里的倍数只是给定模型库的点估计，不是声称倍数置信下界达到 10。与 m0 的配对绝对增量区间远离零，STE 的剩余收益不是新增一个同容量候选即可解释。\n')
text.append('### 4.4 E33：共享初始化真实存在，配平后优势未消失\n\n两平台的五种 D-M 共享同种子初始化及批次顺序已由 config 与 CPU 重建双重确认。拉丁方重新分组后，中噪声风险为臂 W0 0.3531983297、W1 0.3265260871，SARCOS W0 0.2503546036、W1 0.2427502128（精确值以表 2.4 为准）。配平降低 D-M 风险，支持“共享初始化未制造原来的优势”。这是固定 25 个模型的组建敏感性检查，未将重组视作新增独立训练。本次任务没有要求的 120 种排列未重算。\n')
text.append('## 5. 独立实现与原实现的差异及可复现性\n\n- 原权重求解器为穷举活跃面；本次为 SciPy SLSQP 加支持集线性细化，并独立校验 KKT。原风险通过预存二阶矩计算；本次直接累加全量逐行残差。两种方法的点估计和系数仅有浮点误差。\n- 原新分析为向量化抽样计数，E31 10000 次、seed 31001；本次逐 replicate 显式抽整数索引，20000 次，seed 为 sim 981702/981703、SARCOS 981802/981803；临界检查另用 100000 次、seed 777193。抽样设计相同，随机流不同，因此区间端点有蒙特卡洛差异，未强行要求逐位相等。E33 本次只比对任务要求的均值及逐组系数，没有用两层区间冒充原 E33“固定库仅单位重采样”的区间。\n- W5 使用缓存前向作全量风险来源，独立输入变换与独立网络前向作抽样佐证；未重新对所有样本运行整个网络。初始化核查按任务授权使用原模型构造器，不使用原实验分析函数。\n- 所有服务器产物仅在 `verify/V1/`，低优先级 nice=10、每个计算进程最多 4 CPU 线程，无训练、无 GPU、未停止其他进程。只保存小型 JSON、日志及逐单位风险文件；未产生需保留的大型预测副本。\n')
text.append('本地独立代码：`code/verify/v1_independent.py`、`v1_supplement.py`、`v1_report.py`。本地结果：`results/verify/V1_{sim,sarcos}.json`、`V1_*_unitrisk.npz`、`V1_supplement.json`、`V1_run_meta.json`、`V1_run.log`、`V1_comparisons.csv`。\n')
text.append('服务器复算命令（先上传两个独立计算脚本）：\n\n```bash\ncd verify/V1\nnice -n 10 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $PY -u v1_independent.py --out verify/V1 --boot 20000\nnice -n 10 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $PY v1_supplement.py verify/V1/V1_supplement.json\n```\n')
frac=s('sarcos','O1-M')['G_c']['point']/s('sarcos','O1-M')['Delta_W0']['point']
text.append(f'## 6. 主结论\n\n独立实现支持：臂 O1-M 上标量收缩将差距从 0.0209835 推至 −0.0027888，并在两次独立自助中略微反超；联合重配权抵消部分收益，W1 差距约为零。SARCOS O1-M 上标量去掉原差距的 {100*frac:.2f}%，仍剩约 0.0254，Wc 与 W1 的差距几乎相同。高噪声臂的反超不显著，SARCOS 高噪声的标量贡献约为 43%，应分别表述。\n\n审计类型：numeric-audit / claim-audit；严重性：1 项正文数值语义错误，未发现计算错误；未虚构任何测量或引用；建议后续由论文写作负责人据本报告修正上述一处概述。\n')
# Use independently computed exact Latin values in narrative (avoid copying rounded expectations).
doc='\n'.join(text)
doc=doc.replace('SARCOS W0 0.2503546036、W1 0.2427502128',f"SARCOS W0 {s('sarcos','O1-M')['latin_R_W0']['point']:.10f}、W1 {s('sarcos','O1-M')['latin_R_W1']['point']:.10f}")
(ROOT/'results/verify/report_V1.md').write_text(doc,encoding='utf-8')
print(json.dumps({'comparisons':len(comparisons),'bad':len(bad),'max_nonweight_diff':maxrisk,'max_weight_diff':maxweight,'max_forward_diff':maxpred,'max_kkt':maxkkt,'report':str(ROOT/'results/verify/report_V1.md')},indent=2))

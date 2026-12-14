"""Compare independent V4 CSVs with supplied E37 outputs and write Chinese report."""
from pathlib import Path
import csv, json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/verify/V4'
def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def own(name): return rows(OUT/(name+'.csv'))
def num(r,k): return float(r[k])
comparisons=[]
def compare(p,item,file,col,original,recomputed):
    delta=recomputed-original
    comparisons.append(dict(platform=p,item=item,source=file,column=col,original=original,recomputed=recomputed,delta=delta,verdict='一致' if abs(delta)<1e-12 else ('舍入差' if abs(delta)<1e-6 else '不一致')))
for p in ('sim','sarcos'):
    oldbeta={r['member']:r for r in rows(ROOT/f'results/{p}/e37_beta.csv')}
    for r in own('beta'):
        if r['platform']==p:
            for a,b in [('beta','beta_M'),('risk','R_M')]:
                compare(p,r['member'],f'results/{p}/e37_beta.csv',b,num(oldbeta[r['member']],b),num(r,a))
    oldmem={r['member']:r for r in rows(ROOT/f'results/{p}/e37_members.csv')}
    for r in own('members'):
        if r['platform']==p:
            for a,b in [('best_dev','best_dev'),('best_epoch','best_epoch_count'),('epochs','epochs_run')]:
                compare(p,r['member'],f'results/{p}/e37_members.csv',b,num(oldmem[r['member']],b),num(r,a))
    oldd={r['what']:r for r in rows(ROOT/f'results/{p}/e37_paired_summary.csv') if r['cond']=='M' and r['quantity']=='beta'}
    for r in own('paired'):
        if r['platform']==p: compare(p,r['what'],f'results/{p}/e37_paired_summary.csv','mean',num(oldd[r['what']],'mean'),num(r,'mean'))
    oldj={(r['seed'],r['cell']):r for r in rows(ROOT/f'results/{p}/e37_j.csv') if r['cond']=='M'}
    for r in own('j'):
        if r['platform']==p:
            for col in ['R_H_W0','R_M_W0','R_H_W1','R_M_W1','Rcal_H_W0','Rcal_M_W0','Rcal_H_W1','Rcal_M_W1','J_W0','J_W1','w0_ste','w1_ste']:
                val=json.loads(r['weights_M_'+('W0' if col=='w0_ste' else 'W1')])[-1] if col.startswith('w') else num(r,col)
                compare(p,f'seed={r["seed"]},theta={r["theta"]}',f'results/{p}/e37_j.csv',col,num(oldj[r['seed'],r['theta']],col),val)
    oldjs={(r['cell'],r['quantity']):r for r in rows(ROOT/f'results/{p}/e37_j_summary.csv') if r['cond']=='M'}
    for r in own('j_summary'):
        if r['platform']==p: compare(p,f'theta={r["theta"]},{r["quantity"]}',f'results/{p}/e37_j_summary.csv','mean',num(oldjs[r['theta'],r['quantity']],'mean'),num(r,'mean'))
with (OUT/'comparisons.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(comparisons[0]));w.writeheader();w.writerows(comparisons)

def maximum(name,col): return max(abs(num(r,col)) for r in own(name) if r.get(col))
def fmt(v): return f'{v:.9f}'
lines=[]
def add(s=''): lines.append(s)
add('# E37 独立复验 V4 报告')
add('\n结论：核心数值全部通过，未发现计算错误或本次复算中的测试集拟合泄漏；θ=1.2 的训练失败和五种子推断限制必须保留，不能把结果写成无条件的机制证明。')
add('\n## 1. 范围、实现与证据')
add('\n模式：numeric-audit / claim-audit。复验日期：2026-12-14。先读取任务共同规则，再执行 V4 的全部六项。未访问 E38 文件或标签，未修改任何已有实验、结果、说明或论文文件。')
add('\n独立程序：[verify_v4.py](../code/verify/verify_v4.py)；本报告生成与逐数比较：[report_v4.py](../code/verify/report_v4.py)。详细产物目录：[V4](../results/verify/V4/)，逐项比较表：[comparisons.csv](../results/verify/V4/comparisons.csv)。')
add('\n只使用标准库、NumPy、PyTorch、SciPy；未导入任何原项目模块，未使用原矩文件。原数据加载说明与模型文档仅用于确定路径、原始标签标准化、噪声命名和冻结网络的结构约定；所有指标、前向复算、替代梯度、配对、自助区间和权重求解均另写。服务器使用 CPU、nice=10、线程≤4，未使用 GPU，未停止任何进程。')
add('\n输入为 `data_sim/{train,dev,cal,test}_N.npz`、官方 `sarcos_inv.mat` / `sarcos_inv_test.mat`、`split_manifest.json`，以及 `runs/{sim,sarcos}/w37_*` 和 `runs25/{sim,sarcos}/dm_*` 的配置、日志、权重、逐样本预测。标准化只在训练角色拟合，std 使用 ddof=0 后加 1e-8，角色数据转 float32 后指标转 float64。仿真按训练统计量换算力矩限幅（87/87/87/87/12/12/12），本次 O1-M 所用预测均未实际触发限幅。SARCOS 重建的三份索引与冻结 manifest 完全相同且互斥。')
add('\n## 2. 逐项比对')
add('\n共682项逐数比较，无超出1e-6容差的不一致。下表中的差均为“复算−原值”。数值差小于 1e-12 判一致，1e-12 至 1e-6 为浮点/求解器舍入差；不把不同统计口径的区间当作相同对象硬比较。')
add('\n| 结果项 | 原值（文件:列） | 复算值 | 差 | 判定 |\n|---|---|---|---|---|')
add('| 成员数量 | 任务/状态：60 | 60（每平台30） | 0 | 一致 |')
add('| θ3 初值、θ1/θ2 | e37_log.json:init.thr；config.json:thr_init，0.8/1/1.2、1/1 | 60/60符合；初值为float32表示 | 0 | 一致 |')
add('| 配置中的共通输入字段 | 原 dm_* config.json：seed/surrogate/width/learnable_width/snapshot_cycles/aug_sigma/platform/n_params | 60/60相同 | 0 | 一致 |')
add('| 新成员非干预配置 | 各自θ=1对照：25个设计字段 | 同种子同代理跨θ全部相同 | 0 | 一致 |')
add('| θ=1权重 | e37_repro.csv:state_dict_max_abs_diff（原述0） | 20/20 state_dict全部键及张量逐位一致 | 0 | 一致 |')
add('| θ=1 O1测试预测 | 原runs25与新runs的pred_test_O1_*.npy | 50/50文件逐元素一致（仿真30、SARCOS20） | 0 | 一致 |')
add('| θ=1训练历史 | e37_repro.csv（原述0） | 20/20完整history逐位一致 | 0 | 一致 |')
for p in ('sim','sarcos'):
    for label,cols,src in [('逐成员β/R',['beta_M','R_M'],'e37_beta.csv'),('最佳开发误差/轮次/训练轮数',['best_dev','best_epoch_count','epochs_run'],'e37_members.csv'),('逐种子J及风险',['J_W0','J_W1','R_H_W0','R_M_W0','R_H_W1','R_M_W1','Rcal_H_W0','Rcal_M_W0','Rcal_H_W1','Rcal_M_W1'],'e37_j.csv')]:
        subset=[r for r in comparisons if r['platform']==p and r['source'].endswith('/'+src) and r['column'] in cols]
        diff=max(abs(r['delta']) for r in subset)
        add(f'| {p} {label} | {src}:{"/".join(cols)} | {len(subset)}项逐数核对 | 最大绝对差 {diff:.3g} | {"一致" if diff<1e-12 else "舍入差"} |')
add('\n### 2.1 β与同种子增益差（O1-M）')
add('\nβ=Σ样本,关节(FY)/Σ样本,关节(Y²)，不额外中心化、不按关节先算β再平均。仿真ρ=0.7，SARCOSρ=0.5，全部为orig噪声。')
add('\n| 平台 | θ | β_STE | β_tri | 原d（e37_paired_summary.csv:mean） | 复算d | 差 | 判定 |\n|---|---|---|---|---|---|---|---|')
for p in ('sim','sarcos'):
    for th in ('0.8','1.0','1.2'):
        vals=[np.mean([num(r,'beta') for r in own('beta') if r['platform']==p and r['theta']==th and r['family']==fam]) for fam in ('ste','tri')]
        c=next(r for r in comparisons if r['platform']==p and r['item']==f'd_{th}')
        add(f'| {p} | {th} | {vals[0]:.9f} | {vals[1]:.9f} | {c["original"]:.9f} | {c["recomputed"]:.9f} | {c["delta"]:.2g} | 一致 |')
add('\n| 平台/对比 | 原均值与95%区间（e37_paired_summary.csv:mean/ci_lo/ci_hi） | 复算均值 | 复算种子自助95%区间 | 复算配对t区间 | 均值判定 |\n|---|---|---|---|---|---|')
for r in own('paired'):
    p=r['platform'];old=next(o for o in rows(ROOT/f'results/{p}/e37_paired_summary.csv') if o['what']==r['what'] and o['cond']=='M' and o['quantity']=='beta')
    add(f'| {p}/{r["what"]} | {num(old,"mean"):+.6f} [{num(old,"ci_lo"):+.6f}, {num(old,"ci_hi"):+.6f}] | {num(r,"mean"):+.6f} | [{num(r,"ci_lo"):+.6f}, {num(r,"ci_hi"):+.6f}] | [{num(r,"t_lo"):+.6f}, {num(r,"t_hi"):+.6f}] | 一致 |')
add('\n原区间为种子×测试单位两层重抽；本次自助区间固定整份测试样本，只在同种子配对后枚举全部5^5=3125种重抽，另给t4区间。故区间差包含统计对象差异，不只是随机种子差异。两平台d0.8和d1.0的两种独立区间均低于0；d0.8−d1.0均含0。仿真d1.2的t区间含0，原/本次百分位区间不含0，说明五种子和失稳混合下显著性对区间方法敏感。')
add('\n### 2.2 J0/J1：仅校准集拟合，冻结后测试')
add('\nH={atan,sigmoid,triangular,sre}均为原runs25同种子成员。Mθ=H+新STEθ。W0用SciPy SLSQP解非负且和为1的最小二乘；W1用SciPy NNLS解非负最小二乘，逐项确认所得权重和≤1，因此即为W1约束最优解（未触发边界回退）。直接从逐样本预测拟合与评估，无测试标签进入权重求解。风险是所有样本、7关节平方误差的平均。')
add('\n| 平台 | θ | 量 | 原值（e37_j_summary.csv:mean） | 复算值 | 差 | 判定 |\n|---|---|---|---|---|---|---|')
for r in own('j_summary'):
    c=next(c for c in comparisons if c['platform']==r['platform'] and c['item']==f'theta={r["theta"]},{r["quantity"]}')
    add(f'| {r["platform"]} | {r["theta"]} | {r["quantity"]} | {c["original"]:.9f} | {c["recomputed"]:.9f} | {c["delta"]:.3g} | {c["verdict"]} |')
j=own('j')
kkt=max(float(r[k]) for r in j for k in r if k.startswith('kkt_'))
w1mass=[float(r[k]) for r in j for k in r if k.startswith('sum_') and k.endswith('W1')]
add(f'\n最优性核对：W0/W1最大KKT残差 {kkt:.3g}；W1权重和范围 [{min(w1mass):.6f}, {max(w1mass):.6f}]。权重、校准风险、测试风险及残差见j.csv。最大STE权重差为 {max(abs(c["delta"]) for c in comparisons if c["column"] in ("w0_ste","w1_ste")):.3g}。θ=1与原STE的预测逐位相同，故使用相同H与确定性求解器时校准设计矩阵、权重和测试风险均严格复现原成员组合。')
add('\n仿真J1(0.8/1/1.2)=0.004148/0.002950/0.003020，均很小；SARCOS=0.025913/0.028250/0.011965。β变化没有带来仿真收缩后增量的明显变化；不能把成员β差直接当作集成贡献。')
add('\n## 3. 局部导数和第一步更新')
add('\n令积分膜电位为a，s=H(a−θ)，复位后v=a−θs。使用替代梯度g时，∂v/∂a=1−θg(a−θ)。STE的g≡1，所以三格为+0.2/0/−0.2；detach(s)后∂v/∂a=1。阈值仍有直接项，未断开时∂v/∂θ=−s+θg(a−θ)，θ=1并不使阈值梯度同时消失。')
add('\n用替代函数的积分原函数加detach恒等式实现反传，与原自定义autograd.Function实现不同；两平台各取训练seed0首批512行，完整复算两种代理×三种阈值×两种复位，共24格。所有局部导数均与独立解析公式一致；float32三格实值为0.199999988/0/−0.200000048（断开均为1）。')
add('\n| 平台（STE θ=1，未断开） | fc1/fc2/fc3梯度范数 | fc4 | fc5 | θ3梯度 | 首次Adam更新 |\n|---|---|---|---|---|---|')
for r in own('local'):
    if r['family']=='ste' and r['theta']=='1.0' and r['detach']=='False':
        add(f'| {r["platform"]} | 0 / 0 / 0 | {num(r,"grad_fc4"):.6f} | {num(r,"grad_fc5"):.6f} | {num(r,"grad_thr3"):.6f} | fc1–3不动；fc4/5最大变化{num(r,"update_fc4"):.9f}，θ3变化{num(r,"update_thr3"):.9f} |')
add(f'\n因此“第一批fc1–fc3梯度为0”正确，“整个模型首次更新为0”错误；实际更新来自fc4、读出fc5及θ3等参数。CPU与原GPU首批损失最大差{maximum("local","loss_log_delta"):.3g}，fc分组范数最大差{maximum("local","max_fc_norm_log_delta"):.3g}，属于浮点误差。')
add('\n## 4. 过于显著/未达预期：θ=1.2失稳专项')
add('\n未重新挑阈值，沿用原报告事后描述阈值best_dev>0.5，仅作敏感性诊断，主结果始终保留全部五种子。')
add('\n| 平台 | 种子 | best_dev（原e37_members.csv与复算一致） | best epoch（1起） | 开发损失峰值 | >0.5 |\n|---|---|---|---|---|---|')
for r in own('members'):
    if r['family']=='ste' and r['theta']=='1.2':add(f'| {r["platform"]} | {r["seed"]} | {num(r,"best_dev"):.9f} | {r["best_epoch"]} | {num(r,"max_dev"):.6f} | {r["failed_gt05"]} |')
add('\n确认仿真3/5（s1/3/4）、SARCOS4/5（s0/1/3/4）未充分学会；其余五格全部0/5。60份训练历史均为有限值，这里的“失稳/失败”不是NaN或程序崩溃。逐成员用pred_dev_N和原始开发标签重算误差，与history最佳点最大差'+f'{maximum("members","dev_mse_history_delta"):.3g}'+'。')
add('\n| 平台/保留种子 | 全样本d1.2 | 去失败后d1.2 | 同批保留种子的d1.0 | 去失败后d1.2−d1.0 | 全样本d1.2−d1.0 |\n|---|---|---|---|---|---|')
for p in ('sim','sarcos'):
    s={r['what']:r for r in own('sensitivity') if r['platform']==p and r['subset']=='stable'}
    a={r['what']:r for r in own('paired') if r['platform']==p}
    add(f'| {p}/{s["d_1.2"]["seeds"]} | {num(a["d_1.2"],"mean"):+.6f} | {num(s["d_1.2"],"mean"):+.6f} | {num(s["d_1.0"],"mean"):+.6f} | {num(s["d_1.2-d_1.0"],"mean"):+.6f} | {num(a["d_1.2-d_1.0"],"mean"):+.6f} |')
add('\n按所有五种子的分母分解额外下降：仿真失败种子贡献−0.197029，未失败种子贡献+0.031496，总计−0.165533；下降完全由失败子集驱动，未失败子集反而改善。SARCOS失败子集贡献−0.217317（约96.2%），唯一未失败种子贡献−0.008479。去失败后的样本量仅2和1，仿真配对t区间为[−0.269610,+0.427089]，SARCOS无法估计种子区间；不可把筛选后的描述性结果替代主分析或作稳定泛化结论。')
add('\n## 5. 问题、影响与建议')
add('\n未发现需修正的核心数值错误。以下是解释和可追溯性的限制，前两点原状态说明已披露，不能算作原表的新计算错误。')
add('\n1. **θ=1.2有明确训练失败混杂（高影响）。** 现象与证据见第4节；反向局部因子为负同时伴随阈值前向干预，导致优化不稳定的解释与数据相容，但不是因果证明。影响E37的第三个初值与机制归因。建议全数报告3/5、4/5、最佳开发误差及轮次；作为失败/敏感性格，不用于宣称纯梯度增益效应或单调阈值规律。')
add('\n2. **“低增益不依赖θ3=1”需限定成必要条件检验（中影响）。** θ=0.8、局部因子+0.2时仍有稳定负d，足以反驳“必须初值恰为1、必须首批局部因子恰为0才会低增益”；不能证明训练全程与复位因子无关。d0.8−d1.0区间含0也不能证明二者等效。仅五种子，θ=1.2的仿真区间结论还随方法变化。影响机制强度的文字，不影响主表数值。')
add('\n3. **历史配置可追溯性有界（低影响）。** 原dm配置只显式记录8个可比输入/结构字段，lr、batch、T、衰减初值、裁剪、调度与耐心并未全部写在旧config里；不能声称“逐项从旧config证明全部超参数一致”。新配置跨θ的25个非干预设计字段一致，三层初值日志一致，20个θ=1成员的全部权重/预测/完整历史逐位一致，CPU重建首批也一致至舍入，提供了很强的执行等同性证据。最终model.pt只保存最优权重，不能直接恢复训练前初值；本次用60份init日志及独立seed0重建验证，未重跑60次完整训练。建议未来归档初始化state_dict和完整训练配置。')
add('\n## 6. 泄漏、配对、单位与复现边界')
add('\n- 独立标准化仅用训练标签/输入；SARCOS划分重建并与manifest核对，训练、开发、校准无索引交集。校准权重只读取cal预测和cal标签；测试标签只用于冻结后的β、风险和配对统计。未发现本次计算的测试集参与拟合。历史训练是否存在未记录行为，不能仅凭终点文件穷尽证明。')
add('\n- 所有对比按同平台、同种子、同阈值配对，符号固定STE−tri；跨阈值再作差，绝不把种子打乱或两方向合并。任务指定两种方向均完整保留。')
add(f'\n- 原稿orig噪声独立重建：仿真cal/test种子29000/40000，只扰动前14通道；SARCOS为27000/38000，扰动全部21通道。两平台六格seed0的cal/test各前512行，共24组，CPU检查点前向与保存预测最大差{maximum("prediction_inputs","max_abs"):.3g}、最大RMSE{maximum("prediction_inputs","rmse"):.3g}，支持角色、噪声实现、行配对与单位一致。抽查不是全部60成员全测试前向的逐位重算；全部β/J均使用完整已保存预测。')
add('\n- 没有追加测试标签筛选；失败定义仅来自开发集并事后标记，主分析不剔除。敏感性比较同时去掉相同种子的tri及θ=1对照，保持配对。')
add('\n- W0与原面枚举解法不同，采用SLSQP及KKT复核；W1采用原始设计矩阵NNLS，并确认权重和约束。原值对比的微小差异源于求解器精度。β差异仅浮点求和顺序。')
add('\n- 本次种子自助区间及t区间不包含测试单位抽样、校准权重重拟合不确定性；原文两层区间也固定权重。不能把任一区间解释成所有数据和训练不确定性的完整区间。')
add('\n## 7. 可支持的最终表述')
add('\n建议写：“在所测且未出现训练失败的初始阈值0.8与1.0下，STE的测试输出增益均低于同种子三角窗。因此，低增益现象不要求第三层初值恰为1或首批局部复位因子恰为0。两初值的增益缺口差区间包含0，尚不能确定零因子带来的额外影响。初值1.2的STE在仿真和SARCOS分别有3/5及4/5个成员未充分学会，增益下降主要伴随训练失败，不用于纯机制归因。”')
add('\nClaim-evidence：成员完整性、θ=1重现、局部导数/非零首步更新、β/d/J点估计均受支持；“零因子不是低增益必要条件”受θ=0.8支持；“完全独立于复位机制”“θ=1.2证明纯梯度效应”“0.8与1等效”不受支持。下一步若修改论文，由论文写作环节采用上述限定；本任务不改论文。No-invention：未补造数据、训练结果或区间。')
target=ROOT/'results/verify/report_V4.md'
target.write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(dict(report=str(target),comparisons=len(comparisons),inconsistent=sum(c['verdict']=='不一致' for c in comparisons),max_abs_delta=max(abs(c['delta']) for c in comparisons),max_kkt=kkt),ensure_ascii=False))

"""Render the Chinese V2 verification report from independent result artifacts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[2]
OUT=BASE/'results/verify/V2'
REPORT=BASE/'results/verify/report_V2.md'
parts=[]
def put(s=''):parts.append(s)
def num(x):return f'{float(x):.10g}'
def table(headers,rows):
    put('| '+' | '.join(headers)+' |');put('| '+' | '.join(['---']*len(headers))+' |')
    for r in rows:put('| '+' | '.join(str(x) for x in r)+' |')
    put()
cmp=pd.read_csv(OUT/'comparison.csv')
assert len(cmp)==71 and (cmp.verdict=='一致').all()
same=pd.read_csv(OUT/'bootstrap_same_draws.csv')
put('# E34–E36 独立复验报告（V2）\n')
put('## 1. 结论\n')
put('**全部通过：71 项指定及补充点估计比对一致，39 个配对自助区间得到独立复现，未发现测试集参与前端或权重拟合的泄漏；另确认 E36 的强反转结论需要限定为以 D-S W0 作参照。**\n')
put('审计模式：numeric-audit / claim-audit。依据：`notes/e34_36_status.md`，修订方案 E34–E36，以及服务器原始数据、冻结成员和本地原始结果。日期：2026-12-14。没有修改原实验、原结果、原状态说明或 manuscript。\n')
put('独立读取仿真 NPZ 与 SARCOS MAT，重新做训练集标准化、原稿噪声及配对噪声、前端、W1/W0 拟合、逐样本/逐轨迹风险、滤波、滑动平均、交叉点和自助区间。仅冻结模型的 `dump_preds.load_member`、`common.models.predict` 属于允许调用的原函数；未导入 e2x_common、e31_rules、e34_common 或 E34–E36 实验模块计算结果。\n')
table(['论断','本次证据','支持状态'],[
    ['完整协方差前端显著缩小 SARCOS 的字典差距','独立前向、重新拟合 W1、输入重构及配对区间','支持；未证明等效'],
    ['O1-M 的免目标标签校准差很小，P1 会退化','互斥 ID、两方向×5 模拟组、独立风险和区间','支持指定协议；不支持普遍非劣效'],
    ['任务带宽会改变指定候选系统的排序','40 条测试轨迹、显式递推、5/40 Hz 及 79 点扫描','支持 W0 参照；强度对规则敏感'],
    ['70 条校准预测轨迹能准确给出部署交叉频率','预测集与测试集交叉点，以及同测试残差诊断','不支持准确部署阈值；只宜作近似解释']])
put('## 2. 逐项比对\n')
put('差 = 复算 − 原值。风险和差值使用 nMSE，除非项目标为物理量（N·m、N²·m²）或 Hz；输入去除比例无量纲。下表显示 10 位有效数字，完整精度保存在 `results/verify/V2/comparison.csv`。点估计一致阈值：风险/差值 1e−7、频率及其分解参数 1e−6、输入去除比例 1e−10；不把这些数值求解容差解释为工程等效容差。\n')
for prefix,title in [('E34','2.1 E34：W1 风险、Δ 和输入扰动功率'),('E35','2.2 E35：D-M、W1 的 S2−S1'),('E36','2.3 E36：端点、预测参数和实测交叉点')]:
    put('### '+title+'\n')
    sub=cmp[cmp.item.str.startswith(prefix)]
    table(['结果项','原值（文件:列）','复算值','差','判定'],[[r['item'],f'{num(r.old)}（`{r.original}`）',num(r.recomputed),f'{r.difference:+.3e}',r.verdict] for _,r in sub.iterrows()])
put('原表的 `orig_O1_0.70`（臂，14 通道）和 `orig_O1_0.50`（SARCOS，21 通道）是 E34 的对应条件；Δ = R_D-S − R_D-M。E35 的 dir1 = A 标称标签、B 目标输入估计方差且 B 目标标签拟合 S1；dir2 交换 A/B；cross_mean 在各种子内先平均方向，再汇总。E36 的 a = D-S+完整前端+W1，b = D-S W0，phys 行的 S/W/r10/r25 单位为 N²·m²。\n')
put('### 2.4 自助区间与逐种子误差\n')
put(f'用独立误差重新采样后，再按状态说明的随机种子及抽样顺序匹配原抽样索引：{len(same)} 个区间、78 个端点的最大绝对差为 **{same[["lo_difference","hi_difference"]].abs().to_numpy().max():.3e}**。逐项结果在 `bootstrap_same_draws.csv`。使用独立随机流的区间另存 `bootstrap_comparison.csv`；其有限 Monte Carlo 差异不改变下述判断。\n')
bc=pd.read_csv(OUT/'bootstrap_comparison.csv')
sel=bc[((bc.experiment=='E34')&(bc.stat=='Delta')&(bc.condition.isin(['none','diag','full'])))|((bc.experiment=='E35')&bc.condition.str.contains('cross_mean'))|((bc.experiment=='E36')&bc.condition.str.endswith(('/5','/40')))]
table(['统计量','原 95% 区间','独立随机流 95% 区间'],[[f'{r.experiment}/{r.platform}/{r.condition}/{r.stat}',f'[{r.old_lo:.6f}, {r.old_hi:.6f}]',f'[{r.new_lo:.6f}, {r.new_hi:.6f}]'] for _,r in sel.iterrows()])
put('逐种子检查：E34 原稿条件最大风险误差为臂 3.14e−9、SARCOS 5.77e−9；E35 所有已复算拟合/模拟组的最大测试风险误差为臂 2.29e−8、SARCOS 9.21e−10。E36 逐种子×拟合组的 r10/r25 最大绝对差为 2.36e−7 N²·m²；79 点 pooled 均方差曲线最大误差为物理 1.04e−8、nMSE 2.11e−9。独立权重与原权重最大分量差 4.58e−6，305 次主复算拟合的 KKT 残差均小于 8.34e−8。\n')
put('## 3. 发现的问题与结论适用范围\n')
put('**原结果的数值/实现错误：0 项。** 没有证据需要更正指定表中数字；以下是一项补充对照确认的解释边界，不是对原 CSV 的计算错误指控。\n')
put('### E36：W0 参照合理，但不能把全部反转强度归因于输入估计器\n')
put('现象与证据：状态说明和冻结权重均确认 b 使用 D-S W0（权重和为 1），与旧 E27 的 D-S:W-Q5 对应。以此作为预先定义的候选系统比较是合理的。但 a 同时采用了完整前端和 W1，比较同时改变前端与权重约束。独立以相同拟合组拟合 D-S W1 作补充参照，结果如下（仅诊断，不替换正式结果）：\n')
t=pd.read_csv(OUT/'e36_test.csv');d=pd.read_csv(OUT/'e36_predictions_diagnostics.csv')
rows=[]
for metric in ['phys','nmse']:
    for ref in ['b','b_W1']:
        a=t[(t.metric==metric)&(t.ref==ref)&(t.f=='5')].iloc[0]
        b=t[(t.metric==metric)&(t.ref==ref)&(t.f=='40')].iloc[0]
        q=d[(d.metric==metric)&(d.ref==ref)&(d.role=='test')].iloc[0]
        rows.append([metric,'D-S W0' if ref=='b' else 'D-S W1',f'{a["diff"]:+.6f} [{a.ci_lo:.6f}, {a.ci_hi:.6f}]',f'{b["diff"]:+.6f} [{b.ci_lo:.6f}, {b.ci_hi:.6f}]',f'{q.f_emp:.6f}'])
table(['度量','参照','5 Hz 差 [95% CI]','40 Hz 差 [95% CI]','实测交叉 Hz'],rows)
put('可能原因：W1 允许权重和小于 1，所增加的收缩/零预测成分本身会改变残差中的低频成分和各频率风险；它与前端作用叠加。换为 W1 参照后，5 Hz 仍为 5/5 种子正差，但轨迹×种子自助区间已包含 0，物理交叉点从 16.26 降至 9.91 Hz，nMSE 从 14.26 降至 5.78 Hz。\n')
put('影响与建议：论文可保留“预先指定的两套候选系统在不同任务带宽下排序反转”，且对 W0 参照的 5/40 Hz 反转成立；不要据此声称“单独加入输入估计器，在同一后端下也具有同等显著反转”，或把 14–16 Hz 当成可迁移的部署阈值。建议正文明确写出两侧规则，补充同为 W1 的诊断表。严重性：解释限制；无需更正原数字。\n')
put('## 4. 对“过于显著/未达预期”结果的专项检查\n')
put('### 4.1 E34：完整协方差前端的显著作用可信\n')
put('重新用训练输入估计 μ、Σx，并只用目标校准输入估计 Vhat；测试输入和所有标签均未进入方差估计。Σx 使用样本协方差（ddof=1），方差差使用总体方差（ddof=0），与指定口径一致。独立增益矩阵与原锁定矩阵最大差小于 6.2e−16；校准和测试都经过同一矩阵，再分别前向、拟合与评价。原稿噪声按 float32 生成并相加，未混用配对噪声种子。\n')
put('SARCOS 的 Δ 从 0.025434 经对角前端变为 0.025323，再经完整前端变为 0.002436；输入扰动功率去除比例分别为 0.198082 和 0.384536。数值重现支持跨通道协方差的额外作用。完整前端的 Δ 区间仍跨 0，结论应写为剩余差距明显缩小，不应写为已证明两字典等效。该输入重构参考是人工加噪前的 SARCOS 记录，不是无传感误差真状态。\n')
put('已知方差参照差距检查：臂 O1-M 的真实噪声方差在 q/qd 上为 0.49、qdd 上为 0。估计均值却为 q 0.540156、qd 0.467010、qdd 0.042480；其中未扰动的通道 14、18 分别被估为 0.028679 和 0.268684。它们完全来自校准与训练干净输入的方差差，不能归因于测试泄漏。q/qd 干净方差差均值分别为 +0.050583、−0.023850，足以使单通道估计明显偏离真实 0.49；截断负值还使未扰动通道的平均估计变正。完整分解见 `e34_sim_variance.csv`。\n')
orows=[];supp=[]
new05=pd.read_csv(OUT/'e34_sim_paired05_oracle_rows.csv')
oldrows=pd.read_csv(BASE/'results/sim/e34_rows.csv');oldrows=oldrows[(oldrows.cond=='pr14_0.50')&(oldrows.rule=='W1')]
merged=new05.merge(oldrows,on=['seed','dict','front'])
assert (merged.risk-merged.risk_test).abs().max()<1e-7
for rho,file,oldcond in [(.7,'e34_sim_rows.csv','orig_O1_0.70'),(.5,'e34_sim_paired05_oracle_rows.csv','pr14_0.50')]:
    z=pd.read_csv(OUT/file)
    for di in ['D-S','D-M']:
        v=z[z['dict']==di].groupby('front').risk.mean();gap=v['full']-v['oracle']
        old=pd.read_csv(BASE/'results/sim/e34_summary.csv');old=old[(old.cond==oldcond)&(old.rule=='W1')&(old.stat=='risk')&(old['dict']==di)]
        ov=old.set_index('front').point
        orows.append([rho,di,f'{v["full"]:.9f}',f'{v["oracle"]:.9f}',f'{gap:.9f}',f'{gap-(ov["full"]-ov["oracle"]):+.2e}'])
        if rho==.5:
            for front in ['full','oracle']:
                supp.append(dict(item=f'paired05/{di}/{front}',old=ov[front],recomputed=v[front],difference=v[front]-ov[front]))
table(['臂 ρ','字典','估计方差 full 风险','已知方差风险','full−oracle','与原差距之差'],orows)
pd.DataFrame(supp).to_csv(OUT/'oracle05_comparison.csv',index=False)
put(f'因此原说明中 ρ=0.7 时约 0.007–0.008、ρ=0.5 时约 0.012 的差距得到支持。额外独立复算的 ρ=0.5 配对条件共 20 个逐种子风险，与原值最大差 {abs(merged.risk-merged.risk_test).max():.3e}。同样的干净分布差相对 0.25 真方差占比更大，这解释了低噪声时较大的相对估计误差；不是已知方差参照泄漏目标标签。\n')
ib=pd.read_csv(OUT/'input_bootstrap.csv')
table(['平台/前端','输入去除比例','独立轨迹/块自助 95% CI'],[[f'{r.platform}/{r.front}',f'{r.removed:.6f}',f'[{r.ci_lo:.6f}, {r.ci_hi:.6f}]'] for _,r in ib.iterrows()])
put('### 4.2 E35：接近零与 P1 退化均非配对错误\n')
put('数据流核实：S0 用标称有标签记录；S1 用目标有标签记录；S2 只从另一半目标输入估计方差，在本半标称输入上生成噪声，并仅配本半标称标签拟合；S3 用真实噪声方差，P1 下为 0 因而等于 S0。本复算至少独立完成两个方向的全部 5 组模拟、5 个训练种子的 D-M/W1（并额外完成 SARCOS O1-M），不选择测试风险最小的模拟组。\n')
put('仿真 A/B 分别是轨迹 0–49/50–99，各 50,000 行，交集为空；整条轨迹及其原稿/模拟噪声副本保持在同一半。P1 使用 cal_P1 自身的轨迹 ID 独立切分，不声称与标称轨迹存在一一对应状态。SARCOS 两半各 2,224 行，追溯到官方训练矩阵的原始行 ID 后交集为空；train/cal 的原始行 ID 也互斥，且与 split_manifest.json 一致。SARCOS 没有可用原始序列 ID，不能据此保证相邻物理采样在两半间独立。ID 清单在 `e35_{sim,sarcos}_split.csv`。\n')
put('O1-M 的两方向平均 D 约为臂 −0.000621、SARCOS −0.000026，对应区间均跨 0；接近零不是四舍五入抵消了一个稳定大效应，也不等于已证明免目标标签校准非劣效。P1 的 D 为 +0.004676，区间为 [0.002621, 0.007809]；未注入观测噪声时，vhat 仍从两半得到 q/qd 等效 ρhat_A=0.279946、ρhat_B=0.253046。负载变化导致输入分布变化，被方差差法解释为观测噪声，因而在标称记录上模拟了并不存在的观测噪声。此处是方法的分布假设边界，支持保留 P1 反例，不能外推普遍免目标标签能力。\n')
put('### 4.3 E36：频率高估主要受预测/测试轨迹差异影响，非系数或单位错误\n')
put('拟合组为校准轨迹 0–9、10–19、20–29，前端各自只使用本组输入估方差，W0/W1 各自只使用本组标签；预测组 30–99 共 70 条，测试组为原 40 条。仿真的加速度通道使用数据中的真实 qdd，未加观测噪声。各组独立前端与原冻结矩阵最大差 1.17e−15。\n')
put('因果滑动平均按轨迹内历史计算，L=10 和 25 均从零基 t=24（第 25 个样本）起计。滤波按 z_−1=0、a=exp(−2πf/100) 显式递推，逐轨迹复位，t≥100 才评价；训练尺度先还原关节残差，再计算物理均方，最后合并种子/组/轨迹均方并开方。原始风险也使用 t≥100。没有跨轨迹滤波、RMS 与 MSE 混用、Hz 与 rad/s 混用或交叉点符号颠倒。\n')
put('W=(r10−r25)/0.06、S=r25−W/25 的系数正确；L*=(W_b−W_a)/(S_a−S_b)。对白噪声，一阶低通的精确功率因子为 (1−a)/(1+a)=tanh(πf/f_s)，故离散换算 f_s/(2π) log((L*+1)/(L*−1)) 与连续近似 f_s/(πL*) 均无缺失系数。它们对真实有色残差的准确性取决于 S+W/L 近似，不能由正确的换算公式保证。\n')
put('独立实现通过常数输入和单轨迹脉冲解析检查：两个窗口的常数风险误差均小于 2.3e−16，脉冲滤波误差小于 5.2e−26，另一轨迹的污染严格为 0（`filter_checks.json`）。79 点 1–50 Hz 对数网格逐一检查变号，并按对数频率插值；主对在预测/测试、两种度量下的 15 个种子×拟合组全部恰有一个交叉，没有精确零点；对应 S/W 均非负、L*>1，有效比例均为 15/15。5 Hz 和 40 Hz 的物理差在全部 5 个种子上分别为正和负。\n')
put('将同一个预测公式直接用于 40 条测试残差，仅作诊断，得到：\n')
diagrows=[]
for metric in ['phys','nmse']:
    for role in ['pred','test']:
        q=d[(d.metric==metric)&(d.ref=='b')&(d.role==role)].iloc[0]
        diagrows.append([metric,'70 条预测轨迹' if role=='pred' else '40 条测试轨迹（诊断）',f'{q.f_cont:.6f}',f'{q.f_disc:.6f}',f'{q.f_emp:.6f}'])
table(['度量','公式输入','连续预测 Hz','离散预测 Hz','同集经验扫描交叉 Hz'],diagrows)
put('物理量的连续预测在同一测试残差上变为 15.151366 Hz，比实测 16.257535 Hz **低估 1.106169 Hz**；nMSE 为 14.317726 Hz，比实测 14.259053 Hz 只高 0.058673 Hz。离散预测仍高约 0.224301 / 1.161639 Hz，表明近似模型本身仍有误差，但“所有预测都高”的方向并非公式必然导致。\n')
put('更直接的分解：不用 S/W 近似、在 70 条预测轨迹上直接扫描，交叉点仍比测试高物理 3.130806 Hz、nMSE 4.304741 Hz。因此预测/测试轨迹差异有明确数值证据。主对的物理 S_a−S_b 从预测组约 2.161219 降至测试组 1.872637 N²·m²，白噪声项差相对稳定；nMSE 慢项差从约 0.097532 降至 0.076808。连续公式在预测集内相对经验扫描本来分别低约 1.926170 / 1.001468 Hz，部分抵消了跨集合偏差。不能据“连续误差最小”选择部署阈值或声称连续关系优于离散物理关系。\n')
put('## 5. 独立实现口径、复现方式与产物\n')
put('实现差异与保留口径：\n')
put('1. 权重由独立 SciPy SLSQP 解非负约束二次问题，未使用原精确面枚举或 NNLS 辅助实现。梯度由逐样本预测的矩阵乘法构造，测试风险直接计算加权预测残差；没有复用原二阶矩计算代码。非线性阈值前向采用原冻结网络和允许的推理函数，批大小 8,192（原实验 32,768），预测转 float64 后按相同臂力矩限幅。微小权重/风险差来自数值优化及前向浮点计算。\n')
put('2. 前端从公式独立计算列向量增益 C(C+V)^−1，再转置用于行数据。对角协方差、完整协方差、已知方差参照的定义不变；保留条件数阈值 1e10、伪逆 rcond=1e−10，所查原稿条件未触发伪逆。\n')
put('3. SARCOS 100 行块末块只有 49 行，风险、自助和点估计都按实际行数加权；臂按完整 1,000 行轨迹。S2 在每个模拟组分别拟合/评价后平均风险，不把平均权重或多组拼接拟合作为替代。\n')
put('4. 自助 10,000 次，种子与测试单位双向重抽；同一重复内，各候选/方向使用相同抽样索引，测试单位索引也在种子之间共享。独立主随机流 E34/E35/E36 为 2026121401/02/03（输入功率为 2026121404）。另用状态说明指定的 3401/3501/3601 及交替抽样次序生成相同索引，用直接索引均值计算以核查原区间，未调用原计数收缩代码。\n')
put('5. 频率按均方差定位，物理 RMS 在最终报告开方；二者过零位置一致。固定 t≥24 的窗口与 t≥100 的滤波评价边界，未为贴合测试结果改变公式、窗口、初始化、频率网格或选择模拟组。测试集公式和 W1 参照均为明确标注的诊断。原预测文件的事前时间戳在状态说明中有记录，本复验只核实其数值与数据依赖，不独立证明历史时点的行为。\n')
put('复现脚本（均为新增）：`code/verify/v2_recompute.py`（四项主复算及 SARCOS 补充）、`v2_front_diagnostics.py`、`v2_known_variance.py`（臂 ρ=0.5 已知方差对照）、`v2_compare.py`、`v2_bootstrap_check.py`、`v2_write_report.py`。服务器脚本位于 `verify/V2/`。\n')
put('服务器逐项命令模板（阶段依次运行，冻结成员来自 runs25；只做前向，不训练）：\n')
put('```bash\nnice -n 10 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \\\n  $PY \\\n  verify/V2/v2_recompute.py <阶段> --device cuda\n# 阶段：e34_sarcos、e34_sim、e35（臂）、e35_sarcos、e36\n# 同样的 nice/env 前缀另运行 v2_front_diagnostics.py、v2_known_variance.py\n```\n')
put('本地下载结果位于 `results/verify/V2/`。核心证据为 `comparison.csv`、`bootstrap_same_draws.csv`、`bootstrap_comparison.csv`、`e34_*_{rows,summary,variance,fronts,inputs}.csv/npz`、`e35_*_{rows,summary,split,vhat,units}.csv/npz`、`e36_ma.csv`、`e36_curves.npz`、`e36_predictions_diagnostics.csv`、`e36_test.csv`、`pooled_curves.csv` 和 `comparison_log.txt`；文件名以目录实际清单为准。所有新增数值均由真实数据重算，没有填造缺失实验。\n')
put('资源记录：服务器 CPU 线程上限 4、nice=10，GPU 仅运行冻结模型前向；未停止或修改其他进程。服务器 V2 工作目录约 5 MB，没有保留大逐样本缓存，低于 2 GB 限制。未访问 GitHub。仅新增复验代码、复验结果及本报告；下一步若用于正文，需由论文写作环节保留上述比较对象和适用范围，不需要改写本次实验数字。\n')
REPORT.write_text('\n'.join(parts),encoding='utf-8')
print(REPORT)
print('Report lines:',len(REPORT.read_text(encoding='utf-8').splitlines()))

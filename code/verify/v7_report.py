"""Assemble the Chinese audit with exact values from the independent artifacts."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2];O=ROOT/'results/verify/V7';P=ROOT/'results/sim'
op=pd.read_csv(O/'open_comparison.csv');sp=pd.read_csv(O/'spectral_comparison.csv');cl=pd.read_csv(O/'closed_comparison.csv')
est=json.loads((O/'estimator_checks.json').read_text());au=json.loads((O/'audit.json').read_text())
checks=json.loads((O/'closed_checks.json').read_text());j=pd.read_csv(O/'judgement_review.csv')
def fmt(x):return f'{x:.9g}'
lines=[]
def put(s=''):lines.append(s)
put('# V7：E39 开环与 E39cl 闭环独立复验报告')
put()
put('**结论：发现 3 个问题（KM 曲线边界计数、精确 ID 的失败/复合事件及绝对化措辞、闭环运行时散列留痕不足）；请求复算的主数值均复现，24 行开环锁定判定无误，闭环 H11“未支持”不变。**')
put()
put('## 1. 范围、实现与证据层级')
put('先读共同规则与 V7 任务，再读两份状态、两份锁定、轨迹审计及 gemini_brief。未修改原 code/results/notes 文件、manuscript 或任何模型；本报告为新增文件。未使用原 e39/e39cl/e34/e35/e36/e2x 模块计算结果。独立代码仅导入获准的 `common.models` 冻结前向和 `sim.panda_env` 环境/参考生成器；标准化、噪声、差分、风险、Welch、交叉点、KM、RMST、配对与自助均另行实现。服务器全程 nice=10，前向单进程最多 4 CPU 线程，无 GPU、无训练。')
put()
put('原始开环证据为服务器 `data_sim/{train_N,cal_N,cal_P1,test_N,test_P1}.npz`、`data_sim_e39/{test_N,test_P1}.npz` 和 `runs25/sim/*/{config.json,model.pt}`。由于新数据未保留逐样本前向缓存，独立重新前向所有 5 个外层种子；仅复用锁定的校准权重/前端矩阵作为被验证策略参数，并用原始校准输入独立验证差分方差和前端矩阵。')
put()
put('闭环从服务器 26 个原始分块 CSV、26 组元数据和 0.1 s 漂移轨迹 NPZ 读取。精确事件步使用原始分块的 `fail_step`、`drift_cross_step`，终点漂移另从七个有符号关节分量重建。**未保存完整 0.01 s 的 q/q_r 记录，因此不能由独立全状态序列再次推导每一个首次越界步；没有把 0.1 s 抽样伪称为完整逐步记录。**')
put()
put('主指标（C/W5、C/S2、B、E）经过原始输入/标签/冻结前向重算；其余次要 E-3 等判据是对原逐轨迹风险或汇总区间按锁定规则独立审核，未将此层级混称为全部重新前向。')
put()
put('## 2. 逐项比对')
put('下表“差”为复算−原值。开环前向 CPU 与原 GPU 的少量浮点差以舍入差标记；完整精度和区间见 `results/verify/V7/*comparison.csv`。')
put()
put('### 2.1 C：差分估计、W5 与免标签校准')
put('| 结果项 | 原值（文件:列） | 复算值 | 差 | 判定 |')
put('|---|---|---|---|---|')
oldk=json.loads((P/'e39_k.json').read_text())
for k,v in est['scores'].items():
    old=oldk['scores_max_abs_err'][k]
    put(f'| k={k} 最大方差误差 | e39_k.json:scores_max_abs_err = {fmt(old)} | {fmt(v)} | {fmt(v-old)} | 一致 |')
vhat=pd.read_csv(P/'e39_front_vhat.csv');v=np.load(O/'variance.npz')
for label,cond in [('N','N'),('P1','P1'),('O1-M','orig_O1_0.70')]:
    for block,ids in [('q',range(7)),('qd',range(7,14)),('qdd',range(14,21))]:
        old=vhat[(vhat.cond==cond)&vhat.channel.isin(ids)].v_diff.mean();new=v[label][list(ids)].mean()
        put(f'| V̂ {label}/{block} | e39_front_vhat.csv:v_diff = {fmt(old)} | {fmt(new)} | {fmt(new-old)} | 一致 |')
for _,r in op.iterrows():
    if r['item'].startswith('pr21'):continue
    file='e39_front_e39_e34.csv:point' if r['item'].startswith('W5') else 'e39_lf_e39_summary.csv:point'
    verdict='一致' if abs(r.difference)<1e-12 else ('舍入差' if abs(r.difference)<1e-6 else '不一致')
    put(f'| {r["item"]} | {file} = {fmt(r.original)} [{fmt(r.original_lo)}, {fmt(r.original_hi)}] | {fmt(r.recomputed)} [{fmt(r.ci_lo)}, {fmt(r.ci_hi)}] | {fmt(r.difference)} | {verdict} |')
put()
put(f'逐通道 21 维、全部校准条件的 V_diff 与锁定值最大差 {max(x["v_max_abs"] for x in est["front_checks"].values()):.3g}；独立 C(C+V)^−1 的行向量矩阵与锁定 Kt 最大差 {max(x["Kt_max_abs"] for x in est["front_checks"].values()):.3g}；S2 全量/A/B 三种校准输入方差最大差 {est["lf_variance_max_abs"]:.3g}。')
put()
put('估计量精确定义：先在每条轨迹内部做 k 阶差分，将所有轨迹的差分拼接后取总体方差（ddof=0），再除以 C(2k,k)，减去训练干净输入同口径基线，最后逐通道截为非负。没有跨轨迹做差，也不是先对各轨迹方差取平均。k=1 时训练基线 q/qd/qdd 组均值分别约 0.000118219/0.000196484/0.000228975，必须扣除；校准干净残差约 10^−5。')
put()
put('### 2.2 B：谱预测与实测交叉点')
put('| 结果项 | 原值（文件:列） | 复算值 | 差 | 判定 |')
put('|---|---|---|---|---|')
for _,r in sp.iterrows():
    for name,old,new,file in [('谱预测',r.pred_original,r.pred_recomputed,'e39_spec_predictions.csv:f_spec'),('实测',r.measured_original,r.measured_recomputed,'e39_spec_e39.csv:f_measured')]:
        put(f'| {r["pair"]}/{r.metric}/{name} Hz | {file} = {fmt(old)} | {fmt(new)} | {fmt(new-old)} | {"一致" if abs(new-old)<1e-10 else "舍入差"} |')
    if r['pair']=='main':
        for hz in ['5','40']:
            old=r['diff_'+hz+'_original'];new=r['diff_'+hz+'_recomputed']
            put(f'| 主对/{r.metric}/{hz} Hz 差 | e39_spec_e39.csv:diff_{hz} = {fmt(old)} | {fmt(new)} | {fmt(new-old)} | 舍入差 |')
put()
put('Welch 独立用分段 FFT 实现：t≥100，周期 Hann、256 点、128 重叠、不去趋势、单边密度，先平均轨迹/关节，再平均 3 个拟合组与 5 个种子；物理口径乘训练 y_std²。低通精确幅频响应按锁定离散公式积分，1–50 Hz 找唯一根；实测在每条轨迹内零初始化低通、丢前 100 样本，79 点对数网格作对数插值。物理差取 pooled RMS 之差，nMSE 差取均方之差，未把二者混用。')
put()
put('主对独立实测自助区间（10,000 次，独立随机流）及锁定原区间：')
for _,r in sp[sp['pair']=='main'].iterrows():
    orig=pd.read_csv(P/'e39_spec_e39.csv');a=orig[(orig.pair=='main')&(orig.metric==r.metric)&(orig.level=='pooled')].iloc[0]
    put(f'- {r.metric}: [{r.measured_lo:.4f}, {r.measured_hi:.4f}] Hz；原 [{a.meas_boot_lo:.4f}, {a.meas_boot_hi:.4f}]；唯一交叉自助比例 {r.measured_unique_fraction:.4f}。')
put()
put('### 2.3 E：21 通道全加噪')
put('| 结果项 | 原值（文件:列） | 复算值 | 差 | 判定 |')
put('|---|---|---|---|---|')
for _,r in op[op['item'].str.startswith('pr21')].iterrows():
    file='e39_front_e39_e32.csv:point' if 'J1' in r['item'] else 'e39_front_e39_e31.csv:point'
    put(f'| {r["item"]} | {file} = {fmt(r.original)} [{fmt(r.original_lo)}, {fmt(r.original_hi)}] | {fmt(r.recomputed)} [{fmt(r.ci_lo)}, {fmt(r.ci_hi)}] | {fmt(r.difference)} | 舍入差 |')
put()
put('J1(STE)−J1(m0) 独立写为 R(H+m0)−R(H+STE)，H 是 D-M 的四个非 STE 窗口成员；Δ1=R(D-S,W1)−R(D-M,W1)。新测试噪声为同一 [71101,99999] 数组×ρ，全部 21 通道均加噪；没有把 14 通道旧噪声混入。')
put()
put('### 2.4 闭环：KM、RMST、漂移与失败数')
put('| 结果项 | 原值（文件:列） | 复算值 | 差 | 判定 |')
put('|---|---|---|---|---|')
names=['D-M:W-Q5','D-S+null:W-Q5','D-S|est:W-Q5']
for name in names:
    for metric in ['delta_rmst_comp','delta_rmst_fail','delta_drift_final_max']:
        r=cl[(cl.setting=='F15_c20')&(cl.candidate==name)&(cl.metric==metric)].iloc[0]
        put(f'| F15_c20 {name}/{metric} | e39cl_ho_paired.csv:diff = {fmt(r.original)} | {fmt(r.recomputed)} [{r.ci_lo:.6f}, {r.ci_hi:.6f}] | {fmt(r.difference)} | 一致 |')
for setting in ['F0_c20','F15_c20']:
    for metric in ['n_failure','n_comp_final']:
        r=cl[(cl.setting==setting)&(cl.candidate=='ID-exact')&(cl.metric==metric)].iloc[0]
        put(f'| ID-exact {setting}/{metric} | e39cl_ho_summary.csv:{"n_fail" if metric=="n_failure" else "n_composite_e28"} = {int(r.original)}/30 | {int(r.recomputed)}/30 | 0 | 一致 |')
for name in names:
    r=cl[(cl.setting=='F15_c50')&(cl.candidate==name)&(cl.metric=='delta_drift_final_max')].iloc[0]
    put(f'| F15_c50 {name}/漂移差 | e39cl_ho_paired.csv:diff = {fmt(r.original)} | {fmt(r.recomputed)} [{r.ci_lo:.6f}, {r.ci_hi:.6f}] | {fmt(r.difference)} | 一致 |')
put('| F0_c20 估计器复合 KM，7.1 s | e39cl_ho_km.csv:S = 0.193333333 | 0.173333333 | −0.02 | **不一致** |')
put()
put(f'26 个分块共 3,240 条回合记录，无 (setting,candidate,seed,episode) 重复；每格学习候选各 5×30 回合、ID/oracle 各 30。单独失败/复合事件均按 (step+1)×0.01 s、10 s 行政截尾，首次复合步取失败与首次漂移>0.5 rad 的较早者。独立 product-limit 积分与截尾时间平均最大差 {checks["km_rmst_mean_max_abs"]:.3g} s；七关节分量重建终点漂移最大差 0；0.1 s 记录的 {checks["decimated_trace_checks"]} 项事件前后检查均通过。')
put()
put('配对严格按 (训练种子,回合) 对齐，未把 150 条回合视为独立种子。使用锁定种子 3901、两层共享抽样索引、10,000 次百分位区间，全部闭环主/次比较的点估计和区间达到浮点一致。这里的“两层”是外层种子与共享回合索引的交叉聚类抽样，与原口径相同。')
put()
put('## 3. 锁定、时序与数据泄漏检查')
put(f'- 开环日志首行锁文件 sha256=`{au["hashes"]["e39_lock.md"]["current"]}`，与本地及服务器当前文件一致；首行 7 个代码散列、第二行 5 个锁定产物、第三行 3 个数据/审计文件全部一致。选择 k 的代码另见锁定清单。日志 START/END/DONE 各 1 次；驱动发现已有 E39 输出即拒绝重跑。')
put('- 开环记录顺序为开发拟合→00:03 锁定/生成→00:03:54–00:06:06 评估；闭环开发全量到 00:07，00:12 锁定，00:12:19 后启动新回合。闭环 26 个日志均恰有一次 E39CL_DONE，无 Traceback；26 组元数据均为 ref_seed=85001、noise_seed=85101 和四个锁定设置。现存记录支持一次运行，但覆盖式日志本身不能证明没有已删除/覆盖的历史运行。')
put(f'- 闭环锁文件当前散列 `{au["cl_lock_sha"]}`，本地/服务器一致；六个闭环代码文件当前散列均与锁定清单一致。但其启动器和分任务日志未打印运行时锁文件/代码散列，见问题 3。')
put('- 独立重生成参考：开环 40 条对照 340 条旧参考、闭环 30 条对照 350 条旧参考，参数及完整路径重复均 0，内部也无重复。开环原始 ref_q 与独立重生完全相等；闭环元数据 q0 与独立重生完全相等。新旧完整开环路径最小上确界距离 0.587049085 rad；闭环起始位姿最小距离 0.129334084 rad。')
put('- 对两棵旧代码树搜索四个新种子，除 E39/E39cl 的实现或相互避让登记外无命中；与已登记旧角色、旧噪声流不冲突。此结论范围是现存代码和数据，并非无法观察的历史。')
put('- C 的方差只从原校准输入估计（S2 用指定目标校准半组）；训练只提供标准化/协方差/干净差分基线，k 只用已看过的原校准和原测试开发角色选择，未使用 E39 轨迹。独立选择仍为 k=1。')
put('- 开环确认阶段只读锁定方差、前端和权重；B 的预测谱来自 cal 30–99，拟合组来自 cal 0–29；新测试残差的谱仅为诊断，不能被当作留出预测。闭环沿用旧校准组 0 权重，不在新回合拟合，滤波设置按精确 ID 开发结果选定，未用学习候选排序选设置。未发现测试参与策略拟合、种子/噪声流混用或配对错位。')
put()
put('## 4. 发现的 3 个问题')
put('### 问题 1：KM 采样网格的浮点边界计数错误（低严重度，真实数值问题）')
put('现象与证据：`e39cl_stats.py:event_time` 用 (step+1)*0.01，而 `km_curve` 用浮点 <= 比较采样网格。例如 230*0.01=2.3000000000000003，大于网格 2.3，使本应在该点计入的事件推迟到下一个导出点。`km_boundary_differences.csv` 列出 32 个有差异的采样点，最大 |ΔS|=0.02：F0_c20、D-S|est、复合事件、7.1 s，原累计 121 次事件，整数步比较为 124，S 从 0.193333333 修正到 0.173333333。')
put('影响：导出的 KM 阶梯线和这些边界的 n_events 有误；RMST 直接从原始事件时刻积分/平均，点估计、主配对区间和判定不变。建议以整数控制步比较，或统一舍入事件与网格到 2 位小数；修正后再导出曲线。本复验未改原文件。')
put()
put('### 问题 2：精确 ID 的复合事件被误称为失败，正文建议绝对化（中等，口径/表述）')
put('任务文件称“精确 ID 失败数 10/30→1/30”，实际新回合**单独失败 2/30→1/30，复合事件 10/30→1/30**。原状态 §4.1 的表格与明细是正确的；其 §5“精确逆动力学不再失稳”“滤波消除了…失稳”则超出新回合证据：滤波后回合 10 仍在 8.56 s 失败。建议统一写“精确 ID 的失败或终点漂移超限从 10/30 降至 1/30，单独失败从 2/30 降至 1/30”，不要写完全消除。复合事件单侧配对 McNemar p=1/512=0.001953125；失败数 2→1 的同类检验 p=0.5，不可借复合事件 p 值宣称失败率本身已显著下降。')
put('另，C 的“与 oracle 等效”应改“本组风险差约 2.1×10^−5（D-S）和 −6.6×10^−6（D-M）”；D-S 原值 2.079667×10^−5 略超过文字中的严格“≤2×10^−5”。C-2 锁定采用绝对点差<0.001，并非正式等效性检验。这些修辞不改变 C-2 通过。')
put()
put('### 问题 3：闭环缺少运行时散列首行与防覆盖留痕（中等，证据缺口）')
put('当前闭环代码散列确实匹配锁定表，但 `e39cl_launch.sh` 和 26 个任务日志首行均不含 LOCK_SHA256/CODE_SHA256；启动器使用 > 覆盖日志和固定输出路径，也没有开环那样的已存在输出拒绝重跑检查。故不能完成“闭环运行日志首行散列与当前文件一致”的强核验，也不能仅凭现存文件严格证明从未重跑。没有发现重跑或改规则证据。建议未来批次在启动前写散列、UTC 时间、完整命令和不可覆盖运行 ID，并对已有输出拒绝覆盖；本批如实注明证据限制，不追补伪装成运行前的记录。')
put()
put('## 5. 显著结果与未达预期结果专项结论')
put('- C：接近 oracle 的结果经原始前向复现；方差确来自校准输入，扣除训练基线、逐通道截断、轨迹边界均正确。P1 的 S2d 几乎退化为 S0；D-S 的 S2d−S1 仍约 +0.00406、区间>0。C-1 是凭“S2d−S2<0”这一预先锁定分支通过，不能写成负载偏移被解决或免标签已达到目标有标签校准。')
put('- B：谱预测约 19.20/18.63 Hz，实测约 16.83/14.85 Hz；两种口径都没有超过连续公式。5/40 Hz 的物理反转及拆分对约 9/31 Hz 均复现。误差与轨迹集差异的解释与宽区间相容，但未单独操纵分布来源，不能宣称已证明误差只来自轨迹集差异。')
put('- E：ρ=0.5 的 STE 特异性差为显著负值，ρ=0.7 区间含 0；Δ1 无正的残余差距。未发现符号颠倒或误用 14 通道；“加速度也加噪即可使臂复制 SARCOS 特异性”的假设不成立。')
put('- 闭环：三衰减候选的复合 RMST 更短均复现，主格终点漂移没有支持 H11 预设正方向。失败截断使终点可比性受损是合理解释，但本数据不能凭此证明未截断的潜在漂移一定更大。两者都存活的子集以处理后存活为条件，有选择偏差。')
put('- 存活子集在状态 §4.3、§6 明确标为看过开发结果后附加，锁定文件的主指标不包括它，未发现被冒充为预设结果。B_d=50 的 D-M/null 漂移正差在新回合不重现（约 +0.00102/+0.000448，区间含 0），状态 §4.2 已如实报告；估计器约 +0.067 仍为正，不能概括为三个候选全部重现。')
put()
put('## 6. 锁定判定与正文使用边界')
put(f'`judgement_review.csv` 对原 `e39_judgement_e39.csv` 的 {len(j)} 行逐条重新应用判据，全部一致。')
put()
put('| 项 | 复核判断 | 正文边界 |')
put('|---|---|---|')
put('| C-1/C-1b | 两字典通过 | 减少方差误读的额外损害；仍保留 P1 校准缺口 |')
put('| C-2 | 两字典通过 | 报本实验与 oracle 的风险接近，不用正式“等效”措辞 |')
put('| C-3 | D-S 通过，D-M 不通过 | D-M 的微小正区间不能略去 |')
put('| B-1 | 不通过 | 可写谱预测未优于连续公式 |')
put('| B-2/B-3 | B-2 仅 W1_vs_W0 物理口径通过；B-3 通过 | 可写带宽反转再次复现 |')
put('| E-1/E-2/E-3 | 两个 ρ 均不通过 | 保持负结果，不写“趋同于 SARCOS” |')
put('| 闭环 M1 | 三候选成立 | 仅新设置下更早越界/失败，仍为探索性闭环复核 |')
put('| 闭环 M2 | D-M/null 反向，估计器不确定 | H11 未支持不变；不以存活子集挽救主假设 |')
put()
put('建议正文：时间差分方差估计在本仿真臂的独立白观测噪声条件下，使 W5 与真方差前端的风险差降至约 10^−5，并减轻 P1 下误估噪声造成的额外损害；谱预测未优于连续公式，21 通道加噪也未使臂出现 SARCOS 型 STE 特异性。闭环反馈低通降低了精确 ID 的复合事件率，但仍有 1/30 失败；三衰减候选在新回合上的复合 RMST 比 D-S 短 0.26–1.56 s，H11 的漂移假设仍未支持。')
put()
put('## 7. 独立实现差异、复现入口与限制')
put('- 冻结模型使用 CPU、4096 样本批次，原实现为 GPU 大批次；脉冲阈值可能放大浮点差，因此给出逐数差值，未强制逐比特相等。Welch 采用自写 FFT 分段，与 scipy Welch 的定义相同但不调用原包装函数；风险直接对最终预测减原始标准化标签平方求均值，未使用原矩法。')
put('- 闭环自助使用相同锁定 3901 流，区间一致。开环区间用独立随机流 7901/7902/7910，均为 10,000 次同层级抽样，端点的 Monte Carlo 差异不判为原实现错误；接近零的次要判据仍以锁定分析种子值审核。')
put('- KM 使用整数步所代表的精确百分秒时刻，纠正原浮点边界问题。0.1 s 漂移抽样仅用于检查已记录事件步的一致性，没有重建不可得的全分辨率状态。未重新训练，也未重新拟合锁定权重；权重的来源和新数据不参与拟合由数据流、锁定散列、日志与独立前向共同核对。')
put('- 本复验只核验现存日志与文件。开环一份日志与已有输出保护、闭环 26 份完成日志均支持一次运行，但不是不可篡改的历史证明；闭环运行时散列缺失已单列问题。')
put('- 独立代码：`code/verify/v7_recompute.py`、`v7_estimator_audit.py`、`v7_analyze.py`、`v7_judgements.py`、`v7_report.py`。本地入口：`python code/verify/v7_analyze.py closed`、`python code/verify/v7_analyze.py open`、`python code/verify/v7_judgements.py`、`python code/verify/v7_report.py`。远程原始计算入口是复制后的脚本，工作文件仅位于 `verify/V7/`，约十余 MB，无需留下大型临时数组。')
put('- 证据/产物目录：`results/verify/V7/`。`audit.json`、`seed_occurrences.txt` 为时序/散列/查重证据；`estimator_channels.csv` 和 `lf_variance_comparison.csv` 覆盖逐通道；`open_comparison.csv`、`spectral_comparison.csv`、`closed_comparison.csv` 覆盖主要数值；`km_boundary_differences.csv` 精确列出曲线错误；`judgement_review.csv` 为判据审计。未访问 GitHub，未执行无关进程操作。')
put()
put('技能输出契约：Mode=numeric/claim-audit；Severity=见三项问题；Claim-evidence matrix=第 6 节；Citation audit=本任务不适用；No-invention=全部数值由原始证据或明确标注的锁定汇总获得；后续可由 paper-writer 按上述限定修订文字，本复验不改正文。')
target=ROOT/'results/verify/report_V7.md'
import re
body='\n'.join(lines)
body=body.replace('D-S|est','D-S\\|est')
body=re.sub(r'^(#{1,6} .+)\n(?=\S)',r'\1\n\n',body,flags=re.M)
target.write_text(body,encoding='utf-8')
print(target)

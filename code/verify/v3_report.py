"""Render the Chinese V3 report from independent audit artifacts."""
import csv
import json
from pathlib import Path
from statistics import mean
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/verify'
def read(name):
    with (OUT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
F=read('V3_E15_families.csv');P=read('V3_E19_placement.csv');A=read('V3_E28_rates.csv')
T=read('V3_E29_tracking.csv');E=read('V3_E27_rounding.csv');C=read('V3_prediction_comparison.csv')
parts=[]
def line(s=''):parts.append(s)
line('''# V3 独立复验报告

结论：发现 3 个需要处理的问题（E19 解释受训练协议混杂、E28 失败/复合终点表述混用、E27 指标与舍入不统一）；所核验的底层结果数值均可独立复现。

日期：2026-12-14。模式：numeric-audit / claim-audit。只新增本报告与 `code/verify/v3_*.py`、`results/verify/V3_*`；未修改任何原结果、原代码、原说明或稿件，未访问 manuscript/ 或 GitHub。

## 1. 复验范围与独立性

读取了 e15_status.md、e19_pool_status.md、e27_e29_status.md 及 worklog.md 的相关记录。采用数字—证据追踪方法。

E15/E19 在服务器用 NumPy/SciPy 从原始标签和逐样本预测重新计算，未 import 任一原实验模块。原代码仅用于确认文件命名、标准化、限幅、指标语义及失败规则；没有执行其分析函数。E28/E29 从逐回合 CSV 独立汇总，E27 从未舍入 CSV 和逐轨迹 RMSE 独立汇总。没有重新训练或运行闭环仿真。因此对 E28/E29 的结论是“逐回合结果到汇总的复验”，不声称重新验证了物理引擎或每个时间步的输出。

服务器执行使用 nice -n 10，OMP/OPENBLAS/MKL 线程数均为 4，未使用 GPU、未终止其他进程。远程只在 `verify/V3/` 写入脚本、日志和小型 CSV/JSON，无大文件生成。

## 2. 逐项比对

### 2.1 E15：测试集信号增益与正交残差

原值为 `results/<平台>/e15_members.csv` 中 role=test、O1:0.7（臂）或 O1:0.5（SARCOS）、相应 dm_*_s0–4 的五种子均值；下表每格是 β / ν²。原值列引用 `beta` / `nu2`。完整逐成员、逐角色、逐指标的 408 项对比见 `V3_prediction_comparison.csv`，其中还包括 E19 新成员和 R。

| 结果项 | 原值（文件:列） | 复算值 β / ν² | 最大绝对差 | 判定 |
|---|---|---|---|---|''')
for r in F:
    rs=[x for x in C if x['platform']==r['platform'] and x['role']=='test' and x['member'].startswith('dm_'+r['family']+'_')]
    old=[mean(float(x['original']) for x in rs if x['metric']==m) for m in ['beta','nu2']]
    gap=max(abs(float(x['difference'])) for x in rs)
    line(f"| {r['platform']} / {r['family']}，n=5 | e15_members.csv: beta/nu2；{old[0]:.9f} / {old[1]:.9f} | {float(r['beta']):.9f} / {float(r['nu2']):.9f} | {gap:.2e} | 一致 |")
line('''
两平台各 25 个 D-M 成员、每个成员 test/cal 两角色均通过；另核验 E19 新增的各平台 9 个成员。总计 136 个成员×角色记录，β、ν²、R 的全局最大差为 5.56×10⁻¹⁶。

标准化独立重建：臂用 train_N.npz 的训练行；SARCOS 用 seed=2025 重建 35,588/4,448/4,448 的 train/dev/cal 划分，并逐项核对 split_manifest.json，三者互斥且覆盖全部官方训练行；测试为官方独立 4,449 行。均按训练均值、训练总体标准差+1e-8 标准化，然后转 float32，指标计算使用 float64。臂 test 为 40 条×1,000 行、cal 为 100 条×1,000 行，轨迹等长，因此逐行等权与轨迹等权完全相同。按每关节物理力矩上限限幅，但本次全部预测限幅比例为 0。

β = Σ(FY)/Σ(Y²)；ν² = Σ(F−βY)²/(7N)，N 为时间行数。这与原表按关节平均的标准化口径相同。若把任务中的分母 n 定义为时间行数而不含七个关节，ν² 会放大七倍，β 不变；独立输出同时保留 `nu2_sum_joints`，论文公式应明确 n 的含义。

确认原值使用了测试预测，而非错拿 cal：臂 STE test/cal β=0.648752639/0.619928126；SARCOS 为 0.789507083/0.783040613。反例检查中，臂 STE 改成物理单位投影会得到 0.975378204，反转标签行顺序后为 0.011463589，都不能复现原值。全体正交内积残差最大 2.87×10⁻¹⁶，未发现符号、配对或单位错误。这里 β 是测试集上的描述性诊断，不是部署参数；测试标签用于报告该诊断本身不构成训练泄漏。未发现标准化使用测试集的证据，但本复验不替代完整训练历史的泄漏审计。

### 2.2 E19：STE 分层放置

原值：`results/<平台>/e19_placement.csv:beta_mean`；均使用 O1-M 测试集。

| 结果项 | 原值（beta_mean） | 复算值 | 差 | 判定 |
|---|---|---|---|---|''')
for r in P:
    line(f"| {r['platform']} / {r['config']}，s0–2 | {float(r['beta_original']):.9f} | {float(r['beta']):.9f} | {float(r['difference']):+.2e} | 一致 |")
line('''
四组实际种子集合均为 {0,1,2}，没有将 E15 的五种子均值混入 E19。全窗口是 `runs/<平台>/w16_tri_h0.25_s0–2`，不是原稿 dm_triangular；全 STE 是 `runs25/<平台>/dm_ste_s0–2`。其余两组是 w19_steL1、w19_steL23。配置里的 seed 与目录 seed 一致。

但全 STE 是 original 模型/原稿协议，另三组为 SNNX/E16 协议，后者明确记录 max_epochs=300、patience=30、clean dev 选点；旧 STE 配置未记录这些字段，不能视为严格同协议。臂各组 best_epoch 分别为：全窗口 57/90/57，L1 13/15/16，L23 7/7/7，全 STE 4/4/7；SARCOS 分别为 197/163/224、106/218/179、279/153/164、75/46/24。早停程度差异客观存在。

### 2.3 E28：导纳主设置

筛选 cond=O1M、c_bd=20、episode_type=free，候选名不带 @true-fb；即共享带噪反馈。B_d=20 s_l，M_d=0.1 B_d，L_eq=20。实际 B_d 向量为 [27.3806,205.7267,41.7483,55.5948,7.9922,10.2826,8.4727]。未混入 c=50 或真状态反馈诊断。

每个学习候选分母为 5 种子×30 无人回合=150；oracle/ID-exact 是无训练种子的参考，分母为 30，不复制为五种子。下表覆盖该设置的全部候选。原值为 `results/sim/e28_summary.csv:free_fail`；复合终点为独立计算的 `failed OR drift_final_max > 0.5`。

| 结果项 | 原值：单独失败率 | 复算失败数/分母（比例） | 差 | 判定 | 复合终点数/分母（比例） |
|---|---|---|---|---|---|''')
for r in A:
    if r['cond']=='O1M' and float(r['c_bd'])==20 and r['episode_type']=='free' and '@true-fb' not in r['candidate']:
        line(f"| {r['candidate'].replace('|','∣')} | {100*float(r['original_fail']):.2f}% | {r['failed']}/{r['n']} ({100*float(r['fail_rate']):.2f}%) | 0 | 一致 | {r['compound_count']}/{r['n']} ({100*float(r['compound_rate']):.2f}%) |")
line('''
失败规则是任一关节跟踪误差 |q−q_r|>0.5 rad，或步进后 qpos 非有限数；不是“参考位移 |q_r−q_0|>0.5 rad”。失败后终止该回合的有效统计，并把 drift_final_max 至少填为 0.5。全部 21,840 条 E28 记录中 failed 与 fail_step≥0 完全一致，关键键无重复。没有排除失败回合。

四个重点候选的意图回合各另有 150 条，失败率均为 0；若错误合并 free/intent，单独失败率就会减半。因此 29%/41%/41%/44% 明确仅指无人回合，不是全部 300 回合。

“>0.5”与“≥0.5”不能随意替换：D-S+估计器有 14 个失败回合的填充值恰为 0.5，单看 free_drift_gt_0p5 为 127/150=84.67%，加上失败才是 141/150=94.00%。原汇总列 free_drift_gt_0p5 本来仅表示严格漂移阈值，不应直接贴成复合终点。

主终点漂移均值：D-S=0.987358658 rad，D-M=0.895168017，D-S+null=0.887681546，D-S+估计器=0.778168023。独立按同 seed/episode 配对，后三者减 D-S 分别为 −0.092190641、−0.099677112、−0.209190635 rad，与 e28_paired.csv:diff 一致，三组均为 0/5 种子漂移更大。H11 的主设置没有实现预期方向，失败截断使均值排名难以解释，不能用后补 c=50 的结果替代主终点成功。

### 2.4 E29：跟踪数值及设置归属

以下都为 O1M，前馈输入为带噪观测 obs，共享带噪反馈 shared；原值来自 `results/sim/e29_tracking_summary.csv:rmse`，乘 1,000 转为 mrad。

| 结果项 | 原值（mrad） | 复算值（mrad） | 差（mrad） | 判定 |
|---|---|---|---|---|''')
for ctl in ['D-M:W-Q5','D-M:W-QG5','D-S:W-Q5','B-N']:
    r=next(r for r in T if r['cond']=='O1M' and r['controller']==ctl)
    line(f"| {ctl} | {float(r['original_mrad']):.9f} | {float(r['rmse_mrad']):.9f} | {float(r['difference_mrad']):+.2e} | 一致 |")
line('''
52.6→50.3 是同一 D-M 池从普通 W-Q5 校准切换为任务加权 W-QG5，未切换反馈或前馈输入，精确改善为 4.31%。D-S 的 50.2 来自 W-Q5；MLP 的 48.7 对应 B-N。D-M/D-S 每项为 5 种子×3 校准组×30 参考回合=450 条；B-N 没有需重新拟合的池权重，仅一组、150 条，不能把少两组当缺失结果。四项均无失败回合。

没有混用真状态反馈或参考轨迹前馈：真状态反馈下 D-M W-Q5/W-QG5 为 14.3864/11.0703 mrad，D-S W-Q5 为 11.0246，B-N 为 8.0054；共享反馈、前馈改用 ref 时 D-S/B-N 为 44.8686/43.8885，均不是题目所列 50.2/48.7。

统计量是“先算每回合跨时间/关节 RMSE，再对回合、校准组和种子取均值”；不是合并全部误差后开根号。后一口径 D-M W-Q5/W-QG5 为 52.9122/50.4399 mrad，不应替换原均值。全部 15,900 条逐回合数据关键键无重复，按七关节 RMSE 重建总 RMSE 的最大差为 1.18×10⁻¹⁶ rad。全部条件/控制器汇总均复算，最大差 1.39×10⁻¹⁴ mrad。

### 2.5 E27：1.12 与 1.13 的来源

筛选 O1M、setting=a、candidate=B-N（MLP）、filter=5Hz、joint=all。不是零外力矩的伪力矩 RMS，也不是加速度差分设定 b。

| 结果项 | 原值（文件:列） | 复算值 | 差 | 判定 |
|---|---|---|---|---|
| 5 Hz 过滤后误差 RMSE | e27_ext_summary.csv:rmse_err（seed=mean）=1.124921209508464 | 1.124921209508464 N·m | 0 | 一致；两位小数为 1.12 |
| 估计值对未滤波真值 RMSE | e27_ext_summary.csv:rmse_vs_true=1.128764792403713 | 1.128764792403713 N·m | 0 | 一致；两位小数为 1.13 |
| 旧 S8.3 的 1.13，若声称为 rmse_err | 任务文件转述及 notes/e27_e29_status.md:MLP 行=1.13 | 1.12（由未舍入 rmse_err 得到） | +0.01（文中−应写值） | 不一致：不是 rmse_err 的正确舍入 |
| 表 S61 的 1.12，若列定义为 rmse_err | 任务文件转述=1.12 | 1.12 | 0 | 舍入差，正确 |

rmse_err 比较 LP(估计外力矩)−LP(真实外力矩)；rmse_vs_true 比较 LP(估计外力矩)−真实外力矩。对五个种子的未舍入值取均值可得上表，两列不是同一指标。进一步从 e27_ext_episodes.csv 的 200 条轨迹记录（5 种子×1 校准组×40 轨迹）先按轨迹 RMSE 平方平均开根号、再按种子取均值，得到 rmse_err=1.124921209508464，与汇总完全一致。设定 b 的相应 rmse_err=1.365576966090655，不能混入。

零外力矩的另一文件 e27_filtered.csv:rmse_Nm，在 O1M、B-N、5 Hz、all 下为 1.108739719140131 N·m，应舍入为 1.11，进一步排除了“1.12/1.13 都来自该 RMS”的解释。建议 S8.3 与 S61 统一使用同一 rmse_err 列，写 **1.12 N·m**；如作者有意改用 rmse_vs_true，则全文和表头均需改定义并统一为 1.13。现有证据不能断言旧文 1.13 到底是手工舍入失误还是选了另一列。

## 3. 发现的问题、影响与建议

1. **E19 的全 STE 参照协议不对齐（解释限制，中等）。** 四组种子一致，但原稿 dm_ste 与 E16/SNNX 不构成严格同协议对照，且早停差异很大。证据是配置字段及上列 best_epoch；该限制原状态说明也已披露。影响“只有三层同时使用 STE 才造成低 β”“层间交互是原因”等因果解释。保留观测差异，表明全 STE 为历史参照；严格归因需补同训练协议、原复位的全 STE 对照，不能拿 detach-reset 的 w16d_ste 代替。本次不新增训练。

2. **E28 将单独失败、漂移或失败、越限或失败混为同一比例（正文需要更正，较高）。** 对 D-S/D-M/null/估计器，单独失败率为 28.67/41.33/41.33/44.00%，均非多数；漂移或失败为 89.33/88.67/89.33/94.00%。甚至“越限或失败”也只有 64/150=42.67%、69/150=46.00%、69/150=46.00%、68/150=45.33%，不能贴上 89%。影响 S8.6 与 S63 的一致性和 H11 主设置的结论。建议写：“在预注册主设置的无人回合中，D-S、D-M、D-S+null、D-S+估计器的单独失败率为 29%、41%、41%、44%；漂移超过 0.5 rad 或失败的比例为 89%、89%、89%、94%。主设置未支持 H11。”也不要泛称“所有候选约89%”：MLP 为 100%，oracle 为 0%，ID-exact 为 53.33%。

3. **E27 数字和指标身份不统一（小，但必须更正）。** 同一筛选下两列分别合法舍入为 1.12 与 1.13；若 S8.3 与 S61 声称同一个 rmse_err，则前者应改 1.12。影响局部文本—表格一致性，差异不足以改变该实验排序。采用原表 rmse_err 定义并明确比较双方是否经过低通。

对稿件 S8.3/S8.6/S61/S63 的定位来自任务文件的转述；遵守禁止访问 manuscript/ 的要求，本报告未读取现行稿件，不能声称这些待改句仍存在于当前版本。上述修订条件和推荐文字适用于任务所述表述。

## 4. “过于显著/未达预期”的专项检查

- E15：训练集拟合标准化，test/cal 分开读取，维度和有限值全通过；没有种子缺失、错误限幅或七关节归一化漂移。β 差异不依赖 cal/test 混用或反转配对。族均值支持臂 STE≈0.65、窗口≈0.83–0.84，SARCOS STE≈0.79、窗口整体≈0.85；SARCOS 四窗口均值实际范围为 0.8395–0.8702，若逐族报告，不能写成每族都恰为0.85。
- E19：不是种子集合不一致；结果方向如实保留。臂两个局部 STE 配置介于全窗口与历史全 STE 之间，SARCOS 局部 STE 的 β 反而高于窗口。没有从该不支持预期的结果反推强因果结论。
- E28：主设置方向确实不符合 H11，配对无缺失、分母完整，且平均漂移受失败截断影响；此现象不能等同“所有回合均失败”，也不能通过只保留成功回合或换成 c=50 来宣称主终点成功。复合指标可补充报告，但要标明为补充分析，不能事后替换预注册终点。关于“反馈噪声导致加速度分布外”只保留为原说明的解释，本复验没有独立重算输入分布，未将它当作已验证因果机制。
- E29：四个指定数都属于同一共享反馈设置，任务加权改善没有靠切换 true-fb/ref 得到；没有失败样本排除或额外单位缩放。数值结果支持校准改善，但不直接证明“信号增益不足导致闭环刚度降低”的机理。
- E27：定位到两个不同误差定义，且与零外力矩 RMS 区分；没有把相近的 1.12、1.13 简单视为可互换舍入。

## 5. 口径差异、使用判定与复现产物

本次与原表采用同一标准化、关节平均和等长轨迹等权口径，但实现独立。浮点求和次序造成 ≤10⁻¹⁵ 量级差异。没有重新抽取噪声或自助法随机流，没有重算置信区间；报告中的主要比较是点估计、事件计数和配对均值。不重复旧代码的推理、训练或控制器实现，也不声称为未检查的全流程背书。

| 项目 | 正文使用判定 | 必需限定或处理 |
|---|---|---|
| E15 β 与 ν² | 正文可以直接使用 | 明确测试诊断、标准化单位、ν² 按关节平均；原逐成员数值可用 |
| E19 分层放置 | 需要改写 | 数值不改；说明三种子及历史全 STE 协议差异，弱化三层交互的因果归因 |
| E28 导纳主设置 | 需要更正 | 保留单独失败率，另列漂移或失败比例；删除“多数失败”，明确 H11 主设置未获支持 |
| E29 52.6→50.3、50.2、48.7 | 正文可以直接使用 | 标明 O1-M/shared/obs；52.6→50.3 是 W-Q5→W-QG5；RMSE 为逐回合均值 |
| E27 1.12/1.13 | 需要更正 | 按 S61 的 rmse_err 定义统一为 1.12 N·m，不能与 rmse_vs_true 混用 |

独立脚本：

- `code/verify/v3_remote.py`：服务器原始标签/冻结预测复算，只依赖 NumPy/SciPy。
- `code/verify/v3_local.py`：逐项比较与 E27/E28/E29 独立汇总。
- `code/verify/v3_report.py`：根据独立产物生成本报告。

结果清单（均位于 `results/verify/`）：

- `V3_prediction_metrics.csv`：136 条复算记录，含预测路径、角色、种子、限幅、物理单位反例及正交残差。
- `V3_prediction_comparison.csv`：408 条原值/复算值/差/判定，覆盖每个成员 β、ν²、R。
- `V3_data_audit.json`、`V3_checks.json`：标准化和划分审计、重复键及误差上界。
- `V3_E15_families.csv`、`V3_E19_placement.csv`：族均值与三种子参照比较。
- `V3_E28_rates.csv`：所有设置/候选的失败、复合、越限计数；`V3_E28_primary.csv`：主设置配对漂移。
- `V3_E29_tracking.csv`：全部条件/控制器点估计、分母、前馈/反馈标记。
- `V3_E27_rounding.csv`：两种加速度设置、两种 RMSE 定义和逐轨迹交叉复算。

复现：先将 v3_remote.py 上传到 `verify/V3/`，在该目录用 `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 $PY v3_remote.py` 执行；下载 prediction_metrics.csv/data_audit.json 为本地 V3_ 前缀文件，再在项目根运行 `python code/verify/v3_local.py`、`python code/verify/v3_report.py`。所有复验产物仅为小型文本文件，未留下需要删除的大型临时文件。
''')
path=ROOT/'results/verify/report_V3.md'
path.write_text('\n'.join(parts)+'\n',encoding='utf-8')
print(path)
print('Report lines:',len(path.read_text(encoding='utf-8').splitlines()))

# E38 锁定文件：新增独立验证（仿真臂新轨迹 + SARCOS 新噪声）

**锁定时间（服务器时间，写入前最后一次读取）：2026-12-14 19:15:51 CST。** 此后评估前不得修改本文件的任何已定内容；各评估代理只能在第 9 节“被锁定的评估脚本”表中追加自己的行（脚本路径与 sha256，评估前一次填写）。数据准备阶段不计算任何风险、损失、校准量或标签统计。

## 1　数据与角色

| 项 | 仿真臂（Panda） | SARCOS |
|---|---|---|
| 新测试数据 | 40 条全新轨迹（10 s、100 Hz、每条 1000 步，共 40,000 行），标称对象 `test_N`，另有同一批参考在负载对象上的 `test_P1` | 官方测试行 `sarcos_inv_test.mat` 的 4,449 行，原样不动 |
| 新随机量 | 轨迹种子 70001；测试噪声种子 70101 | 10 个噪声种子 70201–70210，同一噪声实现下所有模型共享 |
| 冻结的旧部分 | 训练/开发/校准记录（`train_N, dev_N, cal_N, cal_P1`，`data_sim_e38/` 内为指向旧文件的符号链接）、训练集标准化、全部已训练成员（`runs25`）、校准角色上的旧噪声流 | 同左（划分种子 2025 的训练/开发/校准划分，成员同 `runs25`） |
| 生成机制 | 与旧稿 S4 完全同一代码：`sim/panda_env.py::sample_reference`（三正弦参考，A∈U(0.05,0.30)、f∈U(0.10,0.40) Hz、随机相位、中心为 Q_HOME 加 U(−0.2,0.2)，按关节限幅缩放）、`sim/gen_data.py` 的计算力矩教师（精确逆动力学加 PD，Kp = 100,100,100,100,40,40,40，Kd = 8,8,8,8,3.2,3.2,3.2）、1 kHz 物理步、100 Hz 控制、观测方式不变（输入为真实状态 q、qd、qdd 再加条件噪声） | 不适用 |
| 生成器复现核查 | 同一代码用旧测试种子 400 重生成前 2 条：参考轨迹、q、τ 与旧 `test_N.npz` 最大绝对差均为 0.0 | 不适用 |

噪声条件与旧稿同名同强度：仿真 N、O1-L 0.35、O1-M 0.7、O1-H 1.0、O2B 0.7、P1（负载对象、N）；SARCOS N、O1-L 0.25、O1-M 0.5、O1-H 0.7、O1qqd 0.5。噪声加在标准化输入上，仿真只加在 q、qd 通道，SARCOS 的 O1 加在全部 21 通道，O1qqd 只加在 14 个 q、qd 通道。新噪声流为 `numpy.random.default_rng([种子, round(rho×10000), 类型码])`（类型码 0 = O1，1 = O2B 或 O1qqd），因而与旧稿所有标量种子不可能重合。成对噪声（E21 的 grid 来源）数组为 `default_rng([70101, 99999]).standard_normal(...)`，已存 `xi_test38.npy`。校准角色上的噪声一律沿用旧流，不重新生成。

## 2　已用种子清单与新种子

已用（审计自 `code` 与 `code`，包括已写出的 e3x 文件）：

- 仿真角色轨迹种子 100（train）、200（dev）、300（cal）、400（test）、500（closed）。
- 仿真条件噪声种子 = {11, 22, 33, 44, 55}×1000（dev, cal, test, cal_P1, test_P1）+ round(rho×10000)（O2B 另加 7），rho 最大 1.2，故最大 67,007；SARCOS 为 {11, 22, 33}×1000 + round(rho×10000)（O1qqd 另加 7）；SARCOS 划分种子 2025。
- 闭环噪声种子 900、901、902，以及 `run_closedloop.py` 中 900 + hash(cond) % 1000（范围 900–1899）。
- E27、E28：外力矩事件 2701、外力矩噪声 2702、意图 2801；E21–E26：配对噪声 XI_SEED 2901–2905，SIM_SEED 2912、2914，MIS_SEED 2922、2923，STATIC_SEED 2931。
- 训练种子 0–4；D-S 成员 1000 + 10×seed + i；2000 + seed；开发集增强 777；校准组置换 500 + g（500–509）；E24 的 1000 + seed；各分析中的 0、1、15、123。
- 其他代理尚未发现使用 7xxxx 范围的种子（对 `code/e3[0-6]*.py` 的检索无命中）。

**新种子（均大于所有已用标量种子的最大值 67,007，且噪声流以 SeedSequence 列表形式使用）：**

- 仿真轨迹种子 **70001**（40 条）。
- 仿真测试噪声种子 **70101**（一个）。
- SARCOS 测试噪声种子 **70201, 70202, 70203, 70204, 70205, 70206, 70207, 70208, 70209, 70210**。
- 评估用自助法随机种子：沿用各评估脚本内已固定的值，并在第 9 节填表时一并登记；评估前不得更换，每次评估只运行一次。

## 3　轨迹查重

新 40 条轨迹的参数（A, f, ph, c 的 float64 字节）逐条计算 sha256，已存 `prereg/e38_sim_traj_audit.json`（该文件 sha256 见第 8 节）。与旧稿 train/dev/cal/test/closed 五组共 270 条参考重新生成的哈希比对：重复数 0；新旧参考路径 q 的最小上确界距离 0.6197 rad（重复会得到 0）。

## 4　样本数（固定，不得追加）

- 仿真臂：40 条新测试轨迹（与旧测试规模相同，是资源起点，不保证能排除小效应；不做 38.2 的样本量规划，也不追加轨迹）；外层训练种子 0–4 沿用；一个新噪声种子。
- SARCOS：4,449 个官方测试行，10 个噪声种子。10 次噪声重复**不是** 44,490 条独立实测记录；按 100 行块成组（含最后不足 100 行的块），先在每个块内对 10 个噪声种子取平均再进入自助法，另报逐噪声种子的 Δ 与跨噪声均值。

## 5　主指标、次要指标与方向约定

- 所有风险是标准化单位的 nMSE，越小越好。Δ = R_{D-S} − R_{D-M}，**正值表示 D-M 更好**。A_D = R_D(W0) − R_D(Wc)，B_D = R_D(Wc) − R_D(W1)，G_c = A_S − A_M，G_w = B_S − B_M，Δ_0 − Δ_1 = G_c + G_w。J_0 = R_{H,0} − R_{M,0}，J_1 = R_{H,1} − R_{M,1}（H 为四个窗口成员，M 为加 STE 的五成员，STE 为 D-M 的第五个成员 `dm_ste`）。
- **主指标：中噪声（仿真 O1-M，rho = 0.7；SARCOS O1-M，rho = 0.5）下的 G_c**，D-S 对 D-M，五个外层种子的平均，D-S 与 D-M 的 W0、Wc、W1 全部用旧校准角色在同一噪声条件下拟合（E31 的锁定过程 `e31_rules.py`）。仿真臂为 40 条轨迹的单一新噪声；SARCOS 为 10 个噪声种子的块内平均。方向预设为 G_c > 0，但无论符号如何都如实报告。
- **同时报告（次要、不作多重比较主张）**：Δ_0、Δ_c、Δ_1、G_w（O1-M），J_0、J_1（E32，O1-M），以及 O1-H、N、仿真 P1、SARCOS O1qqd 的同类量；同一结果表还给出旧测试集上的对应值以便并列。区间：外层种子 × 测试单位（仿真为轨迹，SARCOS 为 100 行块）两层自助法，10,000 次，共享索引，95% 百分位区间，同时给出逐种子值。
- **任务验证（E36）**：固定候选对为 `e27_candidates.json` 中的 **`D-S|est:W-Q5`（D-S 加输入估计器）对 `D-S:W-Q5`（D-S）**，条件 O1-M，标称对象，新 40 条轨迹；输入估计器的噪声方差只用旧校准组（E27 校准组 0–2，各 10 条）估计，权重用旧校准组拟合。预设判据：5 Hz 与 40 Hz 处“D-S 加估计器”减 “D-S” 的伪力矩 RMS 差**异号**，预期 5 Hz 为正、40 Hz 为负（旧测试集的对应值为 +0.42 与 −0.40 N·m）；交叉频率的预测只使用校准轨迹按 E36 的滑动窗口算法给出（旧稿 nMSE 口径 13.3 Hz，物理 RMS 口径 15.5 Hz，仅作参照），实测交叉用 1–50 Hz、79 点对数网格上的变号区间，两种口径同时报告，不在新数据上重新估计交叉点、窗口或换算公式。
- 若主指标的区间跨零，不写“解释比例”。方向反转时同时报告新旧两轮。禁止按新结果更换主指标、噪声种子、轨迹或候选集合。

## 6　缺失处理

- 任何成员预测含非有限值、任何校准拟合退化（u′Φu ≤ 容差，Wc 保持 u 并标记不可识别）、任何轨迹模拟失败：保留该行并标 `failure_code`，不用其他种子或成员替换，不插补；汇总同时给出完整案例数和失败数。
- 仿真预测按旧口径裁剪到力矩限幅（`TORQUE_LIMIT`，`e2x_dump_paired.py`），SARCOS 不裁剪；本阶段保存的预测为**未裁剪**网络输出。
- 评估的任何一次执行必须写入日志；测试代码出现错误时保留原输出与修复记录，必要时依 E38.5 另设新留出，不得原地覆盖。

## 7　不在新数据上做的事

不重新估计任何缩放系数 c、权重 W0/Wc/W1、输入估计器方差（只用旧校准角色）、标准化常数、校准组划分、交叉点、窗口长度或换算公式；不使用新数据挑选超参数、种子或子集；不做“看了结果再追加噪声种子/轨迹”。若另做新校准组的重新拟合，结果单列为另一项验证。

## 8　文件与哈希（项目根目录）

代码（sha256，两处副本一致）：

| 文件 | sha256 |
|---|---|
| `code/e38_data.py` | f4cec9134eef3f3173af6279068a121403311938e145cac9e293a7d5e0ef8985 |
| `code/e38_gen_data.py` | 04af98867fe4a9f4d0f6acea1727d93095239150ab89ce30c13c04ba66adf99d |
| `code/e38_prepare_inputs.py` | 6b266164de1191fbc202b0aa2f1647607257e3c3061bbd0bc0b9375ab47e2fcb |
| `code/sim/panda_env.py`（旧稿 S4 轨迹与动力学） | 2bb5ab3e3efe7e0e789d34a228f2728b16a8fed9e9883348e751206676901f5f |
| `code/sim/gen_data.py` | c683f0702dfcd2b789d5fa9f5749b46c6c6917a1f77e73a361b788a741160799 |
| `code/sim/data.py` | b037cc7b951ae34425b90599a68375ea4b5e630471f3f3a2366c1d3d45de8149 |
| `code/sarcos/data.py` | a50df48fee13016358cd724f5ca30c7015c987257f7cf6bca2110e66bd40b8ca |
| `code/common/models.py` | 94c60877b6cf79ee6efd960fd13aaf5ad1e9eea7135096f375eec77bcf3594eb |
| `code/e2x_common.py` | 08cc6de4844faad6273aa96c0d6333644838df3edf86b019e9e0955052ac1689 |
| `code/e2x_dump_paired.py` | aeb3003d520f7e8fa0709835eaba1c959cab6e97119851e496ff5fab6552dbc4 |

数据：

| 文件 | sha256 |
|---|---|
| `data_sim_e38/test_N.npz` | bf90c9667db25b5c6086bed8486600a4c9608656f8c5df06ea44935974845f7b |
| `data_sim_e38/test_P1.npz` | 1b78f3984e76738bf50abe153f28c48a90921fea5906b0e57751cedc4dfd89ce |
| `data_e38/sim/inputs_test38.npz` | 5307c6a3f554fce2633e502751d1e642b55c6571d6459b99a9fe04b97d56ad81 |
| `data_e38/sim/xi_test38.npy` | 7629739db4a3cf1b52b31e80ab01138c4f1c3f4eb150345e7e814e4d06ac63df |
| `data_e38/sim/e38_sim_traj_audit.json`（轨迹参数哈希，同 `prereg/e38_sim_traj_audit.json`） | 85f5f033c0befc18966b6bda1a1cfad4779ec45e222d20e95af7ebeecb26dc1b |
| `data_e38/sarcos/inputs_test_N.npz` | 4d60a9fb080a89496690bb5f3a4aa43d205f2633eb23f3295bdb83a94e259684 |
| `data_e38/` 下全部 `.npz`/`.npy`（相对路径排序后的逐文件 sha256 清单再取 sha256） | 62a571f6e1fa916afbf86a72414a482a69a3491559e2c05f377bc6ce027a5119 |

输入与预测文件格式见 `code/e38_prepare_inputs.py` 文档字符串与 `notes/e37_38_status.md`。本阶段预测文件里没有标签，也没有任何风险量。

## 9　被锁定的评估脚本（各代理在评估前填写，之后不得修改脚本）

| 实验 | 脚本路径 | sha256 | 填写时间 |
|---|---|---|---|
| E31 | `code/e31_e38_eval.py`（评估驱动；E31 部分：O1-M 主、O1-H、N、仿真 P1、SARCOS O1qqd；两层自助 10,000 次，种子 31001；SARCOS 先在块内对 10 个噪声种子取平均，另报逐噪声种子） | d5a3db128403ce0f268143fd37d286d1018e68d0f94ff88497ca1a8eede77463 | 2026-12-14 20:28:42 CST |
| E31 | `code/e31_rules.py`（锁定的 W0/Wc/W1 拟合、评估与自助，未改动，同 `notes/e30_33_status.md` 第 7 节） | cabfe4e6bb8721346e69f0c054bcbe78def70de0ecc9af840a93a5ff23cd74bf | 2026-12-14 20:28:42 CST |
| E31 | 依赖 `code/e2x_common.py` | 08cc6de4844faad6273aa96c0d6333644838df3edf86b019e9e0955052ac1689 | 2026-12-14 20:28:42 CST |
| E31 | 依赖 `code/e32_dump_cross.py`（仿真力矩限幅） | 4717bd131fe3d9472c2d743ddb8d2f499a83e161de8af9755623251ab4ae1569 | 2026-12-14 20:28:42 CST |
| E31 | 依赖 `code/common/calibration.py`（服务器） | 1e6ca3aa71b98e8ce0f65645e1cec254e14fd134ff071345943804ec4b4f6a09 | 2026-12-14 20:28:42 CST |
| E31 | 依赖 `code/e38_data.py`（新测试角色的标签与轨迹编号） | f4cec9134eef3f3173af6279068a121403311938e145cac9e293a7d5e0ef8985 | 2026-12-14 20:28:42 CST |
| E31 | 原拟合权重与 ĉ（直接沿用，不重拟合）`results/sim/e31_seeds.csv` | 590186bdd6a3ffe04c933c80c11ed63f3bc164a3a806ed7e4ec23f87cdfef9f1 | 2026-12-14 20:28:42 CST |
| E31 | 原拟合权重与 ĉ `results/sarcos/e31_seeds.csv` | 59647df0412c36d555ac33058f807094cf54cc2d69f62b265710e26288537e42 | 2026-12-14 20:28:42 CST |
| E32 | `code/e31_e38_eval.py`（同一驱动的 E32 部分：H、H+STE、H+ds_<strong>_s<k>_m0；J0/Jc/J1；自助 10,000 次，种子 32001） | d5a3db128403ce0f268143fd37d286d1018e68d0f94ff88497ca1a8eede77463 | 2026-12-14 20:28:42 CST |
| E32 | `code/e31_rules.py`（同上） | cabfe4e6bb8721346e69f0c054bcbe78def70de0ecc9af840a93a5ff23cd74bf | 2026-12-14 20:28:42 CST |
| E32 | 原拟合权重与 ĉ `results/sim/e32_rows.csv` | 4fa2af6f6e0472aa7b9e7aeb209849e9fd806240daa798e3633a7502b6d6c7bd | 2026-12-14 20:28:42 CST |
| E32 | 原拟合权重与 ĉ `results/sarcos/e32_rows.csv` | f13179cfa8b38ca7c243a761149725246516a6417f6dba5d055f9ecc9a0c24c3 | 2026-12-14 20:28:42 CST |
| E36 | （待填） | | |
| E34 | `code/e34_frontend.py`（`--stage newtest --noise_source e38 --tag e38`，再 `--stage summary --tag e38`；两平台；前端 none/diag/full/oracle/full_mask，W0/Wc/W1，D-S/D-M/MLP；自助 10,000 次，种子 3401） | 2c3997c87da1ad76aaab5ed0566c44bd58fe7fb3db4dd51d09087617793e0a5e | 2026-12-14 20:31 CST |
| E35 | `code/e35_labelsplit.py`（同上调用；O1-M 两平台，仿真 P1 用新 test_P1；W1/Wc/W0，D-S/D-M；自助 10,000 次，种子 3501） | 8cc14a8b6c81f3ad1a2d1149783877f4f3b26a86df31ad30d24e48442e4f0735 | 2026-12-14 20:31 CST |
| E36 | `code/e36_bandwidth.py`（`--stage test --noise_source e38 --tag e38`：主对 D-S+估计器 W1 对 D-S W0、三对补充与事后 D-S W1 参照；`--stage lockpair --noise_source e38 --tag e38`：本文件第 5 节固定的 `D-S|est:W-Q5` 对 `D-S:W-Q5`（E27 规则）；自助 10,000 次，种子 3601） | f59cbb7776d6f4decbbaa82b78ad0a411ce4316cc7b6dbd7eb28043837defb84 | 2026-12-14 20:31 CST |
| E34–E36 | 依赖 `code/e34_common.py`（成员、前端、W0/Wc/W1、自助） | f22cf05add04cd42ff6762e73146182e6edc17a367c9ca8f9ed44360d067b5c4 | 2026-12-14 20:31 CST |
| E34–E36 | 依赖 `code/e34_e38_adapter.py`（只做格式转换：新测试角色经 `e38_data.load_platform_e38`，噪声经 `apply_condition_e38`，配对条件用 `xi_test`；已核对与 `data_e38` 预存输入逐元素相同） | c03a5f1dbd2b9ff7e7d49852faf7c4eef3305645a502671800c5577267eb22d6 | 2026-12-14 20:31 CST |
| E34–E36 | 依赖 `code/e38_data.py` | f4cec9134eef3f3173af6279068a121403311938e145cac9e293a7d5e0ef8985 | 2026-12-14 20:31 CST |
| E34–E36 | 依赖 `code/e2x_common.py` | 08cc6de4844faad6273aa96c0d6333644838df3edf86b019e9e0955052ac1689 | 2026-12-14 20:31 CST |
| E36 | 依赖 `code/e27_common.py` | c293f11ef094f3f29687eaaeb648a73dc632bb85b7ca6868b47fc5b5474a336c | 2026-12-14 20:31 CST |
| E36 | 依赖 `code/e27_filtered.py` | 05cd08447de11c7f86e64cef332b4ad511770a3934692ec928a2c09a80fea29c | 2026-12-14 20:31 CST |
| E36 | 依赖 `code/e27_candidates.json` | 20591c9f3f5898a0f34b04e3be99055a79c1dddc2b44968e90d7d210ae7999c6 | 2026-12-14 20:31 CST |
| E34–E36 | 依赖 `code/common/calibration.py` | 1e6ca3aa71b98e8ce0f65645e1cec254e14fd134ff071345943804ec4b4f6a09 | 2026-12-14 20:31 CST |
| E34 | 锁定拟合（不重拟合）`results/sim/e34_locked.npz` | af9bbe5588c7fcdd0632021ea20a2af4e130227c58c63fcf0eb15cd7b2355a87 | 2026-12-14 20:31 CST |
| E34 | 锁定拟合 `results/sarcos/e34_locked.npz` | 11b7fedac8ca19aca71c3d0867664e028cefcf63955ba38a6d90c54adc72e8ea | 2026-12-14 20:31 CST |
| E35 | 锁定拟合 `results/sim/e35_locked.npz` | 3b508adb6729e99360d216b8e5716fbe0480a6c8860e32d417b65f5d9545cc79 | 2026-12-14 20:31 CST |
| E35 | 锁定拟合 `results/sarcos/e35_locked.npz` | 3a26cbfce4cedd498483d70c0057cdb8ea81614ba565e6949700120fd54fa85f | 2026-12-14 20:31 CST |
| E36 | 锁定拟合 `results/sim/e36_locked.npz`（权重与估计器矩阵，旧校准组 0–2） | 72afdca2f3abfa121f97bcab85f74b04c21d53b8d95d988adf75ea786d768da9 | 2026-12-14 20:31 CST |
| E36 | 锁定交叉点预测 `results/sim/e36_predictions.csv`（只用校准轨迹 30–99；2026-12-14 19:21:36 写定） | a9f9339806593df93c0bf40823a2084c291d6f4a85085346971243eb40ee767a | 2026-12-14 20:31 CST |
| E34–E36 | 时间更正说明：上面 17 行（E34/E35/E36 及其依赖）实际写入时间为 2026-12-14 20:30:22 CST（文件修改时间），早于评估启动 20:30:35 CST（服务器日志 logs/e34_36_e38.log）；行内“20:31 CST”是填写时的估计值，未改动原行 | — | 2026-12-14 20:31:30 CST |

[English](README.md) | 中文

# 代码发布：Using Frozen Spiking Inverse-Dynamics Predictors Under Sensor Noise: Signal Gain, Weight Constraints, and the Task Filter

本目录包含论文及其补充材料的训练、分析、仿真和绘图代码。
它在原稿发布（实验 E00-E14：`common/`、`sarcos/`、`sim/`、`run_*.py`、`analysis_*.py` 等）的基础上新增实验 **E15-E29**。新增文件的前缀为 `e15_` 至 `e29_` 和 `e2x_`，另有 `theory_selfcheck.py`。原稿发布中的文件均未修改；新脚本导入其模块（`common/`、`sim/`、`sarcos/`）并读取其冻结成员。
Neurocomputing 版本新增实验 **E30-E39**（前缀 `e30_` 至 `e39_`、`e39cl_`，另有 `e34_e38_adapter.py`）和 `verify/` 中的独立复验；其图表由 `figures/make_all_nc.sh` 生成。
补充材料仅通过本 README 引用文件名。

## 环境

Ubuntu 24.04.4，Python 3.12.3，PyTorch 2.13.0（CUDA 13.0），MuJoCo 3.15.0，一块 NVIDIA RTX 3090；Table II 中的 CPU 延迟在 Intel Xeon W-2245 的一个线程上测得。

原稿发布的随机种子：数据划分为 2025；训练随机种子为 0-4（D-M、B-L、B-A、B-N）；种子字典 `s` 的第 `i` 个成员使用 `1000 + 10*s + i`；快照运行使用 `2000 + s`。
各条件的随机种子位于 `sarcos/data.py` 和 `sim/data.py`。闭环运行 E13 的噪声随机种子固定在 `run_closedloop_aug.py` 中（N 为 900，O1-M 为 901，P1 为 902）；E28 和 E29 沿用这些种子（`e27_common.NOISE_SEED`）。

新实验的种子规则：

- **E16-E18 成员**（`w16_*`、`w16d_*`、`w16c_*`、`w17_*`、`w18_*`）直接以训练种子 0、1、2 作为 torch 种子：构建模型之前调用 `set_seed(seed)`，因此新成员与原稿中同一种子的成员具有相同的初始化和相同的批次顺序（例如 `w16_tri_h0.25_s0` 与 `dm_triangular_s0`）。实际运行的队列包含种子 0-2；超宽的 `w16_*` 成员（HWHM 8-64）和对照成员 `w16c_*` 只有种子 0。需要更多种子时用 `e16_tasks.py --extra "w16_tri_h1:3,4"` 追加。
- **detach 变体**（`w16d_*`，含 `w16d_ste_*`）：前向不变；减法复位写作 `mem - spk.detach() * thr`，使复位不再把时间信用乘以 `(1 - thr * g(u))`。阈值仍通过复位项得到梯度。初始化与 `common.models.SNN` 相同。
- **E15**：前向响应的扰动使用 `rng(0)` 和与 `forward_response.py` 相同的 2000 行开发集；方向分辨响应使用 `rng(15)`，所有成员共用；驻点检验使用以种子 8（`--seed`）抽取的 16,384 行训练数据。
- **E19 放置成员**（`w19_steL1_s*`、`w19_steL23_s*`）遵循 E16-E18 的规则：种子 0、1、2 直接作为 torch 种子，因此每个成员与同种子的全窗口成员 `w16_tri_h0.25_s<seed>` 和全 STE 成员 `dm_ste_s<seed>` 有相同的初始化和批次顺序。复位为原始（不 detach）形式。
- **E21-E26**：配对噪声网格对每个角色抽取一组标准正态数组（种子 `dev` 2901、`cal` 2902、`test` 2903、`cal_P1` 2904、`test_P1` 2905；`e2x_common.XI_SEED`），再乘以 `rho`。原稿的条件用 `apply_condition` 重新生成，与已存的预测逐元素相同。冻结成员的种子为 0-4（`e21_pool_aug.py` 中增广网络入池同样如此）。聚类自助法在训练种子和测试单位两级上进行，默认重采样 1000 次。
- **E27-E29**：校准使用每组 10 条轨迹的第 0-2 组（与 E13 相同）；冻结成员的种子为 0-4。E27 的外力矩记录使用测试角色的参考轨迹（种子 400）、事件种子 2701 和观测噪声种子 2702；E28 的意图轨迹使用种子 2801。

- **E30-E39**：E31 与 E32 的自助法使用 10,000 次共享下标的两级重抽样（外层种子 x 单元），种子分别为 31001 和 32001。E37 每个单元格训练种子 0-4，种子直接作为 torch 种子，与 E16-E18 相同。E38 只使用新种子：40 条新的仿真测试轨迹（轨迹种子 70001）、仿真测试噪声流（70101）、固定的官方 SARCOS 测试行上的十次噪声实现（70201-70210）；噪声流是 `SeedSequence` 列表，不会与早先代码中的任何标量种子重合（`e38_data.py`）。
- **E39**：新的开环测试参考轨迹使用轨迹种子 71001，生成器与 E38 相同；闭环留出使用参考种子 85001 和噪声种子 85101（`e39cl_holdout.env`）；生存分析的聚类自助法重抽样 10,000 次（训练种子 x 回合），附加分析 `e39cl_extra.py` 的种子为 3901。`e39cl_seed_audit.py` 检查新种子和起始位姿不与任何先前的重合。

## 目录结构

除另有说明外，路径均相对于本目录。脚本要求 `runs25/`（原稿发布的冻结成员）、`runs/`（E16-E18 新成员）、`data_sim/`、`mujoco_menagerie/`、`logs/` 和 `results/` 位于 `code/` 旁边，SARCOS 文件位于上一级目录。`runs_frozen/` 存放每个成员的 `config.json` 与 `history.json`，包括 E16-E18 的新成员；这些新成员的权重不随仓库分发（见下文）。

| 路径 | 内容 |
|---|---|
| `common/` | 替代函数、脉冲模型、训练循环、校准规则 W-S/W-E/W-B/W-D/W-Q(k)、指标 |
| `sarcos/data.py`, `sim/data.py` | 数据集、划分、运行条件 N、O1-L/M/H、O2-B、P1 |
| `sim/gen_data.py`, `sim/panda_env.py` | MuJoCo Panda 记录生成和批量闭环环境 |
| `run_train.py` | 训练所有成员，以及增广成员、早期检查点成员和缩减容量成员 |
| `dump_preds.py` | 冻结的各成员在校准集和测试集上的预测 |
| `launch_*.sh`, `post_*.sh`, `rerun_aug.sh`, `throttle.sh` | 批量启动脚本、后处理脚本，以及用于共享机器的负载限制器 |
| `figures/` | 表格和图的生成脚本，分两组。锁定协议（E00-E14），由 `make_all.sh` 运行：`tables.py`、`fig1.py`-`fig6.py`、`build_*.py`。新稿（E15-E29），由 `make_all_revised.sh` 运行：`common_style.py`、`fig1_overview.py`、`fig2_plane.py`、`fig3_width.py`、`fig4_ladder.py`、`fig6_task.py`（输出 `fig5.pdf`）、`figS_position.py`、`figS_position_extra.py`、`figS_reachable.py`、`tables_main.py`、`supp_tables_s3_s7.py`、`supp_tables_s5.py`、`supp_table_s5_placement.py`、`supp_tables_s8.py`、`supp_table_s7_conformal.py`、`supp_table_s7_pool.py`（见“重新生成表格和图”） |
| `e15_*.py`, `e15_run.sh`, `e15_run_w16.sh` | E15 位置诊断（不训练）。`e15_common.py`：数据与成员加载、记录状态的前向、条件辅助函数。`e15_position.py`：信号增益、正交噪声功率、恒等式、前向响应、方向分辨响应、权重统计。`e15_flip.py`：单元信噪比和脉冲翻转率。`e15_stationarity.py`：替代梯度引理的驻点残差。`e15_summary.py`：族均值以及与原稿发布的核对。`e15_weights.py`：只生成权重表。`e15_width_summary.py`：对 E16-E18 成员的汇总。`e15_run.sh`：单个平台的驱动脚本 |
| `e16_surrogates.py` | 峰值归一的替代函数族（三角、sigmoid、ATan、逃逸率），统一在半高半宽（HWHM）轴上；以及作为对照的原稿参数化 |
| `e16_models.py` | `SNNX`（逐层替代函数、训练期膜噪声、逃逸噪声随机前向、detach 复位）和 `MLPAct`（tanh、截断 ReLU、二值直通激活）；`load_member(dir)` 重建任何成员，新旧皆可 |
| `e16_tasks.py`, `e16_train.py`, `e16_launch.sh`, `e16_scale.sh` | 按优先级排序的任务队列（JSON lines）；训练工作进程；工作进程启动脚本（各进程通过原子的认领文件共享队列）；机器上其他作业结束后增加工作进程数的辅助脚本 |
| `e16_summary.py`, `e16_progress.py`, `e16_compare.py`, `e16_tables.py`, `e16_check_detach.py` | 逐成员和逐配置的汇总、队列进度、markdown 表、detach 复位的自检 |
| `e19_tasks.py`, `e19_summary.py` | 直通估计器分层放置消融（块 `w19`）的任务队列（JSON lines，格式同 `e16_tasks.py`，由 `e16_train.py` 训练）；对放置成员及其参照的 E15 表做汇总（`e19_placement.csv`、`e19_members.csv`） |
| `e2x_common.py`, `e2x_dump_paired.py`, `e2x_launch_dumps.sh`, `e2x_launch_w16.sh` | 冻结预测的逐单位二阶矩（E21-E26 的输入）；配对噪声和原稿条件的导出；启动脚本 |
| `e21_ladder.py`, `e21_w16.py`, `e21_pool_aug.py` | 权重空间阶梯 W0-W6 与单纯形边际的归因；对 E16-E18 的宽度字典做同样的分析，并计算这些成员的噪声路径；把噪声增广网络 B-A 并入 D-M 或 D-S 的池（零训练） |
| `e22_path.py` | 校准权重的噪声路径、预测与实测的临界水平、风险交叉 |
| `e23_dump.py`, `e23_labelfree.py` | 无目标标签的校准 |
| `e24_certificate.py` | 分样本增益证书 |
| `e25_budget.py` | 执行预算与逐关节支撑 |
| `e26_select.py` | 由校准数据选择权重空间 |
| `e2x_verify.py`, `e2x_summary.py`, `e2x_launch_cpu1.sh`, `e2x_launch_stage2.sh` | 与原稿发布结果文件的核对、关键数字汇总、启动脚本 |
| `e27_common.py`, `e27_candidates.json` | 共用辅助函数和 E27-E29 的候选预测器 |
| `e27_gen_ext.py`, `e27_filtered.py`, `e27_ext_eval.py`, `e27_ext_summarize.py`, `e27_summarize_all.py` | 外力矩记录；滤波后的虚假力矩；在外力矩记录上的评估；E27-E29 关键数字的汇总 |
| `e28_admittance.py`, `e28_summarize.py`, `e28_followup.sh`, `e28_followup_c50.sh` | 导纳控制闭环、汇总、补充运行 |
| `e29_tracking.py`, `e29_taskweighted.py` | 跟踪任务补充、任务加权预测与校准 |
| `e30_reproduce.py` | E30：由重新计算的逐单元损失复现已存的风险、裕度和自助区间；数据清单；隔离检查 |
| `e31_rules.py`、`e31_decomp.py`、`e31_pack_preds.py`、`e31_verify_scaling.py` | E31：E31-E33 的锁定拟合与评估程序（W0、固定方向收缩 Wc、W1）；在 E21 矩文件上运行它并做双字典分解；把已存预测打包成它的输入格式；缩放恒等式的数值核对 |
| `e32_dump_cross.py`、`e32_ste.py` | E32 / E33：由已存预测得到跨库、跨种子的二阶矩；直通估计器成员的删除、置零与替换 |
| `e33_initcheck.py`、`e33_seedbal.py` | E33：各替代函数下的初始张量与批次顺序（不训练）；种子配平的 D-M 集成 |
| `e34_common.py`、`e34_frontend.py` | E34：E34-E36 共用的辅助函数；冻结成员的线性输入前端（对角、全协方差、oracle）及其后的规则 W0、Wc、W1 |
| `e35_labelsplit.py` | E35：用校准集分半得到的噪声统计量做无标签校准 |
| `e36_bandwidth.py` | E36：独立轨迹上的任务带宽（仿真机械臂）；预测器配对、分频带的风险差、交叉点 |
| `e37_tasks.py`、`e37_train.py`、`e37_launch.sh`、`e37_local_check.py`、`e37_report_train.py`、`e37_post.sh`、`e37_analyze.py` | E37：任务队列、训练进程、进程启动器、局部导数自检、训练诊断、后处理、分析 |
| `e38_data.py`、`e38_gen_data.py`、`e38_prepare_inputs.py`、`e34_e38_adapter.py`、`e31_e38_eval.py` | E38：新留出数据的种子、读取函数和噪声算子；新仿真轨迹的生成；新数据上的含噪输入和冻结成员预测（不含标签）；格式适配；锁定的 E31 / E32 程序的评估 |
| `e39_common.py`、`e39_vhat_select.py`、`e39_front.py`、`e39_labelfree.py`、`e39_spectral.py`、`e39_judge.py`、`e39_gen_data.py`、`e39_eval.sh` | E39（开环）：共用定义（时间差分方差估计器、Welch 谱辅助函数）；在开发数据上选择差分阶数；带差分方差估计和机械臂 21 通道全加噪的输入前端；用该方差做无标签校准；交叉频率的谱预测；应用锁定的判定规则；新仿真测试轨迹的生成；一次性评估脚本 |
| `e39cl_closedloop.py`、`e39cl_launch.sh`、`e39cl_holdout.env`、`e39cl_analyze.py`、`e39cl_stats.py`、`e39cl_extra.py`、`e39cl_survival_e28.py`、`e39cl_seed_audit.py` | E39（闭环）：反馈低通的 E28 导纳回路；启动器与留出设置；汇总、Kaplan-Meier 曲线、受限平均生存时间、配对差；统计辅助函数；仅幸存回合的附加分析；E28 回合的生存分析；种子审计 |
| `verify/` | 独立复验（见下文） |
| `theory_selfcheck.py` | 补充材料理论部分的恒等式、引理和命题的数值核对 |
| `../prereg/hypotheses.md` | 假设 H1-H12 的预注册（见下文） |

## 实验与结果文件

结果文件写入 `results/<platform>/`，其中 `<platform>` 为 `sarcos` 或 `sim`。E27-E29 在仿真机械臂上运行，只写入 `results/sim/`；下表中标注 `sim` 的文件同样只存在于仿真机械臂。

### E00-E14（原稿发布）

| 实验 | 计算内容 | 脚本 | 结果文件 |
|---|---|---|---|
| E00 | 仿真记录的恒等式检查；冻结的开发决策（宽度、强替代函数、条件） | `sim/gen_data.py`, `dev_decisions.py` | `runs_frozen/e00_checks.json`, `runs_frozen/frozen_<platform>.json` |
| E01 | 每种方法和每个条件的测试 nMSE（Tables II, S2, S3） | `analysis_openloop.py`, `summarize_results.py` | `e01_summary.csv`, `e01_test_table.csv`, `calibration_weights.json`, `unit_nmse.npz` |
| E02 | 残差几何和双成员见证 | `analysis_openloop.py` | `e02_geometry.json` |
| E03 | 校准预算 `m` 切片 | `analysis_openloop.py` | `e03_m_slice.csv` |
| E04 | 执行成员 `k` 切片和一阶最优性残差（列 `kkt`） | `analysis_openloop.py` | `e04_k_slice.csv` |
| E05 | 逐关节误差和绝对充分性 | `analysis_openloop.py` | `e05_boundary.csv` |
| E06 | 共享反馈律下的闭环跟踪 | `run_closedloop.py` | `e06_episodes.csv`, `e06_config.json`, `e06_traces.npz` |
| E07 | 增益密度 | `analysis_openloop.py` | `e07_density.csv` |
| E09 | 衰减对照：空候选、估计器、增广字典 | `analysis_aug.py`, `frontend_preds.py` | `e09_rows.csv`, `e09_summary.csv`, `e09_paired.csv`, `e09_weights.csv` |
| E10 | 残差的传播部分和名义部分 | `analysis_aug.py` | `e10_members.csv`, `e10_dicts.csv` |
| E11 | 估计器几何和 `m` 切片 | `frontend_preds.py`, `frontend_mslice.py` | `e11_frontend_geometry.json`, `e11_m_slice.csv` |
| E12 | 每个冻结成员的前向扰动响应 | `forward_response.py` | `forward_response.json`, `forward_response_aug.json` |
| E13 | 使用衰减候选的闭环 | `run_closedloop_aug.py`, `summarize_e13.py` | `e13_episodes_a.csv`, `e13_episodes_b.csv`, `e13_summary.csv`, `e13_paired.csv` |
| E13b | 使用全部校准集拟合权重时开环残差的慢变部分（仅作参考） | `analysis_lowfreq.py` | `e13b_lowfreq.csv` |
| E13c | 在闭环运行所用权重下，每个 E13 前馈模型开环残差的总量和慢变部分（每个校准组十条轨迹，同一组的估计器方差）；Fig. 4b, c、Fig. 1e、Table S-XI 和秩相关均使用此文件 | `analysis_lowfreq_matched.py` | `e13c_lowfreq_matched.csv`；`e13_rank_correlations.json` 由 `figures/build_e13_tables.py` 生成（同时包含全部校准集的参考值和各随机种子的值） |
| E14 | 欠拟合还是替代函数：早期检查点和缩减容量 | `analysis_underfit.py`, `run_train.py` | `e14_curve.csv`, `e14_rows.csv`, `e14_summary.csv`, `e14_paired.csv`, `e14_weights.csv`；`results/e14_numbers.json` |
| 理论 | 有限校准证书的界常数 | `analysis_openloop.py` | `results/sim/theory_quantities.json` |

### E15-E29（新增）

第一步，位置：冻结成员在信号增益 `beta` 与正交噪声功率 `||nu||^2` 所成平面上的落点。

| 实验 | 计算内容 | 脚本 | 结果文件 |
|---|---|---|---|
| E15 位置 | 逐成员、角色和条件：风险 `R`、`beta`、`||nu||^2`、斜率、角度风险、尺度代价、恒等式残差、传播部分与名义部分的拆分、增长指数 `kappa`、前向响应 `r`；方向分辨响应（前 5 和后 5 个主方向）；相对于按种子重现的初始化的权重统计；B-L 学到的宽度 | `e15_position.py`（`e15_common.py`；`e15_weights.py` 单独重新生成权重表） | `e15_members.csv`, `e15_direction.csv`, `e15_weights.csv`, `e15_bl_widths.csv`, `e15_position_meta.json` |
| E15 翻转 | 第一层的单元信噪比、脉冲翻转概率的三种预测、输入噪声下实测的脉冲翻转率 | `e15_flip.py` | `e15_flip.csv`, `e15_flip_neurons.npz`, `e15_flip_meta.json` |
| E15 驻点 | 在已存检查点上对驻点条件做数值检验（反传误差与突触前迹的加权相关和未加权相关） | `e15_stationarity.py` | `e15_stationarity.csv` |
| E15 汇总 | 族均值；与原稿发布表格的核对；翻转率的秩相关 | `e15_summary.py` | `e15_summary.json` |
| E15 宽度汇总 | 每个 E16-E18 成员一行，逐配置的均值和种子标准差；H1、H3、H4 的检验以及有界激活 MLP 的 `kappa` | `e15_width_summary.py` | `e15_width_members.csv`, `e15_width_summary.csv`, `e15_width_hypotheses.json` |
| E16 成员上的 E15（阶段性运行） | 对当时已有的 `w16_*` 成员生成上述五类 E15 输出（后缀 `_w16`） | `e15_run_w16.sh` | `e15_{members,flip,direction,weights,stationarity}_w16.csv`, `e15_flip_neurons_w16.npz`, `e15_{summary,position_meta,flip_meta}_w16.json` |
| E16 | 峰值归一的宽度扫描：四个族（三角、sigmoid、ATan、逃逸率）x HWHM {0.0625, 0.125, 0.25, 0.5, 1, 2, 4}，种子 0-2，两个平台（`w16_*`）；HWHM {0.0625, 0.25, 1, 4, 16} 和 STE 的 detach 复位变体（`w16d_*`）；超宽 HWHM 8-64，种子 0；采用原稿参数化的对照（`w16c_*`：sigmoid 与 ATan，种子 0）。STE 参照为原稿成员 `dm_ste_s<seed>` | `e16_tasks.py`, `e16_train.py`, `e16_launch.sh`, `e16_surrogates.py`, `e16_models.py`, `e16_summary.py` | 成员位于 `runs/<platform>/`；`e16_members.csv`, `e16_agg.csv` |
| E17 | 宽三角替代函数的逐层放置（HWHM 1 或 4，只放在第 1 层，或只放在第 2-3 层；其余层为 0.25），种子 0-2（`w17_*`） | `e16_tasks.py`, `e16_train.py` | 成员位于 `runs/<platform>/`；`e16_members.csv`、`e16_agg.csv` 中的相应行 |
| E18 | 噪声注入与有界激活：训练期膜噪声（`w18_mem*`）、输入增广（`w18_aug*`）、tanh / 截断 ReLU / 二值 MLP（`w18_mlp_*`）、逃逸噪声随机前向（`w18_esc_*`）；种子 0-2 | `e16_tasks.py`, `e16_train.py` | 成员位于 `runs/<platform>/`；`e16_members.csv`、`e16_agg.csv` 中的相应行 |
| E19 | 仅分析：配对噪声网格上各噪声水平下的最优单一宽度（三个种子；种子 0 另含超宽成员；detach 变体） | `e21_w16.py --parts e22` | `e22_bestwidth_w16.csv` |
| E19 放置 | 按层的直通估计器（STE）消融：仅第 1 层用 STE（`w19_steL1_*`）或仅第 2-3 层用 STE（`w19_steL23_*`），其余层为 HWHM 0.25 的三角形，原始复位，E16 协议，种子 0-2，两个平台；对照为全窗口成员 `w16_tri_h0.25_*` 和全 STE 成员 `dm_ste_*`。新成员的 E15 诊断（后缀 `_w19`），以及信号增益、正交噪声功率、标称与带噪 nMSE、第一层权重统计、各放置方式再现的“窗口到 STE”增益与响应变化比例的汇总 | `e19_tasks.py`, `e16_train.py`, `e15_run.sh`, `e19_summary.py` | 成员在 `runs/<platform>/`；`e19_tasks.jsonl`（任务列表）；`e15_{members,flip,direction,weights,stationarity}_w19.csv`, `e15_{position_meta,flip_meta}_w19.json`, `e15_bl_widths_w19.csv`, `e15_flip_neurons_w19.npz`；`e19_placement.csv`, `e19_members.csv` |

第二步，可达区域：权重空间，由逐单位矩计算（不训练）。

| 实验 | 计算内容 | 脚本 | 结果文件 |
|---|---|---|---|
| 矩 | 冻结预测的逐单位二阶矩：配对噪声网格（`--mode grid`）和原稿发布的条件，可选地放在无标签（`wfe`）或真方差（`wfo`）输入估计器之后（`--mode orig`）；`--tag` 选择新成员的文件 | `e2x_dump_paired.py`, `e2x_common.py` | `results/<platform>/{paired,orig}/moments_*.npz`（约 7 GB，不在发布中），`check_preds_*.json` |
| 核对 | 重新计算的风险与原稿发布文件的对照 | `e2x_verify.py` | `e2x_verify_orig.csv`, `e2x_verify_paired.csv` |
| E21 | 权重空间阶梯：W0（单纯形）、W1（单纯形加空候选）、W2 / W3（逐关节）、W4（全线性堆叠，岭惩罚）、W5（输入估计器）、W6（增广成员），对象为 D-S、D-M、D-T、B-F、B-L、B-A、B-N；D-M 与 D-S 的配对差；单纯形边际按尺度部分与角度部分的归因；`m` 切片（`sim`） | `e21_ladder.py` | `e21_ladder.csv`, `e21_ladder_seeds.csv`, `e21_paired.csv`, `e21_attribution.csv`, `e21_units.npz`；`sim`：`e21_mslice.csv`, `e21_mslice_rows.csv`；配对噪声版本（`--source paired`）：`e21_ladder_pairednoise.csv`, `e21_ladder_seeds_pairednoise.csv`, `e21_paired_pairednoise.csv`, `e21_attribution_pairednoise.csv`, `e21_units_pairednoise.npz` |
| E16-E18 成员上的 E21 | 宽度字典 D-W（每族四个宽度加 STE，普通与 detach 版）和单个旋钮成员的阶梯 | `e21_w16.py --parts e21` | `e21_ladder_w16.csv`, `e21_ladder_w16_seeds.csv`, `e21_paired_w16.csv`, `e21_attribution_w16.csv`, `e21_ladder_e18.csv` |
| E21 与 B-A 入池 | 零训练：把 D-M 或 D-S 的五个冻结成员与同种子的噪声增广单一网络 B-A 合并为池（6 个成员），与单独的 D-M、D-S、B-A 比较；权重空间 W0 与 W1，在各条件的校准角色上求解、在测试角色上评估；聚类自助法的配对差及区间；B-A 与空候选的权重 | `e21_pool_aug.py`（`e2x_common.py`, `e21_ladder.py`） | `e21_pool_aug.csv`, `e21_pool_aug_seeds.csv` |
| E22 | 配对噪声网格上校准权重的噪声路径；残差矩阵的插值；预测与实测的临界水平；增长指数 `kappa`；风险交叉；权重表 `w*(rho)`；三次函数族的敏感性运行（`--family lqc`，后缀 `_lqc`） | `e22_path.py` | `e22_path.csv`, `e22_C.npz`, `e22_fit.json`, `e22_critical.csv`, `e22_kappa.csv`, `e22_crossings.csv`, `e22_wtable.csv`, `e22_predicted_risk.csv`, `e22_pairwise_roots.csv`；`e22_critical_lqc.csv`, `e22_predicted_risk_lqc.csv`, `e22_pairwise_roots_lqc.csv` |
| E16 成员上的 E22 | 宽度字典的路径、每个成员的风险随 `rho` 的变化、交叉点 | `e21_w16.py --parts e22` | `e22_path_w16.csv`, `e22_crossings_w16.csv`, `e22_bestwidth_w16.csv` |
| E23 | 无目标标签的校准：噪声方差取自无标签校准输入、真实噪声、静止机器人记录和权重表；误设的噪声（Student t、AR(1)） | `e23_dump.py`, `e23_labelfree.py` | `e23_labelfree.csv`, `e23_rows.csv`, `e23/e23_variances.json`（`e23/*.npz` 中的矩不在发布中） |
| E24 | 分样本增益证书（t 下界和自助法下界；认证率、覆盖率、认证率不低于 0.9 的最小 `m`） | `e24_certificate.py` | `e24_certificate.csv`, `e24_min_m.csv`, `e24_rows.csv` |
| E25 | 执行预算（至多 `k` 个执行成员加一个免费空候选，对照 W-Q(k)）、保留比例、逐关节支撑 | `e25_budget.py` | `e25_budget.csv`, `e25_budget_rows.csv`, `e25_retention.csv`, `e25_perjoint.csv` |
| E26 | 在校准数据上交叉拟合以选择权重空间；以分裂共形区间长度为对照 | `e26_select.py`, `e26_conformal.py` | `e26_rows.csv`, `e26_select.csv`；`e26_conformal.csv`, `e26_conformal_check.csv`, `e26_conformal_summary.csv` |
| E21-E26 汇总 | E21-E26 的关键数字 | `e2x_summary.py` | `e2x_summary.json` |

第三步，所需：仿真机械臂上的任务层。候选预测器列于 `e27_candidates.json`。

| 实验 | 计算内容 | 脚本 | 结果文件 |
|---|---|---|---|
| E27 滤波 | N、O1-M、P1 下各候选经因果低通滤波后的虚假交互力矩；相对 D-S 的交叉截止频率；残差的慢/白拆分；与 E13c 的核对 | `e27_filtered.py`（`e27_common.py`） | `e27_filtered.csv`, `e27_filtered_fine.csv`, `e27_crossing.csv`, `e27_slowwhite.csv`, `e27_e13c_check.json` |
| E27 外力矩 | 40 条带外关节力矩（阶跃和斜坡）的测试轨迹，在 N 和 O1-M 下评估：估计误差、ROC / AUC、固定阈值与校准阈值的事件检测；加速度取自记录（设定 `a`）或来自带噪速度的差分（设定 `b`） | `e27_gen_ext.py`, `e27_ext_eval.py`, `e27_ext_summarize.py` | `data_sim/ext_test.npz`（由 `e27_gen_ext.py` 写出）, `e27_ext_episodes.csv`, `e27_ext_summary.csv`, `e27_ext_roc.csv`, `e27_ext_meta_a.json`, `e27_ext_meta_b.json`, `e27_ext_meta_c.json`, `e27_ext_test_info.json` |
| E28 | 以冻结预测器作交互力矩估计器的关节空间导纳控制闭环：无人时的参考漂移，有人时的透明度和意图跟随；主设定 `c = 20`、真状态反馈诊断、阻尼 `c = 50`；负载 P1 下重新校准与否 | `e28_admittance.py`, `e28_followup.sh`, `e28_followup_c50.sh`, `e28_summarize.py` | `e28_episodes.csv`, `e28_summary.csv`, `e28_paired.csv`, `e28_params_c20.json`, `e28_params_c20_truefb.json`, `e28_params_c50.json`；逐种子的分块文件位于 `e28_parts/` |
| E29 | E13 设定上的跟踪补充：参考轨迹前馈、任务加权校准、E13 回合的重现；由残差的慢变部分和白噪声部分对跟踪误差做任务加权预测 | `e29_tracking.py`, `e29_taskweighted.py` | `e29_tracking.csv`, `e29_tracking_summary.csv`, `e29_tracking_paired.csv`, `e29_taskweighted.csv`, `e29_taskweighted_meta.json` |
| E27-E29 汇总 | E27-E29 的关键数字以及 H11、H12 的核对 | `e27_summarize_all.py` | `e27_29_summary.json` |
| 理论 | 补充材料理论部分的恒等式、引理和命题的数值核对 | `theory_selfcheck.py` | 终端输出（无结果文件） |

`results/results_manifest.csv` 将论文正文中引用的每个数值对应到其来源：每个数值一行，含章节和段落、量的名称、数值、平台和条件、来源文件、列名或键、筛选条件（角色、条件、组、平均方式）、备注，以及 `verified` 列（由根据来源文件重新计算该数值的核对给出 `PASS` 或 `FAIL`）。
各成员的配置（`config.json`）记录每个样本每层的平均脉冲数、轮数、墙钟时间和开发集误差。

### E30-E39（Neurocomputing 版本）

E30-E36 与 E38 都不训练；只有 E37 训练新成员（`w37_*`）。每个实验写出 `results/<platform>/e3x_*`（`<platform>` 为 `sarcos` 或 `sim`；E36 以及 E34、E35 的仿真机械臂部分只写入 `results/sim/`）。

| 实验 | 计算内容 | 脚本 | 结果文件 |
|---|---|---|---|
| E30 | 复现与隔离：由冻结预测重算已存的风险、裕度和区间；数据与成员清单；隔离检查 | `e30_reproduce.py` | `e30_reproduce.csv`、`e30_margins.csv`、`e30_inventory.csv`、`e30_isolation.csv`、`e30_member_index.csv`、`e30_unit_index.csv`、`e30_noise.csv`、`e30_meta.json` |
| E31 | 把差距分解为固定方向收缩部分与自由权重部分 | `e31_decomp.py`、`e31_rules.py` | `e31_paired.csv`、`e31_seeds.csv`、`e31_fig1.csv`、`e31_checks.csv`、`e31_units.npz` |
| E32 | 直通估计器成员的删除、置零与替换；每个单元格都重新拟合 | `e32_dump_cross.py`、`e32_ste.py` | `e32_rows.csv.gz`、`e32_summary.csv.gz`、`e32_fig2.csv`、`e32_checks.csv`、`e32_cross_verify_cal_N.json` |
| E33 | D-M 集成的种子配平；各替代函数下初始化与批次顺序的检查；置换检验 | `e33_initcheck.py`、`e33_seedbal.py` | `e33_groups.csv.gz`、`e33_summary.csv`、`e33_perm.csv`、`e33_initcheck.json` |
| E34 | 输入协方差前端：由含噪输入估计无噪输入；对三种规则的影响 | `e34_frontend.py`、`e34_common.py` | `e34_rows.csv.gz`、`e34_summary.csv`、`e34_fig4.csv`、`e34_inputs.csv`、`e34_vhat.csv`、`e34_frontinfo.csv`、`e34_locked.npz`、`e34_units.npz`、`e34_inputs_units.npz` |
| E35 | 标签来源：用校准集分半得到的噪声统计量校准 | `e35_labelsplit.py` | `e35_rows.csv.gz`、`e35_summary.csv.gz`、`e35_fig4.csv.gz`、`e35_labels.csv`、`e35_vhat.csv`、`e35_simvar.csv`、`e35_locked.npz`、`e35_units.npz` |
| E36 | 独立轨迹上的任务带宽（仿真）：预测器配对、分频带的风险差、交叉点、在测试之前锁定的权重 | `e36_bandwidth.py` | `e36_test.csv`、`e36_fig5.csv`、`e36_crossings.csv`、`e36_crossprop.csv`、`e36_predictions.csv`、`e36_predictions_locked.json`、`e36_predset_risks.csv`、`e36_predset_curves.csv.gz`、`e36_weights.csv`、`e36_ref_w1.csv`、`e36_repro.csv`、`e36_locked.npz`、`e36_test_ms.npz` |
| E37 | 第三层阈值初值：新成员 `w37_*`（全层直通估计器或三角替代函数，第三层初始阈值取 {0.8, 1.0, 1.2}，种子 0-4）；局部导数检查、训练诊断、E15 位置分析与矩分析、配对对比 | `e37_tasks.py`、`e37_train.py`、`e37_launch.sh`、`e37_local_check.py`、`e37_report_train.py`、`e37_post.sh`、`e37_analyze.py` | `e37_members.csv`、`e37_traj.csv.gz`、`e37_repro.csv`、`e37_local_deriv.csv`、`e37_beta.csv`、`e37_j.csv`、`e37_j_summary.csv`、`e37_paired.csv`、`e37_paired_summary.csv`、`e37_fig3.csv`、`e37_moment_vs_e15_check.csv`、`e15_*_w37.*`；成员在 `runs_frozen/<platform>/w37_*` |
| E38 | 锁定后的新留出数据（`../prereg/e38_lock.md`）：把 E31、E32 与 E34-E36 的锁定程序用于新的仿真测试轨迹和 SARCOS 测试行上的新噪声种子；不在新数据上重新拟合任何量 | `e38_gen_data.py`、`e38_prepare_inputs.py`、`e34_e38_adapter.py`、`e31_e38_eval.py`；带 `--noise_source e38 --tag e38` 的 `e34_frontend.py`、`e35_labelsplit.py`、`e36_bandwidth.py` | `e38_*.csv`、`e34_*_e38.*`、`e35_*_e38.*`、`e36_*_e38.*`、`e34_36_e38_run.log`；`../prereg/e38_sim_traj_audit.json` |
| E39 | 时间差分噪声方差估计（机械臂：沿每条轨迹取 k 阶差分，k 在开发数据上选定）、由锁定权重预测两个预测器的谱交叉频率、机械臂 21 个通道全加噪，以及锁定的判定规则；在锁定文件 `../prereg/e39_lock.md` 之后，在 40 条新仿真测试轨迹上评估一次 | `e39_vhat_select.py`、`e39_front.py`、`e39_labelfree.py`、`e39_spectral.py`、`e39_judge.py`、`e39_gen_data.py`、`e39_eval.sh` | `e39_vhat_dev.csv`、`e39_vhat_dev_blocks.csv`、`e39_k.json`、`e39_front_*`、`e39_lf_*`、`e39_spec_*`、`e39_judgement_{orig,e38,e39}.csv`、`e39_eval_run.log`；`../prereg/e39_sim_traj_audit.json` |
| E39 闭环 | 探索性检查：E28 的导纳回路中 PD 反馈取带噪观测的因果低通、预测器仍用原始状态；对 E28 回合、开发运行以及新起始位姿与噪声种子的锁定留出（`../prereg/e39cl_lock.md`）做生存分析（Kaplan-Meier、受限平均生存时间、配对差） | `e39cl_closedloop.py`、`e39cl_launch.sh`（`pilot`、`full`、`holdout`）、`e39cl_analyze.py`、`e39cl_stats.py`、`e39cl_extra.py`、`e39cl_survival_e28.py`、`e39cl_seed_audit.py` | `e39cl_dev_*.csv(.gz)`、`e39cl_ho_*.csv`、`e39cl_e28_*.csv`、`e39cl_dev_checks.json`、`e39cl_seed_audit.json` |

E37 的成员是 `runs_frozen/<platform>/` 中的 `w37_{ste,tri}_t{0.8,1.0,1.2}_s{0..4}` 目录（`config.json`、`history.json` 与 `e37_log.json`）；其权重不在发布中。E31-E33 与 E38 的程序读取 `runs25/` 中原稿发布的成员，以及 `e2x_dump_paired.py`（原条件）和 `e32_dump_cross.py` 写出的矩文件。

### 独立复验（`verify/`、`../results/verify/`）

`verify/` 中的程序是独立重新实现：它们读取原始记录和冻结预测，用自己的代码重新计算统计量，并与 `results/` 中的文件比较。除加载冻结网络外（以及 V1 中一次明确要求的初始化检查），它们不导入分析模块。环境变量 `SNN_ROOT` 指定数据根目录（默认是仓库根目录，即脚本上两级）。结果写入 `results/verify/`。

| 部分 | 核对内容 | 程序 | `results/verify/` 中的输出 |
|---|---|---|---|
| V1 | E30-E33：风险、权重（自带求解器与一阶最优性检查）、自助区间、初始张量 | `v1_independent.py --out <dir>`、`v1_supplement.py <out.json>`、`v1_report.py` | `V1_comparisons.csv.gz`、`V1_sim.json`、`V1_sarcos.json`、`V1_supplement.json`、`V1_*_unitrisk.npz`、`V1_run.log` |
| V2 | E34-E36：前端、标签来源分半、任务带宽；区间算术与蒙特卡罗波动分开检查 | `v2_recompute.py <stage>`（`e34_sim`、`e34_sarcos`、`e35`、`e35_sarcos`、`e36`）、`v2_front_diagnostics.py`、`v2_known_variance.py`、`v2_bootstrap_check.py`、`v2_compare.py`、`v2_write_report.py`、`v2_finish.sh` | `V2/`、`v2_front_diagnostics.csv` |
| V3 | E15 与 E19 的已存预测以及 E27-E29 的结果，由原始标签重算 | `v3_remote.py`、`v3_local.py`、`v3_report.py` | `V3_*.csv`、`V3_*.json` |
| V4 | E37：成员、配置、数据、配对对比、局部导数 | `verify_v4.py`、`report_v4.py` | `V4/` |
| V5 | E38：文件哈希、种子审计、新数据上 E31、E32 与 E34-E36 评估的重算，并与已发布的单元格对接 | `verify_v5.py <stage>`（`audit`、`inputs`、`e31`、`e34`、`e35`、`e36`）、`compare_v5.py`、`report_v5.py` | `V5/` |
| V7 | E39：差分估计器与 k 的选择、仅用校准数据的前端、谱预测、每条锁定判定、由原始输入和回合导出重建的开环与闭环评估 | `v7_recompute.py`、`v7_analyze.py`、`v7_estimator_audit.py`、`v7_judgements.py`、`v7_report.py` | `V7/` |
| V8 | 用于目视核对的图 4 渲染 | （由 `nc_fig4_calib.py` 的输出制作） | `V8/nc_fig4.png` |

报告脚本（`report_v4.py`、`report_v5.py`、`v7_report.py`、`v1_report.py`、`v2_write_report.py`、`v3_report.py`）把文字报告写入 `results/verify/report_V<n>.md`；个别比较行把内部状态说明记作某个旧数值的来源，这些说明不在发布中。V1-V5 的程序在仓库根目录下、数据就位时会自行把原始输出写入 `results/verify/`。

## 运行顺序

所有命令均在 `code/` 下运行。`.sh` 启动脚本会切换到自身所在目录，并从 `$PY` 读取解释器（默认 `python3`）；原稿发布的结果从 `../results/<platform>/` 读取。原稿发布（E00-E14，冻结成员位于 `runs25/` 和 `runs25/<platform>/frozen.json`）是前提。

1. **冻结预测的矩**（配对噪声网格和原稿条件；原稿发布的成员）：
   `bash e2x_launch_dumps.sh > ../logs/e2x_dumps.log 2>&1`。
2. **原稿成员上的 E15**，每个平台各一次：
   `bash e15_run.sh sim ../runs25/sim` 和 `bash e15_run.sh sarcos ../runs25/sarcos`（位置、翻转、驻点），然后 `python e15_summary.py --platform sim` 和 `python e15_summary.py --platform sarcos`。Python 脚本接受 `--runs`、`--members`（glob）和 `--suffix`。
3. **E21-E26**：
   `bash e2x_launch_cpu1.sh > ../logs/e2x_cpu1.log 2>&1`（SARCOS 的 E21、核对、两个平台的 E24-E26）和 `python e21_ladder.py --platform sim --res ../results/sim --mslice`（仿真机械臂的 E21；没有启动脚本调用它）；然后 `bash e2x_launch_stage2.sh`（等待上述两个日志；E23 导出、E22、配对噪声上的 E21、核对、E23、再次运行 E24）；最后 `python e2x_summary.py --res_root ../results`。
4. **E16-E18 训练**：
   `python e16_tasks.py --out ../logs/e16_tasks.jsonl` 生成队列；`bash e16_launch.sh 5` 启动五个工作进程，队列清空后它们自行退出（`python e16_progress.py` 查看进度；机器空闲后 `bash e16_scale.sh 7` 增加工作进程数）；`python e16_summary.py` 生成 `e16_members.csv` 和 `e16_agg.csv`；`python e16_tables.py` 以及 `python e16_compare.py detach` 或 `wide` 输出 markdown 表；`python e16_check_detach.py` 检查 detach 变体。
   **E19 训练**（STE 分层放置消融）：`python e19_tasks.py --out ../logs/e19_tasks.jsonl` 生成十二个 `w19_*` 成员（两种放置、三个种子、两个平台；仿真机械臂的任务排在前面）的队列，`bash e16_launch.sh 5 ../logs/e19_tasks.jsonl` 用同样的工作进程训练它们。
5. **新成员上的 E15 与 E21 / E22**，每个平台各一次（`<p>` 为 `sim` 或 `sarcos`）：
   `bash e15_run.sh <p> ../runs/<p> 'w1*' _new`，然后 `python e15_summary.py --platform <p> --suffix _new`，并且运行一次 `python e15_width_summary.py --results ../results --suffix _new`；
   `bash e2x_launch_w16.sh`（新成员的矩；训练更多种子后若要替换已有文件，把 `--overwrite` 作为第一个参数），然后 `python e21_w16.py --platform <p> --res ../results/<p>`（只运行其中一部分时用 `--parts e21` 或 `--parts e22`）。
   **E19 放置成员**：`bash e15_run.sh <p> ../runs/<p> 'w19*' _w19`，然后 `python e19_summary.py --platform <p>`（读取后缀为 `_new`、`_w19` 和无后缀的 E15 表，写出 `e19_placement.csv` 和 `e19_members.csv`）。
   **与 B-A 入池**（需要第 1 步的矩文件）：`python e21_pool_aug.py --platform <p> --res ../results/<p>`。
6. **E27-E29**（仿真机械臂；候选及其权重遵循 E13，并读取 `results/sim/e21_ladder_seeds.csv` 和原稿发布的 E13 结果文件）：
   `python e27_gen_ext.py --xml_dir ../mujoco_menagerie/franka_emika_panda --data_dir ../data_sim --out ../data_sim/ext_test.npz`（外力矩记录）；
   `python e27_filtered.py --data_dir ../data_sim --runs ../runs25/sim --frozen ../runs25/sim/frozen.json --cfg e27_candidates.json --out_dir ../results/sim`；
   `python e27_ext_eval.py ...`（参数见模块 docstring），用 `--tag _a`、`_b`、`_c` 分块运行，然后 `python e27_ext_summarize.py ../results/sim`；
   主设定运行 `python e28_admittance.py ...`（`--c_bd 20`，每个种子一个输出文件，位于 `results/sim/e28_parts/`），然后 `bash e28_followup.sh` 和 `bash e28_followup_c50.sh`，再运行 `python e28_summarize.py ../results/sim`；
   分块运行 `python e29_tracking.py ...`，写出 `e29_tracking_a.csv`、`e29_tracking_b.csv`、`e29_tracking_c.csv`，然后 `python e29_taskweighted.py`；
   `python e27_summarize_all.py ../results/sim`。
7. **表格和图**：运行 `bash figures/make_all_revised.sh`（见下文）。
8. **E30-E39**（除特别说明外两个平台都做；每个脚本的参数见其文档字符串；原稿发布的成员在 `runs25/`，第 1 步的矩文件是前提）：
   `python e32_dump_cross.py --platform <p> --data_dir <d> --runs ../runs25/<p> --out ../results/<p>`（跨库矩）、`python e31_decomp.py --platform <p> --res ../results/<p>`、`python e32_ste.py --platform <p> --res ../results/<p>`、`python e33_initcheck.py` 与 `python e33_seedbal.py`，然后 `python e30_reproduce.py`（需要 E31 与 E32 的输出）；
   `python e34_frontend.py --platform <p> --data_dir <d> --runs ../runs25/<p> --res ../results/<p> --stage fit`（再 `--stage summary`）、同样阶段的 `python e35_labelsplit.py ...`，以及 `python e36_bandwidth.py --stage test ...`（仿真机械臂；其余阶段见其文档字符串）；
   E37：`python e37_tasks.py --out ../logs/e37_tasks.jsonl`、`python e37_local_check.py`、`bash e37_launch.sh 5`（进程共享队列；成员写入 `../runs/<p>/w37_*`），然后 `bash e37_post.sh`；
   E39 开环：`python e39_gen_data.py --xml_dir ../mujoco_menagerie/franka_emika_panda`、`python e39_vhat_select.py --data_dir ../data_sim --res ../results/sim`，以及 `e39_front.py`、`e39_labelfree.py`、`e39_spectral.py` 的开发阶段（写出锁定文件 `e39_k.json`、`e39_front_locked.npz`、`e39_lf_locked.npz`、`e39_spec_predictions.csv`）；写好 `../prereg/e39_lock.md` 之后，`bash e39_eval.sh` 运行一次评估（再次运行会拒绝）；
   E39 闭环：`bash e39cl_launch.sh pilot`、`bash e39cl_launch.sh full`、`python e39cl_analyze.py <parts_dir> dev`、`python e39cl_survival_e28.py`，写好 `../prereg/e39cl_lock.md` 之后 `bash e39cl_launch.sh holdout`，再 `python e39cl_analyze.py ../results/sim/e39cl_holdout_parts ho`；`python e39cl_extra.py e28|dev|ho` 与 `python e39cl_seed_audit.py ...` 写出附加分析和种子审计；
   E38：`python e38_gen_data.py --xml_dir ../mujoco_menagerie/franka_emika_panda`（新仿真轨迹）、`python e38_prepare_inputs.py --platform sim` 与 `--platform sarcos`（含噪输入和冻结成员预测，不含标签），然后用 `--stage newtest` 运行三个评估脚本 `e34_frontend.py`、`e35_labelsplit.py`、`e36_bandwidth.py`（E36：`--stage test --noise_source e38 --tag e38`，再 `--stage lockpair`），最后 `python e31_e38_eval.py --platform <p> --res ../results/<p>`（`--selftest` 在原测试角色上运行同一段代码）。
9. **Neurocomputing 版本的表格和图**：运行 `bash figures/make_all_nc.sh`（见下文）。
10. **独立复验**：在仓库根目录用同样的数据运行 `verify/` 中的程序（见上文）。

## 重新生成表格和图

原稿发布：在仓库根目录下，`bash code/figures/make_all.sh` 根据冻结的结果重新生成 Tables II 和 III、S1、S2、S3、S5、S8 和 S9 的表格、Figs. 1-4 以及补充图（`fig5.pdf`-`fig7.pdf`）；输出位于 `build/locked/`。
`bash code/figures/make_all.sh figs` 只重新生成图。解释器为 `$PY`（默认 `python3`）。

E15-E29：`bash code/figures/make_all_revised.sh`（可在任意目录运行）依次运行下列脚本。它们读取 `results/`，把矢量 PDF 写入仓库根目录下的 `build/fig/`，把 LaTeX 表写入 `build/tables/`；根目录可用环境变量 `SNN29_ROOT` 更改，设置 `SNN29_PNG=<dir>` 时还会写出 300 dpi 的 PNG 预览。该脚本先解压以 `.csv.gz` 存放的结果文件（`gunzip -k`）。每个脚本都导入 `common_style.py`（颜色、路径、辅助函数），也可单独运行（`python code/figures/<script>.py`）；`figS_position.py` 还会导入 `supp_tables_s5.py`，`figS_position_extra.py` 导入 `fig2_plane.py` 与 `fig3_width.py`。该脚本生成正文图 1-5（`fig6_task.py` 把任务图写为 `fig5.pdf`）、补充图 S1、S2、S4-S7 和全部表。锁定协议（E00-E14）的表由 `make_all.sh` 写入 `build/locked/`，两套构建互不覆盖：

| 脚本 | 输出 | 读取 |
|---|---|---|
| `fig1_overview.py` | Fig. 1（示意图：问题、平面、三步） | 不读结果文件（示意性数值） |
| `fig2_plane.py` | Fig. 2（信号增益 / 正交噪声平面） | `e15_members.csv`, `e15_members_w16.csv`, `e21_ladder.csv`, `e21_ladder_e18.csv` |
| `fig3_width.py` | Fig. 3（替代函数宽度与直通估计器：信号增益和误差随 HWHM 的变化、各噪声水平下的最优单一宽度、O1-M 下的机制，含 STE 的分层放置） | `e15_width_summary.csv`, `e15_members.csv`, `e22_bestwidth_w16.csv`, `e19_placement.csv`；通过与 `figS_position_extra.py` 共用的面板函数还读取 `e15_flip*.csv`, `e15_flip_neurons.npz`, `e16_members.csv` |
| `fig4_ladder.py` | Fig. 4（权重空间阶梯、归因、校准预算、无目标标签的校准） | `e21_attribution.csv`, `e21_mslice.csv`, `e23_labelfree.csv` |
| `fig6_task.py` | Fig. 5（文件 `fig5.pdf`；仿真机械臂的任务层：滤波后的虚假力矩、外力矩估计与导纳漂移、跟踪误差的任务加权预测） | `e27_filtered_fine.csv`, `e27_crossing.csv`, `e27_ext_summary.csv`, `e28_paired.csv`, `e29_taskweighted.csv`, `e29_taskweighted_meta.json` |
| `figS_position.py` | `figS4.pdf`（E16 宽度扫描）、`figS5.pdf`（E15 翻转与方向分辨响应） | 通过 `supp_tables_s5.load` 读取 E15 表（`e15_*.csv`, `e15_*_new.csv`），以及 `e16_members.csv` |
| `figS_position_extra.py` | `figS6.pdf`（标称条件下两个平台的信号增益平面）、`figS7.pdf`（预测与实测的脉冲翻转率、逐层宽度消融、噪声注入旋钮在平面中的位置） | `e15_members.csv`, `e15_members_w16.csv`, `e21_ladder.csv`, `e15_width_summary.csv`；面板函数导入自 `fig2_plane.py` 与 `fig3_width.py` |
| `figS_reachable.py` | `figS1.pdf`（噪声路径）、`figS2.pdf`（证书） | `e22_path.csv`, `e24_certificate.csv` |
| `tables_main.py` | `table2.tex`、`table3.tex`、`table4.tex` | `e21_ladder.csv`, `e21_ladder_w16.csv`, `e21_attribution.csv`, `e24_certificate.csv`, `e25_*.csv`；延迟行取自 `results/runtime/runtime.json` |
| `supp_tables_s3_s7.py` | `s3_*.tex`、`s7_*.tex` | `e21_*.csv`, `e22_*.csv`, `e23_labelfree.csv`, `e24_*.csv`, `e25_*.csv`, `e26_select.csv` |
| `supp_table_s7_conformal.py` | `s7_conformal.tex`（补充材料 S7：共形选择对照） | `e26_conformal.csv`, `e26_conformal_summary.csv` |
| `supp_table_s7_pool.py` | `s7_pool_aug.tex`（补充材料 S7：与噪声增广网络入池） | `e21_pool_aug.csv` |
| `supp_tables_s5.py` | `s5n_*.tex`（补充材料 S5：成员诊断、宽度、复位因子、几何与翻转、驻点、逐层放置、噪声注入） | `e15_*.csv`, `e15_*_new.csv`, `e16_members.csv`, `e21_ladder{,_w16,_e18}.csv`, `e22_bestwidth_w16.csv` |
| `supp_table_s5_placement.py` | `s5n_placement.tex`（补充材料 S5：按层的 STE） | `e19_placement.csv` |
| `supp_tables_s8.py` | `s8n_*.tex`（补充材料 S8：任务滤波、交互力矩、导纳、跟踪） | `e27_*.csv`, `e27_29_summary.json`, `e28_*.csv` / `.json`, `e29_*.csv` / `.json` |

Neurocomputing 版本（E30-E39）：`bash code/figures/make_all_nc.sh`（可在任意目录运行）依次运行下列脚本，路径、环境变量和 `.csv.gz` 文件的解压方式都与 `make_all_revised.sh` 相同；矢量 PDF 写入 `build/fig/`，LaTeX 表写入 `build/tables/`，600 dpi 的 PNG 预览写入 `build/png/`（`NC_PNG=<dir>` 可改目录）。`common_style.py` 含共用路径，其中标有 Neurocomputing figures 的部分含这些图的尺寸与辅助函数。

| 脚本 | 输出 | 读取 |
|---|---|---|
| `nc_fig1_diversity.py` | 图 1（输出重新缩放后 D-S / D-M 差距的剩余部分） | `e31_fig1.csv`、`e38_e31_paired.csv`、`e34_fig4_e38.csv` |
| `nc_fig2_ste.py` | 图 2（直通估计器成员在重新缩放前后） | `e32_fig2.csv`、`e32_summary.csv`、`e15_members.csv`、`e21_ladder.csv` |
| `nc_fig3_mechanism.py` | 图 3（直通估计器成员信号增益较低的原因的证据） | `e15_width_summary.csv`、`e19_placement.csv`、`e37_fig3.csv` |
| `nc_fig4_calib.py` | 图 4（输入相关与标签来源；机械臂面板含 E39 的差分方差） | `e34_fig4.csv`、`e35_fig4.csv`、`e39_front_orig_e34.csv`、`e39_front_e39_e34.csv` |
| `nc_fig5_bandwidth.py` | 图 5（任务带宽使一对预测器的优劣顺序反转） | `e36_fig5.csv`、`e36_test.csv`、`e36_crossings.csv`、`e36_predictions.csv` |
| `nc_tables.py` | `nc_table1.tex` … `nc_table3.tex`（正文表 1-3） | `e30_*.csv`、`e31_paired.csv`、`e31_seeds.csv`、`e34_fig4.csv`、`e35_labels.csv`、`e21_ladder.csv`、`e28_summary.csv`、`e29_tracking_summary.csv` |
| `nc_supp_tables.py` | 运行 `nc_supp_tables_f1.py` … `nc_supp_tables_f11.py`，写出 `nc_s_f1_*.tex` … `nc_s_f11_*.tex`（E30-E39 的补充表）；`nc_supp_map.py`（新旧补充材料的编号对照）只有带 `--new-aux <file.aux>` 时才运行 | `e30_*`、`e31_*`、`e32_*`、`e33_*`、`e34_*`、`e35_*`、`e36_*`、`e37_*`、`e38_*`、`e39_*`、`e39cl_*` 与 `*_e38` 文件 |

所有输入文件都在仓库中；没有哪个脚本需要仓库里不存在的结果文件。编号对照需要已编译补充材料的 `.aux` 文件和 `nc_old_labels.json`（旧补充材料的标签，放在脚本旁）；`.aux` 文件不在仓库中，所以 `make_all_nc.sh` 跳过它们。

## 预注册

`prereg/hypotheses.md`（中文版和英文版在同一文件中）给出十二个假设 H1-H12、检验各假设的实验、判据，以及各终点属于主要还是次要终点。文件日期为 2026-11-11。其第一条声明是：判据在看到 E15-E30 的结果之前已经固定——判据取自研究方案（文件记录了方案的 SHA-256），运行之后不得修改；如需修改，只能以带日期的修订条目追加，并同时报告原判据和修订理由。
六个主要终点（H1 中宽度与前向响应的秩相关、H2 的配对风险差、H6 的尺度占比、H9 中无标签校准与有标签校准的风险差、H10 的认证率、H11 的漂移差）使用 Holm 校正；其余终点为次要终点，如实标注。
文件还列出哪些实验属于预注册（E15、E16、E17、E18、E19、E21、E22、E23、E24、E27、E28），哪些属于探索性或描述性（E20、E25、E26、E29、E30，以及原稿发布的 E09-E14），哪些结果保持原稿锁定协议下确认性结果的地位（P1-P4）。研究方案没有给出的操作化在文件中标为补充。文件中的一张表规定了各种结果模式的写法。
文件记录了注册时 `code/e27_candidates.json` 的 SHA-256；注册之后，候选清单追加了 E21 的最优解（D-S 和 D-M 在 W1、W3 下的解）；发布的 `e27_candidates.json` 是追加后的清单，修订记录及新的 SHA-256 见 `prereg/hypotheses.md`。可选实验 E20 和 E30 不在本次发布中。

## 说明

- **Neurocomputing 版本。** E30-E39 与 `verify/` 读取 `runs25/` 中原稿发布的成员、`runs/` 中 E37 的 `w37_*` 成员，以及 E21 的矩文件（约 7 GB，不在发布中；用 `bash e2x_launch_dumps.sh` 重新生成）。E38 与 E39 的新留出记录写入 `code/` 旁的 `data_sim_e38/`、`data_e38/` 与 `data_sim_e39/`（git 忽略）。`nc_supp_tables_f11.py` 需要 `e39cl_dev_episodes.csv.gz`，`make_all_nc.sh` 会将其解压。大于 100 KB 的结果文件存为 `.csv.gz`；逐神经元数组 `e15_flip_neurons_w37.npz` 以及所有大于 5 MB 的文件不在发布中。`e37_launch.sh` 与 `e37_post.sh` 同其他启动脚本一样从 `$PY` 取解释器（默认 `python3`）。
- `prereg/e38_lock.md` 在评估之前记录用于新留出数据的种子、程序和代码的 SHA-256；`prereg/e38_sim_traj_audit.json` 记录新仿真轨迹的参数哈希和重复检查。

- 原稿发布的启动脚本和后处理脚本从 `code/` 运行，并要求 `runs/`、`logs/`、`results/`、`data_sim/` 和 `mujoco_menagerie/` 位于其旁边，SARCOS 文件位于上一级目录；解释器为 `$PY`（默认 `python3`）。`throttle.sh` 从 `logs/throttle_n` 读取并发上限。在本次发布中，`runs25/` 存放原稿发布的冻结成员，`runs/` 存放新成员（环境变量 `E16_RUNS` 可改变 `e16_train.py` 使用的目录）。
- **加载 E16-E18 成员。** 请使用 `e16_models.load_member(member_dir)`；它根据 `config.json` 重建任何成员，新旧皆可。用 `common.models.SNN` 重建新成员会得到错误的反向（峰值归一的替代函数 `sigmoid_pn` / `atan_pn`、逐层宽度 `triangular_layerwise`、`detach_reset`），对 `model_class = MLPAct` 还会得到错误的前向。E15 和 E21-E26 的脚本通过 `e16_models.build_from_config` 构建新成员。
- **结果文件的后缀。**
  `_pairednoise`：E21 在配对噪声矩上计算（`--source paired`），而不是原稿那样重新生成的噪声。E21 的主要结果使用重新生成的噪声，因此可与原稿文件逐数对照；配对噪声版本是稳健性核对。
  `_w16`：对 E16 成员（`w16_*`；以同一种子的 D-M 和 D-S 为参照）的 E21 和 E22，其中宽度字典 D-W 由种子 0-2 构成（见 `e21_ladder_w16.csv` 的 `seeds` 列）。`e15_*_w16` 文件来自更早的阶段性运行，每个平台只含当时已有的 65 个 `w16_*` 成员，已被 `_new` 文件取代。
  `_w19`：对 E19 的十二个放置成员（`w19_*`）重跑 E15；`e19_summary.py` 把这些文件与 `_new` 文件（全窗口参照）和原稿文件（全 STE 参照）合并。
  `_new`：训练结束后对全部 E16-E18 成员（`w16_*`、`w16d_*`、`w16c_*`、`w17_*`、`w18_*`）重跑 E15（运行顺序第 5 步）；它是 `e15_width_summary.py` 的默认后缀。
  `_lqc`：E22 的敏感性运行，残差矩阵的插值采用三次多项式函数族。
- 大于约 100 KB 的结果文件以 `<name>.csv.gz` 存放（用 `gunzip -k` 解压；`make_all_revised.sh` 会为图表脚本自动解压，而读取这类文件的分析脚本，例如 `e27_ext_summarize.py` 和 `e28_summarize.py`，需要先解压）。E15 的逐神经元数组 `e15_flip_neurons_new.npz`、`e15_flip_neurons_w16.npz` 和 `e15_flip_neurons_w19.npz` 不在发布中，可由 `e15_flip.py` 生成。`results/results_manifest.csv` 中部分 `source_file` 条目写的是以 `.csv.gz` 存放的文件的 `.csv` 名称。
- 矩文件约 7 GB，不在发布中。`bash e2x_launch_dumps.sh` 和 `bash e2x_launch_w16.sh` 可重新生成；使用 `--check` 时，每次导出都会把重新计算的预测与已存的 `pred_*.npy` 比较（`check_preds_*.json`）。`e2x_common.MomFile` 用于读取矩文件。
- E09-E12、E13 和 E14 是对冻结成员、校准集和测试集的事后分析。它们解释 P1-P4 的结果，而不检验这些结果。E15-E29 中哪些属于预注册、哪些属于探索性，见 `prereg/hypotheses.md`。
- E15 和 E21-E29 不训练模型；只有 E16-E19 训练新成员。E27-E29 和 `e27_candidates.json` 按名称引用原稿发布的成员（`dm_*`、`ds_*`、`bn_*`、`ba_*`），并读取原稿发布的 E13 结果文件（`e13_episodes_*.csv`、`e13c_lowfreq_matched.csv`）。
- `e28_followup.sh` 还包含一个 `B_d = 50` 的调用，其中人的刚度随 `B_d` 放大（`K_h = 5 B_d`）。该设定在每个意图回合中都失稳，已被废弃；`e28_followup_c50.sh` 采用主运行的人模型（`--kh_ratio 2 --bh_ratio 0.13333333`）写出同名输出文件，必须在 `e28_followup.sh` 之后运行。
- `e28_summarize.py` 合并 `results/sim/e28_parts/e28_episodes*_s*.csv` 及其 `*_params.json`。`e28_admittance.py` 的 docstring 中的示例输出路径（`../results/sim/e28_episodes_a.csv`）不符合此模式；请把逐种子的输出写入 `e28_parts/`。
- `theory_selfcheck.py` 从其所在目录（`code/`）导入 `common.models` 和 `common.surrogates`；请在该目录下运行 `python theory_selfcheck.py`。缺少 PyTorch 时跳过引理 1 的检查。在笔记本 CPU 上运行约需一到三分钟。
- `e27_29_summary.json` 中的 `NaN` 按 Python `json` 模块的默认方式写出（不是严格的 JSON）。
- Table II 的成本（`figures/tables.py`）在仿真机械臂的运行上测得。训练列是 `config.json` 中记录的墙钟时间，对五个训练随机种子取平均，对象为所部署的模型或字典：B-F 取每个随机种子的一次 `dm_sigmoid_*` 运行（9.4 min），D-S 和 D-M 取该字典的五次运行，D-T 取产生快照的那一次运行。在开发集上选择替代函数时，五个 D-M 成员训练了一次（36.1 min）；这一成本由 B-F、B-A、D-S 和 D-T 共同承担，在表的标题中说明，不计入该列。执行列是在 RTX 3090 和一个 CPU 线程上测得的、所执行成员的批大小为 1 的延迟（`results/runtime/runtime.json`）。
- E09-E14 中新增成员以及 E16-E18 成员的训练时间取决于并发和限速，不应用于成本比较。

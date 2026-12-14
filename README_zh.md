[English](README.md) | 中文

# Using Frozen Spiking Inverse-Dynamics Predictors Under Sensor Noise: Signal Gain, Weight Constraints, and the Task Filter

论文 *Using Frozen Spiking Inverse-Dynamics Predictors Under Sensor Noise: Signal Gain, Weight Constraints, and the Task Filter* 的代码、运行配置、结果文件和预注册。论文及其补充材料中的每张表、每幅图都可以由本仓库的文件重新生成，每个数值都能追溯到保存它的文件。

## 内容

| 路径 | 内容 |
|---|---|
| `code/` | 训练、分析、仿真和作图代码。`code/README_zh.md` 列出每个实验（锁定协议的 E00–E14、新分析的 E15–E29 与 Neurocomputing 版本的 E30–E39）对应的脚本与结果文件、随机种子和运行顺序。 |
| `code/figures/` | 表与图的生成脚本，分两组：`make_all.sh` 对应锁定协议（E00–E14），`make_all_revised.sh` 对应新分析（图 1–5、表 II–IV，以及 E15–E29 的补充图表）；`make_all_nc.sh` 生成 Neurocomputing 版本（E30–E39）的图 1–5、表 1–3 与补充表。 |
| `code/verify/` | 独立复验程序，用于核对 E15–E39 的结果：不导入分析模块，直接从原始标签和冻结预测重新计算所报告的统计量，并与 `results/` 中的文件逐项比较。 |
| `results/` | 每张表、每幅图背后的结果文件：`results/sarcos/` 与 `results/sim/` 对应两个平台，`results/runtime/` 对应时延测量。`results/results_manifest.csv` 把论文正文中的每个数值对应到其来源文件、列、选取条件和校验标记；`results/results_manifest_locked_runs.csv` 对锁定协议的运行做同样的对应；`results/e15_width_*` 汇总两个平台上的宽度扫描；`results/summary_all_results.txt` 是锁定协议结果文件的纯文本汇总。较大的表以 `.csv.gz` 存放。`results/{sim,sarcos}/e30_*` 至 `e39_*`、`e39cl_*` 以及 `*_e38.*` 是 E30–E39 的结果。 |
| `results/verify/` | `code/verify/` 的输出：独立重算的统计量、与原文件的逐项比较表和运行日志（子目录 `V2`、`V4`、`V5`，以及文件 `V1_*`、`V3_*`）。 |
| `runs_frozen/` | 每个训练成员的 `config.json` 与 `history.json`（超参数、所选宽度、轮数、墙钟时间、开发集误差、各层脉冲数、训练曲线），冻结的开发阶段决策 `frozen_sarcos.json` 与 `frozen_sim.json`，仿真检查 `e00_checks.json`，以及 SARCOS 的划分清单。宽度、位置和噪声注入实验（E16–E18）的成员是 `runs_frozen/sarcos/` 与 `runs_frozen/sim/` 中的 `w16*`、`w17*`、`w18*` 目录；直通估计器分层放置消融（E19）的成员是 `w19*` 目录；第三层阈值初值实验（E37）的成员是 `w37*` 目录，其中还有 `e37_log.json`（初始与训练后的阈值和发放统计）。 |
| `prereg/` | `hypotheses.md`，假设及其判据的预注册；`e38_lock.md`，在评估 E38 的新留出数据之前写成的程序、种子和代码哈希的锁定文件；`e38_sim_traj_audit.json`，新仿真轨迹的审计记录；`e39_lock.md` 与 `e39cl_lock.md`，E39（开环评估与闭环留出）的判定规则、种子和代码哈希的锁定文件，`e39_sim_traj_audit.json` 是 E39 新轨迹的审计记录。 |

## Release 附件

有三个文件超出 git 树的体积限制，作为本仓库的 Release 附件提供（https://github.com/Shengda21/SNN1/releases）。它们是锁定协议（E00–E14）的成员，也是 E15–E29 使用的冻结预测器：

| Release 附件 | 大小 | 内容 | 下载后放置位置 |
|---|---|---|---|
| `members_sarcos.tar.gz` | 271 MB | SARCOS 每个成员的训练权重（`model.pt`）、配置和历史，以及该平台的冻结决策 | 解压到 `runs25/`（得到 `runs25/sarcos/<member>/`） |
| `members_sim.tar.gz` | 183 MB | 仿真机械臂的同类文件 | 解压到 `runs25/`（得到 `runs25/sim/<member>/`） |
| `unit_nmse.npz` | 139 MB | SARCOS 每个方法、随机种子和条件的逐测试行 nMSE，供 `code/summarize_results.py` 的聚类自助法读取；机械臂的对应文件（按测试轨迹）已在树中 | `results/sarcos/unit_nmse.npz` |

E15–E29 的脚本从 `runs25/` 读取这些成员。E00–E14 的 Python 脚本通过 `--runs` 指定目录；它们的启动脚本（`launch_*.sh`、`post_*.sh`）使用 `runs/`，重新训练的结果也写入该目录。

E16–E19 新成员的权重未随附。它们的配置和训练历史在 `runs_frozen/` 中，可用相同的种子（相同的初始化和批次顺序）由 `code/e16_tasks.py`（E16–E18）、`code/e19_tasks.py`（E19）与 `code/e16_train.py` 重新训练。在 `code/` 下执行，要求发布的成员已放在 `runs25/`，数据已按下文准备好：

```bash
python e16_tasks.py --out ../logs/e16_tasks.jsonl     # 生成全部 E16–E18 成员的优先级队列
bash e16_launch.sh 5                                  # 五个工作进程共享队列；成员写入 ../runs/<platform>/
python e19_tasks.py --out ../logs/e19_tasks.jsonl     # 直通估计器分层放置消融（块 w19）的队列
bash e16_launch.sh 5 ../logs/e19_tasks.jsonl          # 同样的工作进程训练其成员
```

`python e16_progress.py` 显示队列进度，`python e16_summary.py` 重建 `e16_members.csv` 与 `e16_agg.csv`。`code/README_zh.md` 的运行顺序（第 4、5 步）接着给出读取新成员的分析。

## 重新生成表与图

需要 Python 3 及 `numpy`、`pandas`、`matplotlib`。在仓库根目录执行：

```bash
bash code/figures/make_all.sh            # 锁定协议（E00–E14）：表和图 -> build/locked/
bash code/figures/make_all.sh figs       # 同上，只生成图
bash code/figures/make_all_revised.sh    # 新分析（E15–E29）：图 1–5、表、补充图表 -> build/fig/、build/tables/
```

`make_all.sh` 重新生成补充材料中保留的锁定协议的表；`make_all_revised.sh` 生成全部新内容（图 1–5、表 II–IV，以及 E15–E29 的补充图 S1、S2、S4–S7 与补充表；任务图为图 5）。两套构建写入不同的目录。`make_all_revised.sh` 会先解压 `.csv.gz` 结果文件。解释器由环境变量 `$PY` 指定（默认 `python3`）。

```bash
bash code/figures/make_all_nc.sh         # Neurocomputing 版本（E30–E39）：图 1–5、表 1–3、补充表 -> build/fig/、build/tables/
```

`make_all_nc.sh` 依次运行 `code/figures/` 中的 `nc_fig1_diversity.py` … `nc_fig5_bandwidth.py`（图 1–5）、`nc_tables.py`（表 1–3）和 `nc_supp_tables.py`（补充表 `nc_s_f1_*.tex` … `nc_s_f8_*.tex`）。脚本读取 `results/`，先解压 `.csv.gz` 文件，把矢量 PDF 写入 `build/fig/`，LaTeX 表写入 `build/tables/`，600 dpi 的 PNG 预览写入 `build/png/`。所需输入文件都在仓库中。新旧补充材料之间的编号对照（`nc_supp_map.py`）需要已编译补充材料的 `.aux` 文件，仓库不含该文件；只有调用 `python code/figures/nc_supp_tables.py --new-aux <file.aux>` 时才会生成。脚本使用 `code/figures/common_style.py` 中标有 Neurocomputing figures 的部分。

## 复现实验

所报告运行的环境：Ubuntu 24.04.4、Python 3.12.3、PyTorch 2.13.0（CUDA 13.0）、MuJoCo 3.15.0、一块 NVIDIA RTX 3090；CPU 时延在 Intel Xeon W-2245 的单线程上测得。Python 包：`torch`、`numpy`、`pandas`、`scipy`、`matplotlib`、`mujoco`。

### 数据

- **SARCOS。** 从 GPML 数据页（http://gaussianprocess.org/gpml/data/）下载 `sarcos_inv.mat` 与 `sarcos_inv_test.mat`，放在仓库根目录。脚本从 `code/` 以 `--data_dir ..` 引用该目录。划分记录在 `runs_frozen/sarcos_split_manifest.json`。
- **仿真机械臂。** 把 MuJoCo Menagerie（https://github.com/google-deepmind/mujoco_menagerie）克隆到仓库根目录；被控对象为 `franka_emika_panda/panda_nohand.xml`，其执行器替换为直接力矩输入。用下面的命令生成记录：

  ```bash
  python code/sim/gen_data.py --xml_dir mujoco_menagerie/franka_emika_panda --out data_sim
  ```

  它把训练、开发、校准、测试、负载和闭环参考记录以及一致性检查 `e00_checks.json` 写入 `data_sim/`。

### 流水线

脚本在 `code/` 中运行，并要求 `runs25/`（发布的成员）、`runs/`（本地训练的成员）、`logs/`、`results/`、`data_sim/` 和 `mujoco_menagerie/` 位于其旁边。`<p>` 为 `sarcos` 或 `sim`，`<d>` 为 `..` 或 `../data_sim`。每个脚本的文件头说明其参数。

- **锁定协议（E00–E14）。**
  1. 开发集上的宽度网格：`python run_train.py --platform <p> --data_dir <d> --block width --seed 0 --out ../runs/<p>`。
  2. 开发决策与正式训练：`bash launch_formal.sh <p> <d>` 冻结宽度、强替代函数和噪声水平（`dev_decisions.py` -> `runs/<p>/frozen.json`），并训练随机种子 0–4 的 D-M、D-S、D-T、B-L、B-A、B-N 各块。`throttle.sh` 在共享机器上限制并发训练进程数。
  3. 开环分析：`bash post_train.sh` 导出冻结预测，并运行 `analysis_openloop.py`（E01–E05、E07）与 `forward_response.py`（E12）。`python profile_runtime.py --out ../results/runtime/runtime.json` 测量执行成本。
  4. 闭环 E06：`python run_closedloop.py --data_dir ../data_sim --xml_dir ../mujoco_menagerie/franka_emika_panda --runs ../runs/sim --frozen ../runs/sim/frozen.json --out ../results/sim`。
  5. 衰减分析 E09–E12：`bash launch_aug.sh <p> <d> all`（机械臂上另加 `qqd`）、`bash launch_aug2.sh <p> <d> all`，然后 `bash post_aug.sh` 与 `bash rerun_aug.sh`；`frontend_mslice.py` 计算 E11 的校准预算切片。
  6. 闭环 E13：以第 4 步的参数运行 `python run_closedloop_aug.py`，然后 `python summarize_e13.py ../results/sim`、`analysis_lowfreq_matched.py`（E13c）和 `analysis_lowfreq.py`（E13b）。
  7. 欠拟合对照 E14：`bash launch_e14.sh`、`bash launch_e14_cap.sh`、`bash post_e14.sh`。
- **新分析（E15–E29）。** 运行顺序见 `code/README_zh.md`：冻结预测的矩、E15 位置诊断、E21–E26 权重空间分析、E16–E19 新成员的训练，以及任务层上的 E27–E29。

随机种子：数据划分 2025；训练种子 0–4；随机种子字典 `s` 的成员 `i` 使用 `1000 + 10*s + i`；快照运行使用 `2000 + s`；条件种子见 `code/sarcos/data.py` 与 `code/sim/data.py`；闭环运行的噪声种子固定在 `code/run_closedloop_aug.py` 与 `code/e27_common.py` 中。E15–E29 的种子列在 `code/README_zh.md` 中。

## Neurocomputing 版本：实验 E30–E39 与独立复验

实验 E30–E39 在 E15–E29 之上增加了 Neurocomputing 版本的分析。每个实验一行说明（脚本、结果文件和运行顺序见 `code/README_zh.md`）：

- **E30**：由冻结预测复现已存的风险与裕度，数据与成员清单，以及隔离检查。
- **E31**：把字典之间的差距分解为固定方向收缩部分与自由权重部分。
- **E32**：直通估计器成员的删除与替换，每个单元格都用锁定的程序重新拟合。
- **E33**：集成的种子配平（拉丁方式的种子分配），以及不同替代函数下初始化与批次顺序的检查。
- **E34**：输入协方差前端：由含噪输入估计无噪输入的线性估计器，以及它们能去除多少差距。
- **E35**：标签来源：用校准集分半得到的噪声统计量代替带标签的目标记录进行校准。
- **E36**：独立轨迹上的任务带宽：两个预测器的优劣顺序随交互力矩频带的变化。
- **E37**：训练第三层初始阈值取不同值的新成员，分别用直通估计器和三角替代函数。
- **E38**：在锁定文件 `prereg/e38_lock.md` 之后，把 E31、E32 与 E34–E36 的锁定程序用于新的留出数据（新的仿真测试轨迹、SARCOS 测试行上的新噪声种子）。
- **E39**：沿每条轨迹时间轴的差分估计白噪声方差、两个预测器谱交叉频率的预测、机械臂 21 个输入通道全部加噪，以及反馈低通后的闭环检查与回合生存分析；在锁定文件 `prereg/e39_lock.md`（开环，新的仿真测试轨迹）和 `prereg/e39cl_lock.md`（闭环，新的起始位姿与噪声种子）之后，在新数据上评估一次。

`code/verify/` 与 `results/verify/` 是独立复验。每一部分都从原始记录和冻结预测重新实现所核对结果的计算，并把结果与原文件比较：V1 对应 E30–E33，V2 对应 E34–E36，V3 对应 E15、E19 与 E27–E29 的已存预测，V4 对应 E37，V5 对应 E38（数据哈希、种子审计，以及 E31、E32 与 E34–E36 的评估），V7 对应 E39（估计器、锁定判定、开环与闭环评估）；`results/verify/V8/` 是用于目视核对的图 4 渲染。程序写入 `results/verify/`；其中的比较表是 `*comparison*.csv` 与 `comparisons.csv`。`report_*.py`、`v1_report.py`、`v2_write_report.py`、`v3_report.py` 把比较表整理成文字报告。数据根目录默认是仓库根目录（环境变量 `SNN_ROOT` 可覆盖），并要求 `code/` 旁有 `runs25/`、`runs/`（E37 的 `w37_*` 成员）、`data_sim/`、SARCOS 文件，V5 还需要 `data_e38/`。个别比较行把内部状态说明记作某个旧数值的来源，这些说明不在仓库中。

`data_e38/`、`data_sim_e38/` 与 `data_sim_e39/`（新的留出记录和含噪输入）由 `code/e38_gen_data.py`、`code/e38_prepare_inputs.py` 与 `code/e39_gen_data.py` 重新生成，不存放在仓库中；超过 5 MB 的大结果文件和逐神经元数组 `e15_flip_neurons_w37.npz` 也未随附。

## 预注册

`prereg/hypotheses.md` 给出假设 H1–H12、检验它们的实验及其判据，这些内容在看到新实验的结果之前已经确定。`prereg/e38_lock.md` 对 E38 起同样的作用：它在评估新的留出数据之前固定了种子、程序和代码的 SHA-256。

## 引用

```bibtex
@article{frozen_spiking_inverse_dynamics_2026,
  title  = {Using Frozen Spiking Inverse-Dynamics Predictors Under Sensor Noise: Signal Gain, Weight Constraints, and the Task Filter},
  author = {<authors>},
  year   = {2026},
  note   = {<journal or preprint details>}
}
```

## 许可

MIT 许可证，见 `LICENSE`。

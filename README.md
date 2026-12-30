# TidalTrack Workflow

孤立卫星在静态 NFW 宿主势中的初始条件生成、批处理和子晕分析。仓库只包含源码、参数表、配置模板和测试。运行时在本机生成 IC、快照、HBT 星表和分析文件。

| 目录 | 任务 | R200 内目标粒子数 | 积分程序 |
|---|---|---:|---|
| [tt](tt) | 480 个基准模型 | 10⁶ | [Gadget4-tt](https://github.com/fhtouma/Gadget4-tt) |
| [tt_highres](tt_highres) | 16 个同编号收敛测试 | 10⁷ | Gadget4-tt |
| [tt_SIDM](tt_SIDM) | 4 个基准模型 × 2 种散射模型 | 10⁶ | GIZMO 加本仓库的 NFW 补丁 |

三套工作流都用 [HBTplus_tt](https://github.com/fhtouma/HBTplus_tt) 追踪子晕。Gadget4-tt 仅用于无碰撞模拟。SIDM 工作流复用基准 IC，无需运行 Gadget4，也无需开发中的 Gadget4 SIDM 模块。

## 在 gravity 或其他 Linux 服务器准备环境

在计算节点和登录节点都能访问的工作盘上选择不含空格的路径。建议先为一个基准模型预留约 50 GB 快照空间，高分辨率每个约 435 GB，另计 IC、重启文件和 HBT 产物。先加载本机编译器、MPI、串行 HDF5、zlib、GSL 和 Python。编译和运行时使用匹配的 MPI 及动态库。

~~~bash
git clone https://github.com/fhtouma/TidalTrack-Workflow.git
git clone https://github.com/fhtouma/Gadget4-tt.git
git clone https://github.com/fhtouma/HBTplus_tt.git
make -C Gadget4-tt -j4 PYTHON=python3
make -C HBTplus_tt -j4 HBT
cd TidalTrack-Workflow
ln -s ../../Gadget4-tt/Gadget4 tt/Gadget4
ln -s ../../Gadget4-tt/Gadget4 tt_highres/Gadget4
export TT_HBT="$(cd ../HBTplus_tt && pwd)/HBT"
export MPLBACKEND=Agg
python3 check.py
~~~

本地验证的源码版本为 [Gadget4-tt 347bffe](https://github.com/fhtouma/Gadget4-tt/commit/347bffe5433b9f44ce7f5e545b53080af8fbe732) 和 [HBTplus_tt 698b62f](https://github.com/fhtouma/HBTplus_tt/commit/698b62f12f3e8c18768487a15f7bafb8fc4042e6)。如果系统没有 Debian 风格的头文件目录，请按各仓库说明设置库路径。已有 AGAMA 环境时，可激活后直接进行检查。新建环境可用以下命令。

~~~bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install setuptools wheel -r requirements.txt
python -m pip install --no-build-isolation 'git+https://github.com/GalacticDynamics-Oxford/Agama.git@1a0c519f3d89c621f04c2e4502183e22dc7e441a'
python check.py --require tt
python tt/step2_build_sims.py --list Sim_0020
python tt_highres/build_highres.py --list Sim_0353
python tt_SIDM/run_sidm.py --status
~~~

检查命令不生成 IC，也不提交任务。依赖检查只检查 Python 导入和可执行文件位置。首次运行前另行核对 MPI、可用存储和调度系统。三个目录保持同级。HBT 默认查找同级仓库中的可执行文件，也可以用 TT_HBT 指定绝对路径。TT_RANKS 默认 64，按资源分配设置，生成脚本前就要设好。

## 先构建一组基准模型

~~~bash
cd tt
export TT_RANKS=64
python step2_build_sims.py Sim_0020
python ic_audit_20261027/audit_ics.py --sims Sim_0020
~~~

[sim_registry.csv](tt/sim_registry.csv) 已包含全部参数，状态统一为 Pending。step1_make_registry.py 可重新生成此表，会覆盖状态。orbit_ecc 列定义为 R_apo / R_peri。每个目录的 param.txt、tt.conf 和 params.json 在生成 IC 时写入，包含本机路径。请在最终位置生成。若移动运行目录，请同步检查配置。

step2_build_sims.py 不带 ID 会构建全部 480 项。它跳过已有目录，并为本次新建的目录写入 run_script.sh。若已有目录不完整，请先检查失败原因。按批次复用历史筛选顺序时，可先运行下面的预览。

~~~bash
python step2_build_sims.py --list $(cat batches/run_filtered_step1.txt)
~~~

## 积分与分析

取得足够的计算资源后，在 tt 目录运行。以下示例仅针对上一步新建的 Sim_0020。检查 run_script.sh 中的任务范围后再执行。使用 Slurm 的站点也可改用下方的单任务脚本。

~~~bash
bash run_script.sh
test -s Sim_0020/snapshots/snap_1000.hdf5 &&
  (cd Sim_0020 && OMP_NUM_THREADS=1 "$TT_HBT" tt.conf) &&
  python extract_subhalo_properties.py Sim_0020
~~~

Slurm 用户可以从 tt 目录执行 `sbatch --partition=YOUR_PARTITION --ntasks=64 run_one.slurm Sim_0020`，按站点要求补充账号、内存和时限。这个示例串行完成积分、HBT 与提取，要求当前环境支持在作业内使用 mpirun。不要对同一目录重复启动两个任务。

每组通常输出 000 至 1000 共 1001 帧。Gadget 实际输出时间受时间步量化影响，跨程序比较请读取 Header/Time。提取结果写入 subhalo_properties.hdf5，分为 Computed、HBT 和 Mock 三组，包含结构、束缚质量、半光半径、视向速度弥散及质量估计等。检查提取脚本末行的成功帧数。

- run_hbt_batch.py --start 20 --end 20 --jobs 1 处理指定编号范围，使用前确认快照完整。run_batch_extract.py --dry-run 预览待提取项目，去掉 --dry-run 后执行。
- generate_slurm_jobs.py 和 generate_slurm_chain.py 生成筛选后的作业脚本。分区由 TT_PARTITION 控制。update_and_submit.py --submit 会修改本地状态并提交待运行作业。batches 保存原批次编号和顺序，不保存旧机器的作业 ID 或执行路径。
- [高分辨率](tt_highres) 和 [GIZMO SIDM](tt_SIDM) 有单独的编排器。两者保留各自的历史设置。高分辨率和基准的 IC_generate.py 是不同版本。重新采样未固定随机状态，不能保证复现原有粒子序列。
- [IC 检查](tt/ic_audit_20261027) 包含历史版本和回归测试。regenerate_n05_sims.py 及历史修复程序涉及清理旧结果，首次部署不需要运行这些程序。

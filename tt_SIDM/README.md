# 使用 GIZMO 运行 SIDM 扩展

Sim_0020、Sim_0040、Sim_0041 和 Sim_0281 各有两种模型。SIDM10 的截面为 10 cm²/g，速度标度为 0。SIDMv 的截面参数为 100 cm²/g，速度标度为 60 km/s。详见 [任务表](sim_registry_sidm.csv)。

## 准备 GIZMO

本目录的 [补丁](gizmo-tt.patch) 适配 GIZMO 公开源码的指定提交。它加入参数化静态 NFW 外场、快照子粒子编号开关、初始条件读取调整和 TT-gcc 构建配置。保留上游版权、GPL 及引用要求，参见 [GIZMO 原项目](https://github.com/pfhopkins/gizmo-public)。此处 DM_SIDM=2 是 GIZMO 对 PartType1 的编译开关。无需 Gadget4 的 SIDM 代码。

从 TidalTrack-Workflow 根目录执行。按主机情况调整补丁添加的 TT-gcc 库路径，需要 MPI C、C++ 和 Fortran 编译器、Perl、GSL、HDF5 和 zlib。

~~~bash
git clone https://github.com/fhtouma/gizmo.git ../gizmo-tt
git -C ../gizmo-tt checkout --detach 6087b5c2210a4536bef0c636f7a9fd1e09e5cf61
git -C ../gizmo-tt apply --check "$PWD/tt_SIDM/gizmo-tt.patch"
git -C ../gizmo-tt apply "$PWD/tt_SIDM/gizmo-tt.patch"
cp tt_SIDM/GIZMO_Config.sh ../gizmo-tt/Config.sh
make -C ../gizmo-tt -j4
diff -u tt_SIDM/GIZMO_config.h ../gizmo-tt/GIZMO_config.h
ln -s ../../gizmo-tt/GIZMO tt_SIDM/GIZMO
python check.py --require tt_SIDM
~~~

## 构建与分析

在基准组目录生成父模型的 IC 即可。构建器校验父模型参数，逐字节复制 IC，比较 SHA-256，将软化长度同步到 GIZMO 和 HBT 并记录程序哈希。显式输出表包含从 0 到 20 的 1001 个时间点。请使用构建后的配置，根目录参数文件只作模板。

~~~bash
python tt/step2_build_sims.py Sim_0020
cd tt_SIDM
python build_sidm.py Sim_0020
python build_sidm.py Sim_0020 --verify-only
python run_sidm.py --status
python run_sidm.py Sim_0020 --dry-run
~~~

获得资源后执行 `python run_sidm.py Sim_0020`，也可以只选 Sim_0020_SIDMv。省略 ID 会选择全部 8 项。每次串行运行一项 GIZMO，完成后在后台运行 HBT 和提取。可用 TT_GIZMO_MPI 指定匹配的 mpirun 路径。TT_RANKS 默认为 64，重启时须与原任务一致。编排器检查完整的重启文件集和末帧时间，使用 logs/orchestrator.lock 防止重复启动。对缺少完整重启文件的部分输出会停止执行。

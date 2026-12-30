# 高分辨率收敛测试

保留原始 16 个同编号模型和本目录独立版本的 IC_generate.py。R200 内目标粒子数为 10⁷。DM Class0、星粒子 Class3 和 HBT 均采用 0.003 × r₋₂ × (N / 10⁶)⁻¹ᐟ³ 的软化长度。单次 CPU 时间上限为 604800 秒。请为每个模型预留约 435 GB 快照空间和额外的后处理空间。

先按[根目录说明](../README.md)编译并链接 Gadget4 和 HBT。在本目录执行以下命令。

~~~bash
python ../check.py --require tt_highres
python build_highres.py --list
python build_highres.py Sim_0353
python run_highres.py --dry-run Sim_0353
~~~

分配计算资源后执行 `python run_highres.py Sim_0353`。不带 ID 时，构建器选择全部 16 个模型并跳过已有目录，运行器选择已构建的模型。可用 `--tag cusp` 筛选构建任务，或用 `--order pivot,cusp,core,reff,nsersic,Nstar` 设置运行优先级。

默认同时运行一个 Gadget4 任务，每项使用 TT_RANKS 个 MPI 进程，默认 64。上一项的单线程 HBT 与提取过程会和下一项积分重叠。完成标志依次为 snapshots/snap_1000.hdf5、subcat/SubSnap_1000.hdf5 和 subhalo_properties.hdf5。续跑前检查重启文件和 MPI 进程数是否匹配。watch_pivot_then_rest.sh 是可选批量脚本，等待基准点完成后会同时启动两项积分。

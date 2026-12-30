# IC 检查与回归测试

在 tt 目录运行，使用标准等粒子质量、单 Sérsic 恒星分量模型。检查读取本地生成的 ics.hdf5、particles_raw.npy 和 params.json。

~~~bash
python ic_audit_20261027/audit_ics.py --sims Sim_0020
python ic_audit_20261027/plot_density_review.py
python -m unittest discover -s ic_audit_20261027
~~~

省略 --sims 会遍历已生成的四位编号目录。先检查粒子质量、编号、头部计数与 Sérsic 外尾，再对候选绘图。报告以解析恒星质量的 99.99% 包围半径为边界。诊断结果写在这个目录内，未纳入 Git。

IC_generate_before.py 和 sources 中的版本用于历史对照。新任务使用上级目录的 IC_generate.py。pipeline.py、rerun_selected.py、status.py 和 submit.py 记录历史修复流程。它们依赖特定旧数据的计划文件、哈希、时间戳和作业脚本，部分操作会替换目录并清理旧数据。仓库没有这些运行状态文件。请勿把历史修复流程当作新模拟的启动入口。

#!/usr/bin/env python3
"""
1. 检查每个 Sim 的 snapshots/snap_1000.hdf5，将跑完的 status 更新为 Completed
2. 为所有仍处于 Pending 且 slurm_jobs/ 里还没有脚本的 sim 生成新的 job 脚本
3. 生成 submit_chain_new.sh（全部用 --dependency=afterany）并提交
"""

import os
import sys
import stat
import subprocess
import pandas as pd

# --- 配置 ---
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
CSV_PATH        = os.path.join(BASE_DIR, "sim_registry.csv")
GADGET_EXEC     = os.path.join(BASE_DIR, "Gadget4")
PARTITION = os.environ.get("TT_PARTITION", "compute")
NTASKS = int(os.environ.get("TT_RANKS", "64"))
SLURM_DIR       = os.path.join(BASE_DIR, "slurm_jobs")
SUBMIT_SCRIPT   = os.path.join(BASE_DIR, "submit_chain_new.sh")

if __name__ != "__main__":
    raise ImportError("Run update_and_submit.py as a script")
if sys.argv[1:] != ["--submit"]:
    raise SystemExit("Use --submit to update the registry and submit built runs to Slurm.")

# ── 步骤 1：更新 sim_registry.csv ────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
id_col = df.columns[0]

completed = 0
for idx, row in df.iterrows():
    sim_id = str(row[id_col]).strip()
    snap = os.path.join(BASE_DIR, sim_id, "snapshots", "snap_1000.hdf5")
    if os.path.exists(snap) and row["status"] == "Pending":
        df.at[idx, "status"] = "Completed"
        completed += 1

df.to_csv(CSV_PATH, index=False)
print(f"[步骤1] 共将 {completed} 个 Pending → Completed，CSV 已更新。")

# ── 步骤 2：找出仍需生成脚本的 Pending sims ──────────────────────────────────
os.makedirs(SLURM_DIR, exist_ok=True)
existing_scripts = set(os.listdir(SLURM_DIR))
pending_sims = df[df["status"] == "Pending"]
print(f"[步骤2] 剩余 Pending: {len(pending_sims)} 个")

os.makedirs(SLURM_DIR, exist_ok=True)
new_scripts = []  # (script_path, sim_id)

for _, row in pending_sims.iterrows():
    sim_id   = str(row[id_col]).strip()
    script_name = f"job_{sim_id}.sh"

    if not os.path.isfile(os.path.join(BASE_DIR, sim_id, "ics.hdf5")):
        continue
    if script_name in existing_scripts:
        print(f"  [跳过] {sim_id} 脚本已存在（已提交过）")
        continue

    s001  = row["s_001"]
    fstar = row["f_star"]
    run_dir = os.path.join(BASE_DIR, sim_id)
    script_path = os.path.join(SLURM_DIR, script_name)

    with open(script_path, "w") as f:
        f.write(f"""#!/bin/bash
#SBATCH --job-name={sim_id}
#SBATCH --partition={PARTITION}
#SBATCH --ntasks={NTASKS}
#SBATCH --nodes=1
#SBATCH --output={run_dir}/slurm_%j.out
#SBATCH --error={run_dir}/slurm_%j.err

set -euo pipefail

echo "================ Starting {sim_id} (s_001={s001}, f_star={fstar}) ================"
cd {run_dir}
mpirun -np {NTASKS} {GADGET_EXEC} param.txt
echo "Finished {sim_id}"
""")
    os.chmod(script_path, os.stat(script_path).st_mode | stat.S_IEXEC)
    new_scripts.append((script_path, sim_id))

print(f"[步骤2] 新生成脚本 {len(new_scripts)} 个。")

if not new_scripts:
    print("[完成] 没有需要新提交的任务。")
    exit(0)

# ── 步骤 3：生成链式提交脚本（全部 afterany）────────────────────────────────
with open(SUBMIT_SCRIPT, "w") as f:
    f.write("#!/bin/bash\n")
    f.write(f"# 链式串行提交 {len(new_scripts)} 个新作业（--dependency=afterany）\n\n")

    first_path, first_id = new_scripts[0]
    f.write(f"# --- 第 1/{len(new_scripts)} 个 ---\n")
    f.write(f'JOBID=$(sbatch --parsable {first_path})\n')
    f.write(f'echo "Submitted {first_id} -> JobID=$JOBID"\n\n')

    for i, (script_path, sim_id) in enumerate(new_scripts[1:], start=2):
        f.write(f"# --- 第 {i}/{len(new_scripts)} 个 ---\n")
        f.write(f'JOBID=$(sbatch --parsable --dependency=afterany:$JOBID {script_path})\n')
        f.write(f'echo "Submitted {sim_id} -> JobID=$JOBID (depends on previous)"\n\n')

os.chmod(SUBMIT_SCRIPT, os.stat(SUBMIT_SCRIPT).st_mode | stat.S_IEXEC)
print(f"[步骤3] 链式提交脚本已生成：{SUBMIT_SCRIPT}")

# ── 步骤 4：提交 ─────────────────────────────────────────────────────────────
print(f"\n[步骤4] 开始提交 {len(new_scripts)} 个任务...")
result = subprocess.run([SUBMIT_SCRIPT], capture_output=True, text=True, cwd=BASE_DIR)
print(result.stdout)
if result.returncode != 0:
    print("[错误] 提交失败：")
    print(result.stderr)
else:
    print("[完成] 全部任务已提交，用 squeue -u $USER 查看队列。")

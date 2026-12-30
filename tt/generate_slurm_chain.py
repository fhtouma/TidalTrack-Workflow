import os
import stat
import numpy as np
import pandas as pd

# --- 配置 ---
CSV_PATH        = "sim_registry.csv"
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
GADGET_EXEC     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Gadget4")

PARTITION = os.environ.get("TT_PARTITION", "compute")
NTASKS = int(os.environ.get("TT_RANKS", "64"))
SLURM_DIR       = "slurm_jobs"
SUBMIT_SCRIPT   = "submit_chain.sh"

TARGET_RE_RVIR  = 0.04
TARGET_NSERSIC  = 0.5


def main():
    df = pd.read_csv(CSV_PATH)
    id_col = 'ID' if 'ID' in df.columns else df.columns[0]

    mask = np.isclose(df['Re_Rvir'], TARGET_RE_RVIR) & np.isclose(df['n_sersic'], TARGET_NSERSIC)
    sel = df[mask]
    print(f"匹配 Re_Rvir={TARGET_RE_RVIR}, n_sersic={TARGET_NSERSIC}: {len(sel)} 个模拟")

    if len(sel) == 0:
        print("无匹配项，退出。")
        return

    os.makedirs(SLURM_DIR, exist_ok=True)

    job_scripts = []

    for _, row in sel.iterrows():
        sim_id   = str(row[id_col]).strip()
        s001     = row['s_001']
        fstar    = row['f_star']
        run_dir  = os.path.join(BASE_DIR, sim_id)

        script_name = f"{SLURM_DIR}/job_{sim_id}.sh"
        job_scripts.append((script_name, sim_id))

        with open(script_name, 'w') as f:
            f.write(f"""#!/bin/bash
#SBATCH --job-name={sim_id}
#SBATCH --partition={PARTITION}
#SBATCH --ntasks={NTASKS}
#SBATCH --nodes=1
#SBATCH --output={run_dir}/slurm_%j.out
#SBATCH --error={run_dir}/slurm_%j.err

set -euo pipefail

echo "================ Starting {sim_id} (s_0.01={s001}, f_star={fstar}) ================"
cd {run_dir}
mpirun -np {NTASKS} {GADGET_EXEC} param.txt
echo "Finished {sim_id}"
""")
        os.chmod(script_name, os.stat(script_name).st_mode | stat.S_IEXEC)

    # --- 生成链式提交脚本 ---
    with open(SUBMIT_SCRIPT, 'w') as f:
        f.write("#!/bin/bash\n")
        f.write(f"# 链式串行提交 {len(job_scripts)} 个作业\n")
        f.write("# 每个作业等前一个成功(afterok)后才开始运行\n\n")

        # 第一个无依赖
        first_script, first_id = job_scripts[0]
        f.write(f"# --- 第 1/{len(job_scripts)} 个 ---\n")
        f.write(f'JOBID=$(sbatch --parsable {first_script})\n')
        f.write(f'echo "Submitted {first_id} -> JobID=$JOBID"\n\n')

        # 后续每个依赖前一个
        for i, (script, sim_id) in enumerate(job_scripts[1:], start=2):
            f.write(f"# --- 第 {i}/{len(job_scripts)} 个 ---\n")
            f.write(f'JOBID=$(sbatch --parsable --dependency=afterok:$JOBID {script})\n')
            f.write(f'echo "Submitted {sim_id} -> JobID=$JOBID (depends on previous)"\n\n')

    os.chmod(SUBMIT_SCRIPT, os.stat(SUBMIT_SCRIPT).st_mode | stat.S_IEXEC)

    print(f"\n已生成 {len(job_scripts)} 个作业脚本 -> {SLURM_DIR}/")
    print(f"链式提交: ./{SUBMIT_SCRIPT}")
    print("提交后用 squeue -u $USER 查看队列状态")


if __name__ == "__main__":
    main()

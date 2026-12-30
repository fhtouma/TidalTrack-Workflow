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
SLURM_DIR       = "slurm_jobs"          # 存放单个 job 脚本
SUBMIT_SCRIPT   = "submit_all.sh"       # 一键提交脚本

# 过滤条件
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
        job_scripts.append(script_name)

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

    # 生成一键提交脚本
    with open(SUBMIT_SCRIPT, 'w') as f:
        f.write("#!/bin/bash\n")
        f.write(f"# 一键提交 {len(job_scripts)} 个 SLURM 作业\n\n")
        for s in job_scripts:
            f.write(f"sbatch {s}\n")
    os.chmod(SUBMIT_SCRIPT, os.stat(SUBMIT_SCRIPT).st_mode | stat.S_IEXEC)

    print(f"\n已生成 {len(job_scripts)} 个作业脚本 -> {SLURM_DIR}/")
    print(f"一键提交: ./{SUBMIT_SCRIPT}")


if __name__ == "__main__":
    main()

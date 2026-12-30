import os
import argparse
from shlex import quote
import pandas as pd
import stat

# --- 关键：导入封装好的 SubhaloFactory 类 ---
# 确保 IC_generate.py 在同一目录下
from IC_generate import SubhaloFactory

BASE_OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
GADGET_EXEC = os.path.join(BASE_OUTPUT_DIR, "Gadget4")
RANKS = int(os.environ.get("TT_RANKS", "64"))

# Host Halo 参数 (如果 CSV 里没有，这里给默认值)
HOST_M200 = 100.0 # 1e12 Msun
HOST_C = 10.0

def update_gadget_param(template_path, output_path, softening_length, output_dir_name="snapshots"):
    """
    读取 param.txt 模板，修改软化长度，并写入新文件
    """
    with open(template_path, 'r') as f:
        lines = f.readlines()
    
    with open(output_path, 'w') as f:
        for line in lines:
            # 修改 OutputDir
            if line.strip().startswith("OutputDir"):
                f.write(f"OutputDir           {output_dir_name}\n")
            # 修改软化长度 (Class 0, 3)
            elif "SofteningComovingClass0" in line:
                f.write(f"SofteningComovingClass0     {softening_length:.6f}\n")
            elif "SofteningComovingClass3" in line:
                f.write(f"SofteningComovingClass3     {softening_length:.6f}\n")
            elif "SofteningMaxPhysClass0" in line:
                f.write(f"SofteningMaxPhysClass0      {softening_length:.6f}\n")
            elif "SofteningMaxPhysClass3" in line:
                f.write(f"SofteningMaxPhysClass3      {softening_length:.6f}\n")
            else:
                f.write(line)

def update_hbt_conf(template_path, output_path, run_dir_abs, softening_length):
    """
    读取 tt.conf 模板，修改路径和软化长度
    """
    # HBT 需要绝对路径以防万一
    snapshot_path = os.path.join(run_dir_abs, "snapshots")
    subhalo_path = os.path.join(run_dir_abs, "subcat")
    
    with open(template_path, 'r') as f:
        lines = f.readlines()
        
    with open(output_path, 'w') as f:
        for line in lines:
            if line.strip().startswith("SnapshotPath"):
                f.write(f"SnapshotPath  {snapshot_path}\n")
            elif line.strip().startswith("SubhaloPath"):
                f.write(f"SubhaloPath   {subhalo_path}\n")
            elif line.strip().startswith("HaloPath"):
                # 如果是孤立 Subhalo 模拟，HaloPath 通常设为 dummy 或者和 SubhaloPath 一样
                f.write(f"HaloPath      {subhalo_path}\n")
            elif line.strip().startswith("SofteningHalo"):
                f.write(f"SofteningHalo {softening_length:.6f}\n")
            else:
                f.write(line)

def main():
    parser = argparse.ArgumentParser(description="Build ICs and configs for selected fiducial runs.")
    parser.add_argument("ids", nargs="*", help="Sim_XXXX IDs (default: all)")
    parser.add_argument("--list", action="store_true", help="Preview only")
    args = parser.parse_args()
    os.chdir(BASE_OUTPUT_DIR)
    df = pd.read_csv("sim_registry.csv")
    if args.ids:
        missing = set(args.ids) - set(df.ID)
        if missing:
            parser.error(f"Unknown IDs: {sorted(missing)}")
        df = df[df.ID.isin(args.ids)]
    if args.list:
        print(df.to_string(index=False))
        return
    df = df[~df.ID.map(os.path.exists)].reset_index(drop=True)
    if df.empty:
        print("No new run directories to build. Existing run_script.sh left unchanged.")
        return
    failed = []
    run_script_path = "run_script.sh"
    with open(run_script_path, 'w') as f_run:
        f_run.write("#!/bin/bash\nset -euo pipefail\n")

    print(f"Found {len(df)} simulations to process.")

    for index, row in df.iterrows():
        # 获取 ID (假设第一列是 ID)
        sim_id = str(row['ID']).strip()
        status = row.get('status', 'Pending').strip()
        
        # 可选：只处理 Pending 的任务
        # if status != 'Pending': continue

        print(f"\n[{index+1}/{len(df)}] Processing {sim_id}...")

        # --- A. 准备 IC 参数 ---
        # 注意: IC_realized_new 里的 M200 单位是 10^10 Msun
        # CSV 里的 logM 是 log10(Msun)
        # 比如 logM=10.0 -> 10^10 Msun -> M_code = 1.0
        # 比如 logM=9.0  -> 10^9 Msun  -> M_code = 0.1
        M_code = 10**(row['logM'] - 10.0)
        
        # 设置基准分辨率: R200以内的目标粒子数
        N_target = int(1e6) 
        
        sim_params = {
            'M200': M_code,
            'c2': row['c_2'],
            's_001': row['s_001'],
            'outer_slope': 3.5,
            'f_star': row['f_star'],
            'Re_Rvir': row['Re_Rvir'],
            'n_sersic': row['n_sersic'],
            
            # --- 新增: 传入基准粒子数，代替原来的 N_dm 和 N_star ---
            'N_target_M200': N_target, 
            
            'Host_M200': HOST_M200,
            'Host_c': HOST_C,
            'R_apo': row['R_apo'],
            'R_peri': row['R_peri'],
            'redshift': row['redshift']
        }
         
        run_dir = os.path.join(BASE_OUTPUT_DIR, sim_id)
        run_dir_abs = os.path.abspath(run_dir)
        if os.path.exists(run_dir): continue
        # --- B. 调用 Factory 生成 IC ---
        try:
            # 1. 初始化
            factory = SubhaloFactory(run_dir, sim_params)
            
            # 2. 采样并存为 npy (包含速度修正)
            dm_data, star_data = factory.generate_particles()
            
            # 3. 画 Profile 检查图
            factory.check_profile(dm_data, star_data)
            
            # 4. 生成 Gadget HDF5 IC (包含轨道速度和位置偏移)
            factory.create_gadget_ic(dm_data, star_data)
            
            # --- C. 计算 Softening Length ---
            # r_minus_2 在 _create_dm_potential_anchored 中被计算并存储
            if factory.r_minus_2 is None:
                # 理论上不应该发生，除非 potential 创建失败
                print("  Warning: r_minus_2 is None. Using fallback Rvir/c2.")
                r_minus_2 = factory.r200 / row['c_2']
            else:
                r_minus_2 = factory.r_minus_2
            
            softening = 0.003 * r_minus_2
            print(f"  Calculated Softening: {softening:.6f} kpc (r_-2 = {r_minus_2:.3f})")
            
            # --- D. 生成配置文件 ---
            # 创建输出目录
            os.makedirs(os.path.join(run_dir, "snapshots"), exist_ok=True)
            os.makedirs(os.path.join(run_dir, "subcat"), exist_ok=True)
            
            # 更新 param.txt
            update_gadget_param("param.txt", os.path.join(run_dir, "param.txt"), softening)
            
            # 更新 tt.conf
            update_hbt_conf("tt.conf", os.path.join(run_dir, "tt.conf"), run_dir_abs, softening)
            
            # Run only newly built simulations. Post-processing is separate.
            with open(run_script_path, 'a') as f_run:
                f_run.write(f"cd {quote(run_dir_abs)}\n")
                f_run.write(f"mpirun -np {RANKS} {quote(GADGET_EXEC)} param.txt > gadget.log 2>&1\n")
        except Exception as e:
            failed.append(sim_id)
            print(f"  Error processing {sim_id}: {e}")

    st = os.stat(run_script_path)
    os.chmod(run_script_path, st.st_mode | stat.S_IEXEC)
    if failed:
        raise SystemExit(f"Check incomplete directories before retrying: {failed}")
    print(f"Generated {run_script_path} for {len(df)} new runs.")

if __name__ == "__main__":
    main()

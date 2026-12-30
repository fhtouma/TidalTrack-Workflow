import pandas as pd
import numpy as np
import os
import stat

# --- 配置区域 ---
CSV_PATH = "sim_registry.csv"
OUTPUT_SCRIPT = "run_filtered.sh"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # 根据你的实际目录修改
GADGET_EXEC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Gadget4") # Gadget执行文件路径
NP_CORES = int(os.environ.get("TT_RANKS", "64"))  # MPI 核心数

def generate_filtered_script():
    # 1. 读取 CSV 文件
    if not os.path.exists(CSV_PATH):
        print(f"Error: {CSV_PATH} not found.")
        return
        
    df = pd.read_csv(CSV_PATH)
    
    # 获取第一列的列名 (通常是 'ID' 或者类似 'Sim_0000')
    id_col = df.columns[0]
    
    # 2. 提取数字 ID 以便进行的判断
    df['num_id'] = df[id_col].astype(str).str.extract(r'(\d+)').astype(int)
    
    # 3. 基础条件过滤: ID >= 96 且 orbit_ecc == 1
    # 注意: CSV 读取的浮点数最好用 np.isclose，但对于 1 这种整数用 == 通常没问题
    #mask_base = (df['num_id'] >= 96) & (np.isclose(df['orbit_ecc'], 1.0))
    
    # 4. 组合条件过滤 (s_001 和 R_peri 的组合)
    # 使用 np.isclose 避免浮点数精度问题 (比如 0.600000000001 != 0.6)
    #m1 = df['f_star'].isin([0.001])
    m1 = np.isclose(df['s_001'], 1.0) & df['f_star'].isin([0.01, 0.05])  #& df['R_peri'].isin([50.0, 100.0])
    #m2 = np.isclose(df['s_001'], 1.0) & df['R_peri'].isin([50.0, 100.0])
    m3 = np.isclose(df['s_001'], 1.4) & df['f_star'].isin([0.01, 0.05])  #df['R_peri'].isin([20.0, 50.0])
    #m4 = np.isclose(df['s_001'], 1.4) & np.isclose(df['R_peri'], 20.0)
    #m5 = np.isclose(df['s_001'], 1.8) & df['f_star'].isin([0.01, 0.05])  #& np.isclose(df['R_peri'], 20.0)
    
    mask_combo =  m1 | m3 #| m5   #m1 | m2 | m3 | m4 | m5

    # 5. 得到最终的 DataFrame
    final_df = df[mask_combo] #df[mask_base & mask_combo]
    
    print(f"Total simulations matched: {len(final_df)}")
    if len(final_df) == 0:
        print("No simulations matched your criteria. Script not generated.")
        return

    # 6. 生成 Bash 脚本
    print(f"Generating {OUTPUT_SCRIPT} ...")
    with open(OUTPUT_SCRIPT, 'w') as f:
        f.write("#!/bin/bash\n")
        f.write("# Auto-generated filtered execution script\n\n")
        
        f.write("set -euo pipefail\n")
        for index, row in final_df.iterrows():
            sim_id = row[id_col]
            s001_val = row['s_001']
            fstar_val = row['f_star']
            
            # 在注释里打印一下参数，方便你跑的时候确认没选错
            f.write(f"echo \"================ Starting {sim_id} (s_0.01={s001_val}, f_star={fstar_val}) ================\"\n")
            f.write(f"cd {BASE_DIR}/{sim_id}\n")
            f.write(f"nohup mpirun -np {NP_CORES} {GADGET_EXEC} param.txt > gadget.log 2>&1 &\n")
            f.write("GADGET_PID=$!\n")
            f.write("wait $GADGET_PID\n")
            f.write(f"echo \"Finished {sim_id}\"\n\n")

    # 7. 赋予执行权限
    st = os.stat(OUTPUT_SCRIPT)
    os.chmod(OUTPUT_SCRIPT, st.st_mode | stat.S_IEXEC)
    
    print(f"Done! Run ./{OUTPUT_SCRIPT} to start your simulations.")

if __name__ == "__main__":
    generate_filtered_script()

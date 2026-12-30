import pandas as pd
import itertools
import numpy as np

# --- 1. 定义扫描的参数空间 ---
logM_list = [10.0]
c2_list = [5.0, 10.0]
s001_list = [0.6, 1.0, 1.2, 1.4, 1.8]
f_star_list = [0.001, 0.01, 0.05]
Re_Rvir_list = [0.01, 0.02, 0.04, 0.1]
n_sersic_list = [0.5, 1.0, 2.5, 4.0]

# 宇宙学参数 (固定)
redshift = 0.0

# --- 2. 轨道映射字典 ---
# 键为 (s_001, c2)，值为 (R_peri, R_apo)
orbit_map = {
    (0.6, 5.0):  (50.0, 100.0),
    (0.6, 10.0): (35.0,  100.0),
    (1.0, 5.0):  (50.0, 100.0),
    (1.0, 10.0): (20.0,  100.0),
    (1.2, 5.0):  (35.0,  100.0),
    (1.2, 10.0): (10.0,  100.0),
    (1.4, 5.0):  (10.0,  100.0),
    (1.4, 10.0): (5.0,  100.0),
    (1.8, 5.0):  (5.0,  100.0),
    (1.8, 10.0): (5.0,  100.0)
}

def get_orbit(s001, c2):
    # 使用 round 避免浮点数精度匹配问题
    key = (round(s001, 2), round(c2, 1))
    if key in orbit_map:
        return orbit_map[key]
    else:
        raise ValueError(f"Undefined orbit for s001={s001}, c2={c2}")

# --- 3. 生成所有组合 ---
data = []
sim_index = 0

# 使用 itertools.product 遍历所有参数组合
for logM, c2, s001, f_star, Re_Rvir, n_sersic in itertools.product(
    logM_list, c2_list, s001_list, f_star_list, Re_Rvir_list, n_sersic_list):
    
    # 获取对应的轨道
    r_peri, r_apo = get_orbit(s001, c2)
    
    # 计算偏心率 e = (rapo - rperi) / (rapo + rperi)
    #orbit_ecc = (r_apo - r_peri) / (r_apo + r_peri) if (r_apo + r_peri) > 0 else 0.0
    #e = rapo / rperi
    orbit_ecc = r_apo / r_peri

    # 构造一行数据
    row = {
        'ID': f"Sim_{sim_index:04d}",
        'logM': logM,
        'c_2': c2,
        's_001': s001,
        'f_star': f_star,
        'Re_Rvir': Re_Rvir,
        'n_sersic': n_sersic,
        'R_peri': r_peri,
        'R_apo': r_apo,
        'orbit_ecc': round(orbit_ecc, 4),
        'redshift': redshift,
        'status': 'Pending'
    }
    
    data.append(row)
    sim_index += 1

# --- 4. 保存为 CSV ---
df = pd.DataFrame(data)
output_file = "sim_registry.csv"
df.to_csv(output_file, index=False)

print(f"Successfully generated {len(df)} simulation setups.")
print(f"Saved to {output_file}.")

# 打印一下前几个数据供检查
print("\nPreview:")
print(df.head())

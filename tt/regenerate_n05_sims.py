import os
import json
import shutil
import numpy as np
import pandas as pd

# --- 复用封装好的 SubhaloFactory（确保 IC_generate.py 在同一目录或 PYTHONPATH 中）---
from IC_generate import SubhaloFactory

# ------------------------- 配置区域 -------------------------
REGISTRY_FILE   = "sim_registry.csv"
BASE_OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# 目标参数组合（用 np.isclose 做浮点比较）
TARGET_RE_RVIR  = 0.04
TARGET_NSERSIC  = 0.5

ASK_CONFIRM     = True   # 因为有删除文件夹的操作，默认先让你确认一次
RECREATE_DIRS   = True   # 删除后重建空的 snapshots/ 和 subcat/，方便后续重跑 Gadget/HBT
# -----------------------------------------------------------


def backup_file(run_dir, orig_name, bak_name):
    """把 orig_name 重命名为 bak_name。若备份已存在，则保留原始备份、不覆盖。"""
    src = os.path.join(run_dir, orig_name)
    dst = os.path.join(run_dir, bak_name)
    if not os.path.exists(src):
        print(f"    [skip] {orig_name} 不存在，跳过备份")
        return
    if os.path.exists(dst):
        # 防止脚本被重复运行时，用新生成的(已修复)文件覆盖掉最初的原始备份
        print(f"    [keep] {bak_name} 已存在，保留原始备份；{orig_name} 将被重新生成覆盖")
        return
    shutil.move(src, dst)
    print(f"    [bak ] {orig_name} -> {bak_name}")


def remove_dir(run_dir, name):
    """删除指定子目录。"""
    p = os.path.join(run_dir, name)
    if os.path.isdir(p):
        shutil.rmtree(p)
        print(f"    [rm  ] 删除目录 {name}/")
    else:
        print(f"    [skip] {name}/ 不存在")


def main():
    if not os.path.exists(REGISTRY_FILE):
        print(f"Error: {REGISTRY_FILE} not found.")
        return

    df = pd.read_csv(REGISTRY_FILE)
    id_col = 'ID' if 'ID' in df.columns else df.columns[0]

    # --- 1. 过滤 Re_Rvir=0.04 且 n_sersic=0.5 的组合 ---
    mask = np.isclose(df['Re_Rvir'], TARGET_RE_RVIR) & np.isclose(df['n_sersic'], TARGET_NSERSIC)
    sel = df[mask]

    print(f"匹配 Re_Rvir={TARGET_RE_RVIR}, n_sersic={TARGET_NSERSIC} 的模拟共 {len(sel)} 个：")
    for _, row in sel.iterrows():
        print(f"  - {str(row[id_col]).strip()} "
              f"(f_star={row['f_star']}, s_001={row['s_001']}, R_peri={row.get('R_peri', 'NA')})")

    if len(sel) == 0:
        print("没有匹配项，退出。")
        return

    if ASK_CONFIRM:
        ans = input("\n以上模拟将被【备份旧产物 + 删除 snapshots/subcat + 重建 IC】，继续? [y/N] ")
        if ans.strip().lower() not in ("y", "yes"):
            print("已取消。")
            return

    # --- 2. 逐个处理 ---
    for _, row in sel.iterrows():
        sim_id  = str(row[id_col]).strip()
        run_dir = os.path.join(BASE_OUTPUT_DIR, sim_id)
        print(f"\n=== {sim_id} ===")

        if not os.path.isdir(run_dir):
            print(f"    [skip] 路径不存在: {run_dir}")
            continue

        params_path = os.path.join(run_dir, "params.json")
        if not os.path.exists(params_path):
            print(f"    [skip] 缺少 params.json，无法重建 IC")
            continue

        # (a) 备份旧产物
        backup_file(run_dir, "density_check.png",  "density_check_bak.png")
        backup_file(run_dir, "particles_raw.npy",  "particles_raw_bak.npy")
        backup_file(run_dir, "ics.hdf5",           "ics_bak.hdf5")

        # (b) 删除旧的模拟输出目录
        remove_dir(run_dir, "snapshots")
        remove_dir(run_dir, "subcat")

        # (c) 读取原始参数
        with open(params_path, "r") as f:
            sim_params = json.load(f)

        # (d) 调用 IC_generate 重建初始条件
        try:
            factory = SubhaloFactory(run_dir, sim_params)
            dm_data, star_data = factory.generate_particles()
            factory.check_profile(dm_data, star_data)
            factory.create_gadget_ic(dm_data, star_data)
            print(f"    [done] {sim_id} IC 重建完成")
        except Exception as e:
            print(f"    [ERROR] {sim_id} 重建失败: {e}")
            continue

        # (e) 可选：重建空目录，使其可直接重跑 Gadget/HBT（param.txt / tt.conf 保持不变）
        if RECREATE_DIRS:
            os.makedirs(os.path.join(run_dir, "snapshots"), exist_ok=True)
            os.makedirs(os.path.join(run_dir, "subcat"),    exist_ok=True)

    print("\n全部处理完成。")


if __name__ == "__main__":
    main()

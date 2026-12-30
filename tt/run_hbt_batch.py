import os
import time
import subprocess
import argparse
from pathlib import Path

# --- 配置区域 ---
HBT_EXEC = os.environ.get("TT_HBT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../HBTplus_tt/HBT")))
BASE_OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_CONCURRENT = 30  # 同时跑多少个 HBT
CHECK_INTERVAL = 2  # 每隔几秒检查一次任务状态

def check_gadget_finished(sim_dir):
    """
    检查目录下的 gadget.log 是否包含 'end of run'
    """
    log_path = os.path.join(sim_dir, "gadget.log")
    if not os.path.exists(log_path):
        return False, "gadget.log not found"
    
    try:
        # 读取最后几行或者搜索全文 (文件不大，全文搜索即可)
        with open(log_path, 'r') as f:
            if "end of run" in f.read():
                return True, "Finished"
    except Exception as e:
        return False, str(e)
    
    return False, "Incomplete (no 'end of run' found)"

def run_hbt_for_sim(sim_dir, sim_id):
    """
    启动 HBT 进程 (非阻塞)
    相当于: export OMP_NUM_THREADS=1; nohup ./HBT tt.conf > hbt.log 2>&1 &
    """
    log_file = open(os.path.join(sim_dir, "hbt.log"), "w")
    
    # --- 修改处：设置环境变量 ---
    # 复制当前环境变量，并强制设置 OMP_NUM_THREADS 为 1
    my_env = os.environ.copy()
    my_env["OMP_NUM_THREADS"] = "1"
    
    # 使用 Popen 启动进程，cwd 指定工作目录，env 传入环境变量
    process = subprocess.Popen(
        [HBT_EXEC, "tt.conf"],
        cwd=sim_dir,
        stdout=log_file,
        stderr=log_file,
        env=my_env  # <--- 这里应用了单线程设置
    )
    return process, log_file

def main():
    parser = argparse.ArgumentParser(description="Batch run HBT for simulations.")
    parser.add_argument("--start", type=int, required=True, help="Start simulation ID (e.g., 0)")
    parser.add_argument("--end", type=int, required=True, help="End simulation ID (e.g., 10)")
    parser.add_argument("--jobs", type=int, default=MAX_CONCURRENT, help="Number of concurrent jobs")
    
    args = parser.parse_args()
    
    start_id = args.start
    end_id = args.end
    max_jobs = args.jobs
    
    print(f"=== Starting HBT Batch Processing (OMP_NUM_THREADS=1) ===")
    print(f"Range: Sim_{start_id:04d} -> Sim_{end_id:04d}")
    print(f"Max Concurrent Jobs: {max_jobs}")
    print("-------------------------------------")

    # 任务队列 (Sim_ID, Directory)
    tasks = []
    for i in range(start_id, end_id + 1):
        sim_name = f"Sim_{i:04d}"
        sim_dir = os.path.join(BASE_OUTPUT_DIR, sim_name)
        tasks.append((sim_name, sim_dir))

    active_procs = [] # 存储正在运行的进程: {'proc': process_obj, 'file': file_handle, 'name': sim_name}
    
    task_idx = 0
    total_tasks = len(tasks)

    while task_idx < total_tasks or len(active_procs) > 0:
        # 1. 检查并清理已完成的进程
        still_running = []
        for p in active_procs:
            if p['proc'].poll() is not None:
                # 进程已结束
                p['file'].close() # 关闭日志文件句柄
                return_code = p['proc'].returncode
                status = "Success" if return_code == 0 else f"Failed (Code {return_code})"
                print(f"[{time.strftime('%H:%M:%S')}] Finished: {p['name']} -> {status}")
            else:
                # 进程还在跑
                still_running.append(p)
        active_procs = still_running

        # 2. 如果还有空位，且还有任务没开始，则启动新任务
        while len(active_procs) < max_jobs and task_idx < total_tasks:
            sim_name, sim_dir = tasks[task_idx]
            task_idx += 1
            
            # --- 检查 Gadget 是否跑完 ---
            #is_done, reason = check_gadget_finished(sim_dir)
            #if not is_done:
            #    print(f"[{time.strftime('%H:%M:%S')}] Skipping: {sim_name} (Gadget: {reason})")
           #     continue # 跳过这个，尝试下一个任务
            
            # --- 启动 HBT ---
            try:
                print(f"[{time.strftime('%H:%M:%S')}] Starting: {sim_name}")
                proc, log_handle = run_hbt_for_sim(sim_dir, sim_name)
                
                active_procs.append({
                    'proc': proc,
                    'file': log_handle,
                    'name': sim_name
                })
            except Exception as e:
                print(f"Error launching {sim_name}: {e}")

        # 3. 等待一会儿再检查 (避免 CPU 空转)
        if active_procs:
            time.sleep(CHECK_INTERVAL)
        elif task_idx < total_tasks:
            # 极端情况：当前没有跑的，但还有任务（可能是刚才跳过了），稍作停顿
            time.sleep(0.1)

    print("=====================================")
    print("All tasks processed.")

if __name__ == "__main__":
    main()

"""
按 params.json 中的参数筛选 simulation run。

用法示例:
    python filter_runs.py

或在其他脚本里:
    from filter_runs import filter_runs
    df = filter_runs(f_star=0.05, n_sersic=0.5, Re_Rvir=0.04, c2=10)
    print(df[["run_id", "s_001", "path"]])
"""

import glob
import json
import os

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_all_params(base_dir: str = BASE_DIR) -> pd.DataFrame:
    """扫描 base_dir 下所有 Sim_*/params.json，返回汇总 DataFrame。"""
    rows = []
    for params_path in sorted(glob.glob(os.path.join(base_dir, "Sim_*", "params.json"))):
        run_dir = os.path.dirname(params_path)
        with open(params_path) as f:
            params = json.load(f)
        params["run_id"] = os.path.basename(run_dir)
        params["path"] = run_dir
        rows.append(params)
    return pd.DataFrame(rows)


def filter_runs(base_dir: str = BASE_DIR, tol: float = 1e-6, **criteria) -> pd.DataFrame:
    """
    按关键字参数筛选 run，例如:
        filter_runs(f_star=0.05, n_sersic=0.5, Re_Rvir=0.04, c2=10)

    参数名需与 params.json 中的字段名一致（如 f_star, n_sersic, Re_Rvir, c2, s_001 等）。
    数值比较使用 tol 容差以避免浮点误差问题。
    """
    df = load_all_params(base_dir)
    if df.empty:
        return df

    mask = pd.Series(True, index=df.index)
    for key, value in criteria.items():
        if key not in df.columns:
            raise KeyError(f"'{key}' 不是有效字段，可选字段: {list(df.columns)}")
        if isinstance(value, (list, tuple, set)):
            mask &= df[key].isin(value)
        elif isinstance(value, (int, float)):
            mask &= (df[key] - value).abs() < tol
        else:
            mask &= df[key] == value

    return df[mask].sort_values("run_id").reset_index(drop=True)


if __name__ == "__main__":
    result = filter_runs(f_star=0.05, n_sersic=0.5, Re_Rvir=0.04, c2=10)
    print(f"匹配到 {len(result)} 个 run:")
    print(result[["run_id", "s_001", "path"]].to_string(index=False))

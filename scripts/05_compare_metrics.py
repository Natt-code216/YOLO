"""
脚本编号: 05
依赖前置: 02_train_baseline.py、03_train_scale_ablation.py 已成功运行
预计执行时间: 1 分钟
GPU 显存峰值: 0
若失败，降级方案: 直接查看 results/tables/ 下的各 CSV
"""

import os
import csv
import glob

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "tables")
OUTPUT_PATH = os.path.join(RESULTS_DIR, "all_results_summary.csv")

ALL_COLS = [
    "experiment", "model",
    "params_M", "flops_G",
    "mAP50", "mAP50_95", "precision", "recall",
    "fps", "gpu_mem_MB", "train_time_min",
    "batch", "imgsz", "note",
]


def _open_csv(path):
    for enc in ("utf-8-sig", "utf-8", "gbk", "latin-1"):
        try:
            f = open(path, "r", encoding=enc, newline="")
            f.read(256)
            f.seek(0)
            return f
        except (UnicodeDecodeError, UnicodeError):
            f.close()
    return open(path, "r", encoding="latin-1", newline="")


def read_csv_to_dicts(path, experiment_tag):
    rows = []
    if not os.path.exists(path):
        print(f"  [SKIP] 文件不存在: {path}")
        return rows
    with _open_csv(path) as f:
        for row in csv.DictReader(f):
            merged = {"experiment": experiment_tag}
            merged.update(row)
            # 补全缺失列
            for col in ALL_COLS:
                if col not in merged:
                    merged[col] = ""
            rows.append({k: merged[k] for k in ALL_COLS})
    return rows


def main():
    print("=" * 60)
    print("汇总所有实验指标")
    print("=" * 60)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_rows = []

    # 实验一
    exp1_path = os.path.join(RESULTS_DIR, "exp1_generation_comparison.csv")
    rows = read_csv_to_dicts(exp1_path, "exp1_generation")
    print(f"[INFO] 实验一: {len(rows)} 条记录")
    all_rows.extend(rows)

    # 实验二
    exp2_path = os.path.join(RESULTS_DIR, "exp2_scale_ablation.csv")
    rows = read_csv_to_dicts(exp2_path, "exp2_scale")
    print(f"[INFO] 实验二: {len(rows)} 条记录")
    all_rows.extend(rows)

    # 实验三（可选）
    exp3_path = os.path.join(RESULTS_DIR, "exp3_zeroshot_vs_finetune.csv")
    if os.path.exists(exp3_path):
        rows = read_csv_to_dicts(exp3_path, "exp3_zeroshot")
        print(f"[INFO] 实验三: {len(rows)} 条记录")
        all_rows.extend(rows)

    if not all_rows:
        print("[ERROR] 没有找到任何实验结果，请先运行训练脚本")
        return

    with open(OUTPUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ALL_COLS)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\n[OK] 汇总完成 → {OUTPUT_PATH}")
    print(f"     共 {len(all_rows)} 条记录")

    # 终端打印简要对比
    print("\n--- 实验一：代际对比 ---")
    print(f"{'模型':<12} {'mAP@0.5':>9} {'mAP@0.5:0.95':>13} {'FPS':>7} {'Params(M)':>10}")
    print("-" * 55)
    for row in all_rows:
        if row["experiment"] == "exp1_generation":
            print(
                f"{row['model']:<12} {row['mAP50']:>9} {row['mAP50_95']:>13} "
                f"{row['fps']:>7} {row['params_M']:>10}"
            )

    print("\n--- 实验二：规模消融 ---")
    print(f"{'模型':<12} {'mAP@0.5':>9} {'batch':>7} {'imgsz':>7} {'备注'}")
    print("-" * 65)
    for row in all_rows:
        if row["experiment"] == "exp2_scale":
            print(
                f"{row['model']:<12} {row['mAP50']:>9} {row['batch']:>7} "
                f"{row['imgsz']:>7}  {row['note']}"
            )

    print("\n" + "=" * 60)
    print("阶段 5 完成")
    print("=" * 60)


if __name__ == "__main__":
    main()

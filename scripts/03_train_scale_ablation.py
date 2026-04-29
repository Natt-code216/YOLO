"""
脚本编号: 03
依赖前置: 02_train_baseline.py 已成功运行（复用 v12n 结果）
预计执行时间: 90-150 分钟（v12s + v12m 串行）
GPU 显存峰值: 约 5 GB（v12m, batch=4, imgsz=512）
若失败，降级方案: v12m 改 imgsz=416 或 batch=2
"""

import os
import sys
import csv
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "tables")
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs", "exp2")
VOC_YAML = os.path.join(PROJECT_ROOT, "configs", "voc.yaml")
EXP1_CSV = os.path.join(RESULTS_DIR, "exp1_generation_comparison.csv")
CSV_PATH = os.path.join(RESULTS_DIR, "exp2_scale_ablation.csv")

CSV_COLS = [
    "model", "params_M", "flops_G",
    "mAP50", "mAP50_95", "precision", "recall",
    "fps", "gpu_mem_MB", "train_time_min",
    "batch", "imgsz", "note",
]

# 6GB 显存约束下的批量/分辨率配置
SCALE_CONFIGS = [
    # (weight,        name,       batch, imgsz, note)
    ("yolov12n.pt", "yolov12n",  32,    640,   "复用实验一结果"),
    ("yolov12s.pt", "yolov12s",  8,     640,   "6GB显存约束 batch=8"),
    ("yolov12m.pt", "yolov12m",  4,     512,   "6GB显存约束 batch=4 imgsz=512"),
]

BASE_CFG = dict(
    data=VOC_YAML,
    epochs=30,       # 与实验一 v12n 保持一致，节省时间
    optimizer="SGD",
    seed=42,
    deterministic=True,
    workers=0,
    cache="disk",
    device=0,
    verbose=True,
    plots=True,
    save=True,
    exist_ok=True,
    amp=True,
)


def get_or_create_csv():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_COLS).writeheader()


def append_row(row: dict):
    with open(CSV_PATH, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_COLS).writerow(row)


def get_done_models():
    done = set()
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, "r") as f:
            for row in csv.DictReader(f):
                done.add(row["model"])
    return done


def copy_v12n_from_exp1():
    """yolov12n 结果直接从实验一 CSV 复制，不重复训练"""
    if not os.path.exists(EXP1_CSV):
        return False
    with open(EXP1_CSV, "r") as f:
        for row in csv.DictReader(f):
            if row["model"] == "yolov12n":
                new_row = dict(row)
                new_row["batch"] = 16
                new_row["imgsz"] = 640
                new_row["note"] = "复用实验一结果"
                # 确保所有 CSV_COLS 字段存在
                for col in CSV_COLS:
                    if col not in new_row:
                        new_row[col] = ""
                append_row({k: new_row.get(k, "") for k in CSV_COLS})
                print("[OK] yolov12n 结果已从实验一复制")
                return True
    return False


def measure_fps(model, imgsz=640, n=50):
    import torch
    import numpy as np
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(3):
        model.predict(dummy, verbose=False, device=0)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        model.predict(dummy, verbose=False, device=0)
    torch.cuda.synchronize()
    return round(n / (time.time() - t0), 1)


def train_scale(weight_name, model_name, batch, imgsz, note):
    import torch
    from ultralytics import YOLO

    print(f"\n{'='*60}")
    print(f"训练: {model_name}  batch={batch} imgsz={imgsz}")
    print(f"备注: {note}")
    print(f"{'='*60}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)

    model = YOLO(weight_name)
    cfg = dict(BASE_CFG)
    cfg["batch"] = batch
    cfg["imgsz"] = imgsz
    cfg["project"] = RUNS_DIR
    cfg["name"] = model_name

    t_start = time.time()
    try:
        model.train(**cfg)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            # 一次自动降级
            new_batch = max(batch // 2, 1)
            new_imgsz = 416 if imgsz > 416 else imgsz
            print(f"[OOM] 降级: batch={new_batch}, imgsz={new_imgsz}")
            torch.cuda.empty_cache()
            cfg["batch"] = new_batch
            cfg["imgsz"] = new_imgsz
            note += f" | OOM降级 batch={new_batch} imgsz={new_imgsz}"
            model.train(**cfg)
        else:
            raise

    train_min = round((time.time() - t_start) / 60, 1)

    val_result = model.val(data=VOC_YAML, split="test", device=0, verbose=False)
    metrics = val_result.results_dict

    mAP50 = round(metrics.get("metrics/mAP50(B)", 0), 4)
    mAP50_95 = round(metrics.get("metrics/mAP50-95(B)", 0), 4)
    precision = round(metrics.get("metrics/precision(B)", 0), 4)
    recall = round(metrics.get("metrics/recall(B)", 0), 4)

    try:
        params_M = round(sum(p.numel() for p in model.model.parameters()) / 1e6, 2)
        from ultralytics.utils.torch_utils import get_flops
        flops_G = round(get_flops(model.model) / 1e9, 2)
    except Exception:
        params_M = 0.0
        flops_G = 0.0

    fps = measure_fps(model, imgsz=cfg["imgsz"])
    gpu_mem_MB = round(torch.cuda.max_memory_allocated(0) / 1024**2, 0) if torch.cuda.is_available() else 0

    row = {
        "model": model_name, "params_M": params_M, "flops_G": flops_G,
        "mAP50": mAP50, "mAP50_95": mAP50_95,
        "precision": precision, "recall": recall,
        "fps": fps, "gpu_mem_MB": gpu_mem_MB,
        "train_time_min": train_min,
        "batch": cfg["batch"], "imgsz": cfg["imgsz"], "note": note,
    }
    append_row(row)
    print(f"[OK] {model_name} mAP@0.5={mAP50}, FPS={fps}")
    return row


def main():
    print("=" * 60)
    print("实验二：YOLOv12 规模消融（n / s / m）")
    print("=" * 60)

    if not os.path.exists(VOC_YAML):
        print(f"[ERROR] 找不到 {VOC_YAML}")
        sys.exit(1)

    get_or_create_csv()
    os.makedirs(RUNS_DIR, exist_ok=True)
    done = get_done_models()

    for weight_name, model_name, batch, imgsz, note in SCALE_CONFIGS:
        if model_name in done:
            print(f"[SKIP] {model_name} 已有结果")
            continue

        if model_name == "yolov12n":
            # 复用实验一结果，不重复训练
            if not copy_v12n_from_exp1():
                print("[WARN] 未找到实验一 v12n 结果，重新训练")
                train_scale(weight_name, model_name, batch, imgsz, note)
        else:
            train_scale(weight_name, model_name, batch, imgsz, note)

    print("\n" + "=" * 60)
    print(f"实验二完成 — 结果已保存到 {CSV_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()

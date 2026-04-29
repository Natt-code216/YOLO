"""
脚本编号: 02
依赖前置: 01_download_data.py 已成功运行
预计执行时间: 90-150 分钟（三模型串行，各 50 epoch）
GPU 显存峰值: 约 4 GB（batch=16, imgsz=640）
若失败，降级方案: 降低 epoch 至 30，或 batch=8
"""

import os
import sys
import csv
import time
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "tables")
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs", "exp1")
VOC_YAML = os.path.join(PROJECT_ROOT, "configs", "voc.yaml")

MODELS = ["yolov8n.pt", "yolo11n.pt", "yolov12n.pt"]
MODEL_NAMES = ["yolov8n", "yolo11n", "yolov12n"]

TRAIN_CFG = dict(
    data=VOC_YAML,
    epochs=30,       # 30 epoch 足够收敛，节省约 40% 时间（yolov8n 已用 50 epoch 作为基准）
    batch=32,        # 6GB 显存有余量，batch=32 提升 GPU 利用率
    imgsz=640,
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

CSV_PATH = os.path.join(RESULTS_DIR, "exp1_generation_comparison.csv")
CSV_COLS = [
    "model", "params_M", "flops_G",
    "mAP50", "mAP50_95", "precision", "recall",
    "fps", "gpu_mem_MB", "train_time_min",
]


def get_or_create_csv():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_COLS).writeheader()


def append_row(row: dict):
    with open(CSV_PATH, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_COLS).writerow(row)


def measure_fps(model, imgsz=640, n=50):
    import torch
    import numpy as np
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    # 预热
    for _ in range(3):
        model.predict(dummy, verbose=False, device=0)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        model.predict(dummy, verbose=False, device=0)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    return round(n / elapsed, 1)


def train_model(weight_name, model_name):
    import torch
    from ultralytics import YOLO

    print(f"\n{'='*60}")
    print(f"训练: {model_name}  (weight={weight_name})")
    print(f"{'='*60}")

    # 训练前显存快照
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)
        free_before = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)
        print(f"[INFO] 训练前可用显存: {free_before/1024**2:.0f} MB")

    model = YOLO(weight_name)

    cfg = dict(TRAIN_CFG)
    cfg["project"] = RUNS_DIR
    cfg["name"] = model_name

    t_start = time.time()
    try:
        results = model.train(**cfg)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"[OOM] {model_name} OOM，降级 batch=8 重试...")
            torch.cuda.empty_cache()
            cfg["batch"] = 8
            results = model.train(**cfg)
        else:
            raise

    train_min = round((time.time() - t_start) / 60, 1)

    if train_min > 90:
        print(f"[WARN] 训练耗时 {train_min} 分钟，超过 90 分钟阈值")

    # 验证
    print(f"\n[INFO] 在 VOC test 上评估 {model_name}...")
    val_result = model.val(data=VOC_YAML, split="test", device=0, verbose=False)

    # 提取指标
    metrics = val_result.results_dict
    mAP50 = round(metrics.get("metrics/mAP50(B)", 0), 4)
    mAP50_95 = round(metrics.get("metrics/mAP50-95(B)", 0), 4)
    precision = round(metrics.get("metrics/precision(B)", 0), 4)
    recall = round(metrics.get("metrics/recall(B)", 0), 4)

    # 参数量 & FLOPs（从 model.info()）
    try:
        info = model.info(verbose=False)
        params_M = round(sum(p.numel() for p in model.model.parameters()) / 1e6, 2)
        # FLOPs via thop (ultralytics-thop)
        from ultralytics.utils.torch_utils import get_flops
        flops_G = round(get_flops(model.model) / 1e9, 2)
    except Exception:
        params_M = 0.0
        flops_G = 0.0

    # FPS 测量
    fps = measure_fps(model)

    # GPU 显存峰值
    gpu_mem_MB = round(torch.cuda.max_memory_allocated(0) / 1024**2, 0) if torch.cuda.is_available() else 0

    row = {
        "model": model_name,
        "params_M": params_M,
        "flops_G": flops_G,
        "mAP50": mAP50,
        "mAP50_95": mAP50_95,
        "precision": precision,
        "recall": recall,
        "fps": fps,
        "gpu_mem_MB": gpu_mem_MB,
        "train_time_min": train_min,
    }
    append_row(row)
    print(f"[OK] {model_name} 结果已写入 CSV: mAP@0.5={mAP50}, FPS={fps}")
    return row


def main():
    print("=" * 60)
    print("实验一：代际横向对比训练")
    print("YOLOv8n → YOLOv11n → YOLOv12n")
    print("=" * 60)

    # 检查 VOC yaml 存在
    if not os.path.exists(VOC_YAML):
        print(f"[ERROR] 找不到 {VOC_YAML}，请先运行 01_download_data.py")
        sys.exit(1)

    get_or_create_csv()
    os.makedirs(RUNS_DIR, exist_ok=True)

    # 检查是否有已训练结果（断点续训保护）
    import csv as csv_mod
    done_models = set()
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, "r") as f:
            for row in csv_mod.DictReader(f):
                done_models.add(row["model"])
        if done_models:
            print(f"[INFO] 已有结果: {done_models}，跳过这些模型")

    for weight_name, model_name in zip(MODELS, MODEL_NAMES):
        if model_name in done_models:
            print(f"[SKIP] {model_name} 已有结果，跳过")
            continue
        train_model(weight_name, model_name)

    print("\n" + "=" * 60)
    print(f"实验一完成 — 结果已保存到 {CSV_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()

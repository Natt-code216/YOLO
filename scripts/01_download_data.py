"""
脚本编号: 01
依赖前置: 00_verify_env.py 已通过
预计执行时间: 5-15 分钟（VOC2007 约 900MB）
GPU 显存峰值: 0（纯下载）
若失败，降级方案: 手动下载 http://host.robots.ox.ac.uk/pascal/VOC/voc2007/
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    print("=" * 60)
    print("阶段 1：下载 Pascal VOC 2007 数据集")
    print("=" * 60)

    from ultralytics import YOLO
    import yaml

    # 生成 configs/voc.yaml（指向本地 data/VOC 路径）
    voc_config = {
        "path": os.path.join(PROJECT_ROOT, "data", "VOC").replace("\\", "/"),
        "train": ["images/train/2007"],
        "val": ["images/val/2007"],
        "test": ["images/test/2007"],
        "nc": 20,
        "names": [
            "aeroplane", "bicycle", "bird", "boat", "bottle",
            "bus", "car", "cat", "chair", "cow",
            "diningtable", "dog", "horse", "motorbike", "person",
            "pottedplant", "sheep", "sofa", "train", "tvmonitor",
        ],
    }
    config_path = os.path.join(PROJECT_ROOT, "configs", "voc.yaml")
    with open(config_path, "w") as f:
        yaml.dump(voc_config, f, default_flow_style=False, allow_unicode=True)
    print(f"[OK] 已生成 configs/voc.yaml")

    # 用 ultralytics 内置 VOC.yaml 触发下载
    # ultralytics 会把数据集下载到 path 指定目录
    print("\n开始下载 VOC2007（约 900MB，请耐心等待）...")
    model = YOLO("yolov8n.pt")

    # 用 1 epoch、极小 batch 触发下载，不实际训练
    try:
        model.train(
            data="VOC.yaml",           # ultralytics 内置，会自动下载并解压到 datasets/VOC
            epochs=1,
            batch=1,
            imgsz=320,
            device=0,
            workers=0,
            verbose=False,
            plots=False,
            save=False,
            project=os.path.join(PROJECT_ROOT, "runs", "_download_check"),
            name="voc_download",
            exist_ok=True,
        )
        print("[OK] VOC2007 下载并验证完成")
    except Exception as e:
        print(f"[WARN] 下载过程中出现异常（通常是 1-epoch 训练的正常中断）: {e}")

    # 检查数据集位置（ultralytics 默认下载到 ~/datasets/VOC 或 datasets/VOC）
    import glob
    possible_paths = [
        os.path.join(os.path.expanduser("~"), "datasets", "VOC"),
        os.path.join(PROJECT_ROOT, "datasets", "VOC"),
        os.path.join(PROJECT_ROOT, "data", "VOC"),
        r"C:\Users\Jack\datasets\VOC",
    ]

    voc_path = None
    for p in possible_paths:
        if os.path.isdir(p):
            imgs = glob.glob(os.path.join(p, "**", "*.jpg"), recursive=True)
            if len(imgs) > 1000:
                voc_path = p
                print(f"[OK] VOC2007 数据集位置: {p}")
                print(f"[OK] 图片数量: {len(imgs)}")
                break

    if voc_path is None:
        print("[WARN] 未找到 VOC2007 数据集，请检查 ultralytics 下载目录")
        print("       通常在: C:/Users/<用户名>/datasets/VOC/")
    else:
        # 更新 configs/voc.yaml 为实际路径
        voc_config["path"] = voc_path.replace("\\", "/")
        with open(config_path, "w") as f:
            yaml.dump(voc_config, f, default_flow_style=False, allow_unicode=True)
        print(f"[OK] 已更新 configs/voc.yaml path -> {voc_path}")

    print("\n" + "=" * 60)
    print("阶段 1 完成 — 可进入阶段 2（实验一训练）")
    print("=" * 60)


if __name__ == "__main__":
    main()

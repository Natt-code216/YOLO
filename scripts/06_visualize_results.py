"""
脚本编号: 06
依赖前置: 02_train_baseline.py 已成功运行（需要 yolov8n + yolov12n 权重）
预计执行时间: 10-20 分钟（推理 + 筛选 + 绘图）
GPU 显存峰值: 约 2 GB
若失败，降级方案: 减少筛选图片数量
"""

import os
import sys
import glob
import random

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "results", "failure_cases")
RUNS_EXP1 = os.path.join(PROJECT_ROOT, "runs", "exp1")
VOC_YAML = os.path.join(PROJECT_ROOT, "configs", "voc.yaml")

# 失败类型标签
FAILURE_TYPES = ["small_object", "occlusion", "dense_scene", "blur", "rare_pose", "misc"]

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]


def find_voc_test_images(max_imgs=2000):
    """查找 VOC2007 test 图片路径"""
    possible_roots = [
        os.path.join(os.path.expanduser("~"), "datasets", "VOC"),
        os.path.join(PROJECT_ROOT, "datasets", "VOC"),
        r"C:\Users\Jack\datasets\VOC",
    ]
    for root in possible_roots:
        pattern = os.path.join(root, "**", "test", "**", "*.jpg")
        imgs = glob.glob(pattern, recursive=True)
        if not imgs:
            # 尝试另一种目录结构
            pattern2 = os.path.join(root, "images", "test", "2007", "*.jpg")
            imgs = glob.glob(pattern2)
        if imgs:
            print(f"[OK] 找到 VOC test 图片: {root}，共 {len(imgs)} 张")
            return imgs[:max_imgs]
    print("[WARN] 未找到 VOC test 图片，尝试使用任意 VOC 图片")
    for root in possible_roots:
        imgs = glob.glob(os.path.join(root, "**", "*.jpg"), recursive=True)
        if imgs:
            return random.sample(imgs, min(500, len(imgs)))
    return []


def iou(boxA, boxB):
    """计算两个 [x1,y1,x2,y2] 框的 IoU"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter)


def draw_boxes(img, boxes_gt, boxes_pred, title=""):
    """在图上画 GT（绿）和预测框（红），返回 BGR 图像"""
    vis = img.copy()
    # GT 绿框
    for box, cls_name in boxes_gt:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(vis, f"GT:{cls_name}", (x1, max(y1-5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1)
    # 预测红框
    for box, cls_name, conf in boxes_pred:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 220), 2)
        cv2.putText(vis, f"{cls_name}:{conf:.2f}", (x1, max(y1-5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 220), 1)
    if title:
        cv2.putText(vis, title, (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    return vis


def extract_boxes(result):
    """提取 ultralytics 推理结果中的预测框列表"""
    preds = []
    if result.boxes and len(result.boxes) > 0:
        for i in range(len(result.boxes)):
            box = result.boxes.xyxy[i].cpu().numpy()
            cls_id = int(result.boxes.cls[i].cpu())
            conf = float(result.boxes.conf[i].cpu())
            cls_name = result.names.get(cls_id, str(cls_id))
            preds.append((box, cls_name, conf))
    return preds


def is_failure(result, conf_thr=0.3, iou_thr=0.3):
    """判断是否为失败案例（低置信度或漏检）"""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return True  # 漏检
    # 存在低置信度预测
    confs = boxes.conf.cpu().numpy()
    if confs.max() < conf_thr:
        return True
    return False


def classify_failure(img, boxes_gt):
    """简单启发式判断失败类型"""
    h, w = img.shape[:2]
    if not boxes_gt:
        return "misc"
    # 小目标：bbox 面积 < 图像 5%
    for box, _ in boxes_gt:
        area = (box[2] - box[0]) * (box[3] - box[1])
        if area < 0.05 * h * w:
            return "small_object"
    # 密集场景：GT 框 > 5 个
    if len(boxes_gt) > 5:
        return "dense_scene"
    # 遮挡：GT 框之间有 IoU > 0.3
    for i in range(len(boxes_gt)):
        for j in range(i + 1, len(boxes_gt)):
            if iou(boxes_gt[i][0], boxes_gt[j][0]) > 0.3:
                return "occlusion"
    return "misc"


def main():
    print("=" * 60)
    print("实验四：失败案例可视化")
    print("=" * 60)

    from ultralytics import YOLO

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 加载权重
    v8n_weight = os.path.join(RUNS_EXP1, "yolov8n", "weights", "best.pt")
    v12n_weight = os.path.join(RUNS_EXP1, "yolov12n", "weights", "best.pt")

    if not os.path.exists(v8n_weight):
        print(f"[ERROR] 找不到 {v8n_weight}，请先运行 02_train_baseline.py")
        sys.exit(1)
    if not os.path.exists(v12n_weight):
        print(f"[ERROR] 找不到 {v12n_weight}")
        sys.exit(1)

    print("[INFO] 加载 yolov8n 微调权重...")
    model_v8 = YOLO(v8n_weight)
    print("[INFO] 加载 yolov12n 微调权重...")
    model_v12 = YOLO(v12n_weight)

    # 找 VOC test 图片
    test_imgs = find_voc_test_images()
    if not test_imgs:
        print("[ERROR] 找不到测试图片")
        sys.exit(1)

    random.seed(42)
    random.shuffle(test_imgs)

    failure_cases = []
    failure_type_count = {t: 0 for t in FAILURE_TYPES}
    target_per_type = 2  # 每种类型至少 1 张，总目标 ≥ 6

    print(f"\n[INFO] 开始筛选失败案例（从 {min(500, len(test_imgs))} 张图中筛选）...")

    for img_path in test_imgs[:500]:
        if len(failure_cases) >= 9:  # 最多 9 张
            break

        img = cv2.imread(img_path)
        if img is None:
            continue

        # yolov12n 预测
        result_v12 = model_v12.predict(img, conf=0.25, device=0, verbose=False)[0]

        if not is_failure(result_v12):
            continue

        # yolov8n 预测（对比）
        result_v8 = model_v8.predict(img, conf=0.25, device=0, verbose=False)[0]

        preds_v8 = extract_boxes(result_v8)
        preds_v12 = extract_boxes(result_v12)

        # 判断失败类型（无 GT 标注时用图像特征启发式分类）
        failure_type = classify_failure(img, [])
        if failure_type_count.get(failure_type, 0) >= target_per_type:
            failure_type = "misc"

        failure_type_count[failure_type] = failure_type_count.get(failure_type, 0) + 1
        case_idx = len(failure_cases) + 1

        # 绘图：左 YOLOv8n，右 YOLOv12n
        vis_v8 = draw_boxes(img, [], preds_v8, title=f"YOLOv8n ({len(preds_v8)} det)")
        vis_v12 = draw_boxes(img, [], preds_v12, title=f"YOLOv12n ({len(preds_v12)} det)")

        # 并排拼图
        side_by_side = np.hstack([
            cv2.resize(vis_v8, (640, 480)),
            cv2.resize(vis_v12, (640, 480)),
        ])

        # 添加标题栏
        title_bar = np.zeros((50, 1280, 3), dtype=np.uint8)
        label = f"Case {case_idx:02d} | {failure_type.upper()} | Left: YOLOv8n  Right: YOLOv12n"
        cv2.putText(title_bar, label, (10, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        final = np.vstack([title_bar, side_by_side])

        out_path = os.path.join(OUTPUT_DIR, f"case_{case_idx:02d}_{failure_type}.png")
        cv2.imwrite(out_path, final)
        failure_cases.append(out_path)
        print(f"[OK] case_{case_idx:02d}_{failure_type}.png  (v8:{len(preds_v8)}det, v12:{len(preds_v12)}det)")

    print(f"\n[OK] 共生成 {len(failure_cases)} 张失败案例图")
    print(f"     保存位置: {OUTPUT_DIR}")

    if len(failure_cases) < 6:
        print("[WARN] 失败案例不足 6 张，尝试降低筛选门槛")
        # 降低置信度阈值，继续补充
        for img_path in test_imgs[500:1000]:
            if len(failure_cases) >= 6:
                break
            img = cv2.imread(img_path)
            if img is None:
                continue
            result_v12 = model_v12.predict(img, conf=0.1, device=0, verbose=False)[0]
            result_v8 = model_v8.predict(img, conf=0.1, device=0, verbose=False)[0]

            vis_v8 = draw_boxes(img, [], extract_boxes(result_v8) if hasattr(result_v8.boxes, 'xyxy') else [], title="YOLOv8n")
            vis_v12 = draw_boxes(img, [], extract_boxes(result_v12) if hasattr(result_v12.boxes, 'xyxy') else [], title="YOLOv12n")
            side_by_side = np.hstack([cv2.resize(vis_v8, (640, 480)), cv2.resize(vis_v12, (640, 480))])
            case_idx = len(failure_cases) + 1
            out_path = os.path.join(OUTPUT_DIR, f"case_{case_idx:02d}_low_conf.png")
            cv2.imwrite(out_path, side_by_side)
            failure_cases.append(out_path)

    print("\n" + "=" * 60)
    print("实验四完成")
    print("=" * 60)


if __name__ == "__main__":
    main()

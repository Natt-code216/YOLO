"""
脚本编号: 07
依赖前置: 05_compare_metrics.py 已成功运行
预计执行时间: 2-5 分钟
GPU 显存峰值: 0（纯绘图）
若失败，降级方案: 检查 results/tables/ 下 CSV 是否有数据
"""

import os
import csv
import sys

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES_DIR = os.path.join(PROJECT_ROOT, "results", "tables")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "results", "figures")

# 中文字体配置（Windows）
def setup_chinese_font():
    for font_name in ["Microsoft YaHei", "SimHei", "SimSun", "KaiTi"]:
        try:
            fm.findfont(fm.FontProperties(family=font_name), fallback_to_default=False)
            matplotlib.rcParams["font.family"] = font_name
            print(f"[OK] 中文字体: {font_name}")
            return
        except Exception:
            pass
    # 找不到中文字体，用默认（图表标签改为英文）
    print("[WARN] 未找到中文字体，图表标签使用英文")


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


def load_exp1():
    path = os.path.join(TABLES_DIR, "exp1_generation_comparison.csv")
    data = {}
    if not os.path.exists(path):
        return data
    with _open_csv(path) as f:
        for row in csv.DictReader(f):
            data[row["model"]] = row
    return data


def load_exp2():
    path = os.path.join(TABLES_DIR, "exp2_scale_ablation.csv")
    data = {}
    if not os.path.exists(path):
        return data
    with _open_csv(path) as f:
        for row in csv.DictReader(f):
            data[row["model"]] = row
    return data


def load_training_curves():
    """从 runs/exp1/*/results.csv 读取每 epoch mAP"""
    curves = {}
    for model_name in ["yolov8n", "yolo11n", "yolov12n"]:
        results_csv = os.path.join(
            PROJECT_ROOT, "runs", "exp1", model_name, "results.csv"
        )
        if not os.path.exists(results_csv):
            continue
        epochs, maps = [], []
        with open(results_csv, "r") as f:
            for row in csv.DictReader(f):
                # ultralytics results.csv 列名含空格，需 strip
                row = {k.strip(): v.strip() for k, v in row.items()}
                epoch_key = next((k for k in row if "epoch" in k.lower()), None)
                map_key = next((k for k in row if "map50" in k.lower() and "95" not in k.lower() and "(b)" in k.lower()), None)
                if epoch_key and map_key and row[map_key]:
                    try:
                        epochs.append(int(float(row[epoch_key])))
                        maps.append(float(row[map_key]))
                    except ValueError:
                        pass
        if epochs:
            curves[model_name] = (epochs, maps)
    return curves


def fig1_map_bar(exp1_data):
    """图1：实验一 mAP@0.5 柱状图"""
    models = ["yolov8n", "yolo11n", "yolov12n"]
    labels = ["YOLOv8n", "YOLOv11n", "YOLOv12n"]
    maps = [float(exp1_data.get(m, {}).get("mAP50", 0)) for m in models]

    colors = plt.cm.tab10.colors[:3]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    bars = ax.bar(labels, maps, color=colors, width=0.5, edgecolor="white")

    for bar, val in zip(bars, maps):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylim(0, max(maps) * 1.2 if maps else 1)
    ax.set_ylabel("mAP@0.5")
    ax.set_title("实验一：代际对比 mAP@0.5（VOC2007 test）")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    path = os.path.join(FIGURES_DIR, "exp1_map_comparison.png")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] 图1 已保存: {path}")


def fig2_speed_accuracy(exp1_data):
    """图2：实验一 FPS vs mAP@0.5 散点图（Pareto 风格）"""
    models = ["yolov8n", "yolo11n", "yolov12n"]
    labels = ["YOLOv8n", "YOLOv11n", "YOLOv12n"]
    colors = plt.cm.tab10.colors[:3]

    fps_list = [float(exp1_data.get(m, {}).get("fps", 0)) for m in models]
    map_list = [float(exp1_data.get(m, {}).get("mAP50", 0)) for m in models]

    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    for i, (label, fps, map50) in enumerate(zip(labels, fps_list, map_list)):
        ax.scatter(fps, map50, color=colors[i], s=150, zorder=5)
        ax.annotate(label, (fps, map50),
                    textcoords="offset points", xytext=(8, 4), fontsize=10)

    # Pareto 连线
    if all(v > 0 for v in fps_list + map_list):
        sorted_pts = sorted(zip(fps_list, map_list))
        ax.plot([p[0] for p in sorted_pts], [p[1] for p in sorted_pts],
                "--", color="gray", alpha=0.5, linewidth=1, label="趋势线")

    ax.set_xlabel("推理速度 FPS（RTX 3060 Laptop，batch=1，imgsz=640）")
    ax.set_ylabel("mAP@0.5")
    ax.set_title("实验一：速度-精度 Trade-off")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.3)

    path = os.path.join(FIGURES_DIR, "exp1_speed_vs_accuracy.png")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] 图2 已保存: {path}")


def fig3_scale_dual_axis(exp2_data):
    """图3：实验二 n/s/m 双轴折线图"""
    models = ["yolov12n", "yolov12s", "yolov12m"]
    x_labels = ["YOLOv12n\n(~2.5M)", "YOLOv12s\n(~9.1M)", "YOLOv12m\n(~19.6M)"]

    maps = [float(exp2_data.get(m, {}).get("mAP50", 0)) for m in models]
    fps_list = [float(exp2_data.get(m, {}).get("fps", 0)) for m in models]

    x = np.arange(len(models))
    fig, ax1 = plt.subplots(figsize=(8, 5), dpi=300)
    ax2 = ax1.twinx()

    color_map = "#2196F3"
    color_fps = "#FF5722"

    line1 = ax1.plot(x, maps, "o-", color=color_map, linewidth=2, markersize=8, label="mAP@0.5")
    for xi, yi in zip(x, maps):
        ax1.annotate(f"{yi:.4f}", (xi, yi), textcoords="offset points",
                     xytext=(0, 8), ha="center", color=color_map, fontsize=9)

    line2 = ax2.plot(x, fps_list, "s--", color=color_fps, linewidth=2, markersize=8, label="FPS")
    for xi, yi in zip(x, fps_list):
        ax2.annotate(f"{yi:.0f}", (xi, yi), textcoords="offset points",
                     xytext=(0, -15), ha="center", color=color_fps, fontsize=9)

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel("mAP@0.5", color=color_map)
    ax2.set_ylabel("FPS", color=color_fps)
    ax1.set_title("实验二：YOLOv12 规模消融（n / s / m）")
    ax1.spines["top"].set_visible(False)

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="lower left")
    ax1.grid(axis="y", alpha=0.3)

    # 备注 m 档显存约束
    fig.text(0.5, 0.01,
             "* YOLOv12m 使用 imgsz=512/batch=4（6GB 显存约束），与 n/s 不完全可比",
             ha="center", fontsize=8, color="gray")

    path = os.path.join(FIGURES_DIR, "exp2_params_vs_map.png")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] 图3 已保存: {path}")


def fig4_training_curves(curves):
    """图4：三模型 mAP@0.5 收敛曲线"""
    if not curves:
        print("[WARN] 未找到训练曲线数据，跳过图4")
        return

    model_display = {
        "yolov8n": "YOLOv8n",
        "yolo11n": "YOLOv11n",
        "yolov12n": "YOLOv12n",
    }
    colors = plt.cm.tab10.colors[:3]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    for i, (model_name, (epochs, maps)) in enumerate(curves.items()):
        label = model_display.get(model_name, model_name)
        ax.plot(epochs, maps, color=colors[i], linewidth=1.8, label=label)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP@0.5 (VOC2007 val)")
    ax.set_title("实验一：三模型训练收敛曲线（50 Epoch）")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.3)

    path = os.path.join(FIGURES_DIR, "exp_training_curves.png")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] 图4 已保存: {path}")


def main():
    print("=" * 60)
    print("生成报告图表")
    print("=" * 60)

    setup_chinese_font()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    exp1 = load_exp1()
    exp2 = load_exp2()
    curves = load_training_curves()

    if not exp1:
        print("[ERROR] 未找到实验一数据，请先运行 02_train_baseline.py 和 05_compare_metrics.py")
        sys.exit(1)

    print(f"[INFO] 实验一数据: {list(exp1.keys())}")
    print(f"[INFO] 实验二数据: {list(exp2.keys())}")
    print(f"[INFO] 训练曲线: {list(curves.keys())}")

    fig1_map_bar(exp1)
    fig2_speed_accuracy(exp1)

    if exp2:
        fig3_scale_dual_axis(exp2)
    else:
        print("[SKIP] 实验二数据缺失，跳过图3")

    fig4_training_curves(curves)

    print(f"\n[OK] 所有图表已保存到 {FIGURES_DIR}")
    print("\n" + "=" * 60)
    print("阶段 7 完成 — 所有图表已生成")
    print("=" * 60)


if __name__ == "__main__":
    main()

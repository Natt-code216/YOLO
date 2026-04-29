# YOLOv12 注意力机制目标检测算法复现与对比研究

**课程**：计算机视觉  
**截止日期**：2026-04-30  
**论文**：YOLOv12: Attention-Centric Real-Time Object Detectors (NeurIPS 2025)  
**数据集**：Pascal VOC 2007

---

## 项目简介

本项目通过复现 NeurIPS 2025 论文 YOLOv12，围绕"注意力机制如何融入实时目标检测"展开三组对比实验：

| 实验 | 内容 |
|---|---|
| 实验一 | YOLOv8n → YOLOv11n → YOLOv12n 代际横向对比 |
| 实验二 | YOLOv12 n/s/m 规模消融 |
| 实验三 | COCO 零样本 vs VOC 微调对比（可选） |
| 实验四 | 失败案例定性分析（小目标/遮挡/密集场景） |

---

## 环境要求

**仅使用以下 Python 环境，不要在其他环境运行脚本**：

```
Python:   3.12.11
PyTorch:  2.7.1+cu128
CUDA:     12.8
GPU:      NVIDIA GeForce RTX 3060 Laptop GPU (6GB VRAM)
ENV 路径:  D:\app\anaconda\envs\pytorch2.5.0
```

**注意事项**：
- flash-attn 因 Windows + Python 3.12 平台限制未安装，YOLOv12 使用 PyTorch SDPA（原生注意力）
- 实验二中 YOLOv12m 使用 `imgsz=512 / batch=4`（6GB 显存约束），与 n/s 档不完全等价

---

## 依赖安装

```bash
# 只在指定环境中安装
D:/app/anaconda/envs/pytorch2.5.0/python.exe -m pip install -r requirements.txt

# yolov12 源码安装
D:/app/anaconda/envs/pytorch2.5.0/python.exe -m pip install git+https://github.com/sunsmarterjie/yolov12.git
```

---

## 一键复现流程

按顺序执行以下脚本，**每步执行完验收后再进入下一步**：

```bash
# 使用如下格式运行所有脚本
PYTHON="D:/app/anaconda/envs/pytorch2.5.0/python.exe"

# 步骤 0：验证环境
$PYTHON scripts/00_verify_env.py

# 步骤 1：下载 VOC2007 数据集
$PYTHON scripts/01_download_data.py

# 步骤 2：实验一 — 代际对比训练（约 2-3h）
$PYTHON scripts/02_train_baseline.py

# 步骤 3：实验二 — 规模消融训练（约 2-3h）
$PYTHON scripts/03_train_scale_ablation.py

# 步骤 4：实验三 — 零样本评估（可选，约 30min）
$PYTHON scripts/04_evaluate_zeroshot.py

# 步骤 5：汇总指标
$PYTHON scripts/05_compare_metrics.py

# 步骤 6：失败案例可视化
$PYTHON scripts/06_visualize_results.py

# 步骤 7：生成报告图表
$PYTHON scripts/07_plot_charts.py
```

---

## 实验结果索引

| 文件 | 内容 |
|---|---|
| `results/tables/exp1_generation_comparison.csv` | 实验一：三模型精度/速度对比 |
| `results/tables/exp2_scale_ablation.csv` | 实验二：YOLOv12 三档规模对比 |
| `results/tables/exp3_zeroshot_vs_finetune.csv` | 实验三：零样本 vs 微调（可选） |
| `results/figures/exp1_map_comparison.png` | 柱状图：mAP@0.5 对比 |
| `results/figures/exp1_speed_vs_accuracy.png` | 散点图：FPS vs mAP |
| `results/figures/exp2_params_vs_map.png` | 双轴图：参数量 vs mAP/FPS |
| `results/figures/exp_training_curves.png` | 收敛曲线：50 epoch mAP 对比 |
| `results/failure_cases/` | 失败案例可视化（≥6 张） |

---

## 项目结构

```
YOLO/
├── CLAUDE.md                   # Claude Code 操作约束（只读）
├── README.md                   # 本文件
├── requirements.txt            # Python 依赖
├── YOLOv12_PRD_V1.0.md         # 需求文档（只读）
├── configs/
│   └── voc.yaml                # VOC 数据集配置
├── scripts/
│   ├── 00_verify_env.py        # 环境验证
│   ├── 01_download_data.py     # 数据下载
│   ├── 02_train_baseline.py    # 实验一
│   ├── 03_train_scale_ablation.py  # 实验二
│   ├── 04_evaluate_zeroshot.py # 实验三（可选）
│   ├── 05_compare_metrics.py   # 指标汇总
│   ├── 06_visualize_results.py # 失败案例
│   └── 07_plot_charts.py       # 图表生成
├── data/VOC/                   # VOC2007 数据集（自动下载）
├── runs/                       # 训练输出（模型权重、日志）
├── results/
│   ├── tables/                 # CSV 实验结果
│   ├── figures/                # 报告图表（PNG）
│   └── failure_cases/          # 失败案例可视化
└── report/
    └── final_report.md         # 实验报告主体
```

---

## 数据集来源

本项目使用 **Pascal VOC 2007** 数据集进行训练与评估。

| 项目 | 详情 |
|---|---|
| 数据集名称 | Pascal Visual Object Classes Challenge 2007 (VOC2007) |
| 发布机构 | University of Oxford — Visual Geometry Group (VGG) |
| 官方主页 | http://host.robots.ox.ac.uk/pascal/VOC/voc2007/ |
| 下载地址（trainval） | http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar |
| 下载地址（test） | http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar |
| 类别数 | 20 类（aeroplane、bicycle、bird 等） |
| 训练/验证集大小 | 5,011 张图像 |
| 测试集大小 | 4,952 张图像 |
| 标注格式 | XML（Pascal VOC 格式），本项目转换为 YOLO txt 格式 |
| 引用协议 | 学术研究使用，需在论文/报告中注明来源 |

> **说明**：数据集体积较大（约 460 MB），不纳入版本控制。
> 运行 `scripts/01_download_data.py` 可自动下载并解压到 `datasets/VOC/`。

### 引用

```bibtex
@misc{pascal-voc-2007,
  author = "Everingham, M. and Van~Gool, L. and Williams, C. K. I. and Winn, J. and Zisserman, A.",
  title  = "The {PASCAL} {V}isual {O}bject {C}lasses {C}hallenge 2007 {(VOC2007)} {R}esults",
  howpublished = "http://www.pascal-network.org/challenges/VOC/voc2007/workshop/index.html"
}
```

---

## 参考文献

- YOLOv12 论文：YOLOv12: Attention-Centric Real-Time Object Detectors, NeurIPS 2025
- 官方代码：https://github.com/sunsmarterjie/yolov12
- Pascal VOC 2007：http://host.robots.ox.ac.uk/pascal/VOC/voc2007/

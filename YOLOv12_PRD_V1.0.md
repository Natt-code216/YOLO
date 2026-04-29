# YOLOv12 注意力机制目标检测算法复现与对比研究 — PRD

**版本**:V1.0
**项目类型**:计算机视觉课程结课大作业
**论文来源**:YOLOv12: Attention-Centric Real-Time Object Detectors (NeurIPS 2025)
**官方代码**:https://github.com/sunsmarterjie/yolov12
**硬件环境**:NVIDIA RTX 3060 (12GB VRAM)
**截止日期**:2026-04-30(纸质版交计算机楼 423)

---

## 1. 项目目标(给评分老师看的)

本项目通过复现 NeurIPS 2025 论文 YOLOv12,围绕"注意力机制如何融入实时目标检测"这一核心问题展开**三组对比实验**,系统展示对目标检测算法演进的理解。

**学习展示点**:
1. **横向对比(代际演进)**:YOLOv8 → YOLOv11 → YOLOv12 在同一数据集上的精度/速度差异,理解 anchor-free、解耦头、注意力机制带来的增益
2. **纵向对比(规模消融)**:YOLOv12-n/s/m 三档规模,理解参数量与性能的 trade-off
3. **能力对比(零样本 vs 微调)**:COCO 预训练权重直接推理 vs 在 VOC 上微调后的性能差异
4. **失败案例分析**:小目标、遮挡、密集场景下的可视化定性分析

**严禁出现的产出形式**(老师明确要求):
- ❌ 仅罗列代码
- ❌ 仅展示推理 demo 截图
- ❌ 不做定量评估只写"效果不错"

---

## 2. 技术栈与环境

### 2.1 软件依赖
```
Python 3.10+
PyTorch 2.1+ (CUDA 11.8 或 12.1)
ultralytics  (官方 YOLO 工具链,内置 v8/v11)
yolov12      (从 github.com/sunsmarterjie/yolov12 安装)
flash-attn   (YOLOv12 注意力模块依赖)
opencv-python, matplotlib, pandas, seaborn, tqdm
```

### 2.2 环境搭建命令(Claude Code 第一步执行)
```bash
# 创建虚拟环境(推荐使用 uv)
uv venv yolov12_env --python 3.10
source yolov12_env/bin/activate

# 安装核心依赖
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
uv pip install ultralytics
uv pip install git+https://github.com/sunsmarterjie/yolov12.git
uv pip install flash-attn --no-build-isolation
uv pip install opencv-python matplotlib pandas seaborn tqdm

# 验证 GPU 可用
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 2.3 项目目录结构
```
yolov12_project/
├── README.md                    # 项目说明
├── requirements.txt             # 依赖清单
├── configs/
│   ├── voc.yaml                 # VOC 数据集配置
│   └── experiment_configs.py    # 实验超参数集中管理
├── data/
│   └── VOC/                     # ultralytics 自动下载到此
├── scripts/
│   ├── 00_setup_env.sh          # 环境验证
│   ├── 01_download_data.py      # 下载 VOC 2007
│   ├── 02_train_baseline.py     # 训练 v8n/v11n/v12n 三个 baseline
│   ├── 03_train_scale_ablation.py  # YOLOv12 n/s/m 规模消融
│   ├── 04_evaluate_zeroshot.py  # COCO 预训练权重直接推理 VOC
│   ├── 05_compare_metrics.py    # 汇总所有结果生成对比表
│   ├── 06_visualize_results.py  # 失败案例可视化
│   └── 07_plot_charts.py        # 生成报告用图表
├── runs/                        # 训练输出(模型权重、日志)
├── results/
│   ├── tables/                  # CSV 格式实验结果
│   ├── figures/                 # 报告用图(PNG)
│   └── failure_cases/           # 失败案例可视化
└── report/
    └── final_report.md          # 实验报告主体
```

---

## 3. 数据集

### 3.1 主数据集:Pascal VOC 2007
- **下载方式**:ultralytics 内置,首次训练自动下载
- **配置文件**:`configs/voc.yaml`(直接使用 ultralytics 提供的 `VOC.yaml`)
- **训练集**:VOC2007 trainval ≈ 5011 张
- **测试集**:VOC2007 test ≈ 4952 张
- **类别数**:20 类(person, car, dog, cat, ...)
- **选择理由**:经典 CV 基准,规模适中,RTX 3060 上 50 epoch 约 30-60 分钟可完成

### 3.2 对比用 COCO 预训练权重
所有模型直接使用 ultralytics 官方 COCO 预训练权重:
- `yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`
- `yolo11n.pt`, `yolo11s.pt`, `yolo11m.pt`
- `yolov12n.pt`, `yolov12s.pt`, `yolov12m.pt`(从 yolov12 仓库下载)

**注意**:数据集链接需写入报告参考文献 — http://host.robots.ox.ac.uk/pascal/VOC/voc2007/

---

## 4. 实验设计(项目核心 — 对比学习如何体现)

### 4.1 实验一:代际横向对比(主实验)

**研究问题**:从 YOLOv8(纯 CNN + 解耦头)→ YOLOv11(优化 C2PSA 模块)→ YOLOv12(注意力中心化),架构演进带来多少实际增益?

**实验设置**:
| 模型 | 预训练权重 | 训练集 | epochs | batch | imgsz | 优化器 |
|------|-----------|-------|--------|-------|-------|--------|
| YOLOv8n  | yolov8n.pt  | VOC2007 trainval | 50 | 16 | 640 | SGD |
| YOLOv11n | yolo11n.pt  | VOC2007 trainval | 50 | 16 | 640 | SGD |
| YOLOv12n | yolov12n.pt | VOC2007 trainval | 50 | 16 | 640 | SGD |

**控制变量**:除模型架构外,所有超参数保持一致(同样的 epoch、batch、image size、随机种子=42)。

**评估指标**(在 VOC2007 test 上):
- mAP@0.5
- mAP@0.5:0.95
- Precision / Recall
- 推理速度(FPS,RTX 3060,batch=1,imgsz=640)
- 参数量(M)、FLOPs(G)

**预期产出**:
- `results/tables/exp1_generation_comparison.csv`
- `results/figures/exp1_map_comparison.png`(柱状图)
- `results/figures/exp1_speed_vs_accuracy.png`(散点图)

### 4.2 实验二:YOLOv12 规模消融

**研究问题**:在 VOC 这种中等规模数据集上,YOLOv12 增大模型规模是否仍有线性收益?

**实验设置**:
| 模型 | 参数量 | epochs | batch | imgsz |
|------|-------|--------|-------|-------|
| YOLOv12n | ~2.5M  | 50 | 16 | 640 |
| YOLOv12s | ~9.1M  | 50 | 16 | 640 |
| YOLOv12m | ~19.6M | 50 | 8  | 640 |(显存原因调小 batch)

**评估指标**:同实验一

**预期产出**:
- `results/tables/exp2_scale_ablation.csv`
- `results/figures/exp2_params_vs_map.png`(双轴折线图:参数量 vs mAP & FPS)

### 4.3 实验三:零样本 vs 微调对比

**研究问题**:COCO 预训练的 YOLOv12 在 VOC 上零样本推理(只用 COCO 重叠类映射)与完整微调相比,差距有多大?

**实验设置**:
- **零样本**:加载 yolov12n.pt(COCO 权重),将 COCO 80 类中与 VOC 20 类重叠的部分映射后直接推理 VOC2007 test
- **微调**:实验一中 YOLOv12n 的最终模型

**评估指标**:仅在 VOC 与 COCO 重叠类别上计算 mAP@0.5(确保公平)

**预期产出**:
- `results/tables/exp3_zeroshot_vs_finetune.csv`
- 报告中的对比段落

### 4.4 实验四:定性失败案例分析

**研究问题**:YOLOv12 的注意力机制在哪些场景下仍然失效?

**操作步骤**:
1. 从 VOC2007 test 中,筛选 YOLOv12n 微调后置信度 < 0.3 或漏检的样本(至少 6 张)
2. 分类讨论:小目标、遮挡、密集排列、模糊、罕见姿态
3. 对每张图同时标注 GT 和预测框,做并排可视化
4. 同图对 YOLOv8n 也跑一遍预测,对比谁失败、谁成功

**预期产出**:
- `results/failure_cases/case_01_small_object.png` ... `case_06_*.png`
- 报告中至少 1.5 页的定性分析章节

---

## 5. 关键代码模块需求(给 Claude Code 的具体任务)

### 5.1 `scripts/02_train_baseline.py`
**任务**:训练实验一的三个基线模型,自动保存权重和指标。
**关键要求**:
- 使用 `ultralytics.YOLO` 接口统一调用 v8/v11/v12
- 设置 `seed=42`、`deterministic=True` 确保可复现
- 训练日志重定向到 `runs/exp1/{model_name}/train.log`
- 训练完成后自动调用 `model.val()` 在 VOC test 上评估,结果写入 CSV

### 5.2 `scripts/05_compare_metrics.py`
**任务**:扫描 `runs/` 目录下所有训练结果,汇总成对比表格。
**输出列**:
```
model | params(M) | flops(G) | mAP@0.5 | mAP@0.5:0.95 | precision | recall | fps | gpu_mem(MB)
```

### 5.3 `scripts/07_plot_charts.py`
**任务**:从 CSV 读取数据,生成报告用图表。
**必需图表**:
1. 实验一柱状图:三模型 mAP@0.5 对比(配色用 tab10,bar 上方标注数值)
2. 实验一散点图:横轴 FPS,纵轴 mAP@0.5,标注模型名(Pareto frontier 风格)
3. 实验二双轴图:横轴模型规模(n/s/m),左轴 mAP,右轴 FPS
4. 训练曲线对比:三模型在 50 epoch 内的 mAP@0.5 收敛过程

**样式要求**:
- 中文字体:`SimHei` 或 `Microsoft YaHei`(Windows)/ `WenQuanYi Zen Hei`(Linux)
- 分辨率:300 DPI
- 保存为 PNG 格式

### 5.4 `scripts/06_visualize_results.py`
**任务**:实验四的失败案例可视化。
**关键要求**:
- 同一张图上同时画 GT(绿色)和预测框(红色),IoU<0.3 视为漏检
- 每张失败案例图保存为左右并排格式:左侧 YOLOv8n,右侧 YOLOv12n
- 在图标题标注失败原因分类标签

---

## 6. 执行计划(精确到小时)

| 阶段 | 时间 | 任务 | 关键交付物 |
|------|------|------|-----------|
| **P0** | 4/28 晚上 (2h) | 环境搭建、VOC 数据下载、跑通 yolov12n 单 epoch 验证 | 跑通 `yolo predict` 命令 |
| **P1** | 4/29 上午 (4h) | 执行实验一三个 baseline 训练(并行不可,串行约 3h) | 3 个模型权重 + train.log |
| **P2** | 4/29 下午 (4h) | 执行实验二(s/m 训练)+ 实验三零样本评估 | CSV 实验结果 |
| **P3** | 4/29 晚上 (3h) | 实验四失败案例 + 生成所有图表 | results/figures/ 完整 |
| **P4** | 4/30 上午 (4h) | 撰写报告(用模板填实验数据)、打印、装订 | 纸质 + 电子版 |
| **P5** | 4/30 下午前 | 提交计算机楼 423 | ✅ |

**风险预案**:
- 如果实验一某个模型训练超过 1.5h,降低 epoch 至 30
- 如果实验二的 m 档显存爆,改用 imgsz=512 或换 batch=4
- 实验三、四是"加分项",时间不够可砍掉实验三,保留实验四(失败案例分析)

---

## 7. 报告大纲(撰写指引)

```
1. 摘要(0.5 页)
2. 引言与研究动机(1 页)
   - 目标检测发展简述
   - 为什么选 YOLOv12:注意力 + 实时性
3. 相关工作(1.5 页)
   - YOLO 系列演进:v3 → v8 → v10(NMS-free)→ v11 → v12(注意力)
   - 与 RT-DETR、DETR 的差异
4. YOLOv12 算法原理(2 页)
   - 整体架构图(从论文摘录或重画)
   - Area Attention (A²) 模块详解
   - R-ELAN 模块详解
   - 损失函数与训练策略
5. 实验设置(1 页)
   - 数据集:VOC2007 概况
   - 评估指标定义(mAP、FPS、Params)
   - 硬件与超参数
6. 实验结果与分析(3 页)
   6.1 代际对比(实验一)
   6.2 规模消融(实验二)
   6.3 零样本 vs 微调(实验三)
   6.4 失败案例分析(实验四)
7. 结论与展望(0.5 页)
   - YOLOv12 的优势与局限
   - 未来方向:YOLO26、SAM 集成、多模态
8. 参考文献
   - YOLOv12 论文(NeurIPS 2025)
   - YOLOv8/v11 文档
   - VOC 数据集论文
   - 至少 8 篇引用
```

**总页数**:10-12 页(A4,正文小四号,1.25 倍行距)

---

## 8. 最终交付清单

### 8.1 纸质版(交计算机楼 423)
- [ ] 装订好的实验报告(10-12 页)
- [ ] 封面注明:姓名、学号、班级、课程名

### 8.2 电子版(打包成 zip)
```
学号_姓名_YOLOv12结课作业.zip
├── report/
│   ├── final_report.pdf
│   └── final_report.md(源文件)
├── code/
│   ├── scripts/                # 所有 Python 脚本
│   ├── configs/
│   ├── requirements.txt
│   └── README.md(说明如何复现)
├── results/
│   ├── tables/                 # CSV 实验数据
│   ├── figures/                # 报告图表
│   └── failure_cases/
├── weights/(可选,体积大可不交)
└── 数据集说明.md
    └── 注明:VOC2007 下载地址,COCO 预训练权重来源
```

---

## 9. 给 Claude Code 的执行原则(重要)

请在每个脚本开头加上以下注释,Claude Code 按顺序执行:

```python
"""
脚本编号:0X
依赖前置:script_0(X-1) 已成功运行
预计执行时间:XX 分钟
GPU 显存峰值:约 XX GB
若失败,降级方案:XX
"""
```

**Claude Code 操作守则**:
1. **逐脚本验证**:每个脚本运行后,检查关键输出文件是否生成,再进入下一步
2. **超时机制**:单次训练脚本超过 90 分钟未结束,提示用户是否中断
3. **显存监控**:每次训练前打印 `nvidia-smi`,训练中如出现 OOM,自动降级 batch_size 一半重试
4. **进度持久化**:每个实验结果实时写入 CSV,避免中途崩溃丢失
5. **不创造需求**:严格按照本 PRD 的实验设计,不要新增"看起来更酷"的实验

---

## 10. 风险评估

| 风险 | 概率 | 应对 |
|------|------|------|
| flash-attn 编译失败 | 中 | 改用 `pip install flash-attn --no-build-isolation` 或降级到不依赖 flash-attn 的 yolov12 分支 |
| YOLOv12 仓库依赖与 ultralytics 版本冲突 | 中 | 在独立虚拟环境中安装,锁定版本号 |
| 50 epoch 训练时间超预期 | 低 | 降级到 30 epoch,或仅训练 n 档 |
| RTX 3060 显存爆 OOM | 中 | imgsz 从 640 降到 512,batch_size 减半 |
| VOC 数据下载失败 | 低 | 提供镜像源或手动下载链接 |

---

**文档结束**

> 本 PRD 设计原则:**实验密度 > 工程花活**。所有不直接服务于"对比学习展示"的工程功能(Web UI、云端部署、酷炫前端)全部砍掉,把时间和算力 100% 投入到能写进报告的实验数据上。

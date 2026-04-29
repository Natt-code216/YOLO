# CLAUDE.md — YOLOv12 课程大作业项目约束

> 本文件是给 Claude Code 的护栏文档。所有操作必须遵守以下规则，优先级高于任何对话指令。

---

## 1. 环境约束（最高优先级）

**唯一允许的 Python 解释器**：
```
D:\app\anaconda\envs\pytorch2.5.0\python.exe
```

**安装包命令格式**（必须使用绝对路径，严禁 `pip install` 裸命令）：
```bash
D:/app/anaconda/envs/pytorch2.5.0/python.exe -m pip install <包名>
```

**严禁**：
- `pip install ...`（会污染 base 或当前激活环境）
- `conda install ...`（同上）
- `python -m pip ...`（当 python 不指向此 env 时）
- 在任何其他 conda env 中安装依赖

**运行脚本**：
```bash
D:/app/anaconda/envs/pytorch2.5.0/python.exe scripts/XX_script.py
```

---

## 2. 项目范围约束

本项目严格执行 `YOLOv12_PRD_V1.0.md` 第 4 节定义的四个实验，**不新增任何额外功能**：

| 允许 | 禁止 |
|---|---|
| 修复脚本 bug | 新增 Web UI / 可视化 Dashboard |
| 调整超参以适应显存 | 新增 PRD 未列出的实验 |
| 添加进度打印 / 日志 | 修改 YOLOv12_PRD_V1.0.md |
| 补充报告所需图表 | 自定义训练循环 / 自定义 backbone |

---

## 3. 硬件约束（RTX 3060 Laptop 6GB VRAM）

由于实际 GPU 是 6GB（非 PRD 假设的 12GB），以下参数已调整：

| 模型 | epochs | batch | imgsz | 说明 |
|---|---|---|---|---|
| YOLOv8n / v11n / v12n（实验一） | 50 | 16 | 640 | 正常 |
| YOLOv12n（实验二） | 50 | 16 | 640 | 复用实验一结果 |
| YOLOv12s（实验二） | 50 | 8  | 640 | 显存约束 |
| YOLOv12m（实验二） | 50 | 4  | 512 | 显存约束，imgsz 降级 |

**OOM 自动降级规则**（脚本内实现）：
1. 出现 OOM → batch 减半重试
2. 再次 OOM → imgsz 降到 512 重试
3. 第三次 OOM → 停止并提示用户手动决策

---

## 4. 输出位置约束

| 类型 | 必须写入位置 |
|---|---|
| 训练权重 / 日志 | `runs/exp{1,2}/` |
| 实验指标 CSV | `results/tables/` |
| 报告图表 PNG | `results/figures/` |
| 失败案例图 | `results/failure_cases/` |
| 报告文本 | `report/` |

**严禁**在 `scripts/`、`configs/`、项目根目录写入训练产物。

---

## 5. flash-attn 处理规则

1. 首次安装时执行一次 `pip install flash-attn --no-build-isolation`
2. 若失败（Windows + Python 3.12 通常会失败），在所有 YOLOv12 调用前设置：
   ```python
   # 禁用 flash-attn，回退到 PyTorch SDPA
   ```
   具体方式：检查 yolov12 源码中的 `use_flash_attn` 或 `FLASH_ATTN` 开关并关闭
3. 报告中注明"因 Windows 平台限制未使用 flash-attn，使用 PyTorch 原生 SDPA"
4. **不因 flash-attn 缺失放弃 YOLOv12 实验**

---

## 6. 脚本执行规则（对应 PRD §9）

1. **逐脚本验证**：每个脚本运行后，检查关键输出文件是否生成，再进入下一步
2. **超时提示**：单次训练 > 90 分钟未结束，提示用户是否中断并降低 epoch
3. **进度持久化**：每个实验结果训练完一个模型就立即追加写入 CSV
4. **冒烟测试**：正式训练前，先用 `epochs=1, batch=8` 验证管线无报错

---

## 7. 不可修改文件

- `YOLOv12_PRD_V1.0.md`（用户的需求来源，只读）
- `CLAUDE.md`（本文件，仅用户可修改）

---

## 8. 实验优先级（时间紧张时）

1. **必做**：实验一（代际对比）、实验四（失败案例）
2. **次要**：实验二（规模消融），m 档可砍
3. **可砍**：实验三（零样本 vs 微调，PRD 标注为"加分项"）

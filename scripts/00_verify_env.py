"""
脚本编号: 00
依赖前置: 无（第一步）
预计执行时间: 2 分钟
GPU 显存峰值: 约 200 MB（仅推理一张图）
若失败，降级方案: 检查 CLAUDE.md 中的 pip 安装步骤
"""

import sys
import subprocess
import os

PYTHON = sys.executable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check(label, fn):
    try:
        result = fn()
        print(f"  [OK] {label}: {result}")
        return True
    except Exception as e:
        print(f"  [FAIL] {label}: {e}")
        return False


def main():
    print("=" * 60)
    print("环境验证 — YOLOv12 课程大作业")
    print("=" * 60)

    all_ok = True

    # 1. Python 版本
    all_ok &= check("Python 版本", lambda: sys.version.split()[0])

    # 2. PyTorch + CUDA
    import torch
    all_ok &= check("PyTorch 版本", lambda: torch.__version__)
    all_ok &= check("CUDA 可用", lambda: torch.cuda.is_available())
    if torch.cuda.is_available():
        all_ok &= check("GPU 名称", lambda: torch.cuda.get_device_name(0))
        all_ok &= check(
            "GPU 显存(GB)",
            lambda: round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        )

    # 3. flash-attn 状态
    try:
        from flash_attn.flash_attn_interface import flash_attn_func
        print("  [OK] flash-attn: 已安装")
    except ImportError:
        print("  [WARN] flash-attn: 未安装 — yolov12 将使用 PyTorch SDPA（性能略低，功能正常）")

    # 4. ultralytics / yolov12
    import ultralytics
    all_ok &= check("ultralytics 版本", lambda: ultralytics.__version__)

    # 5. 检查 yolov12 特有模块（AAttn = Area Attention）
    from ultralytics.nn.modules.block import AAttn
    all_ok &= check("yolov12 AAttn 模块", lambda: "AAttn 已加载")

    # 6. 其他依赖
    import cv2
    import pandas
    import seaborn
    import matplotlib
    all_ok &= check("opencv 版本", lambda: cv2.__version__)
    all_ok &= check("pandas 版本", lambda: pandas.__version__)
    all_ok &= check("seaborn 版本", lambda: seaborn.__version__)
    all_ok &= check("matplotlib 版本", lambda: matplotlib.__version__)

    # 7. GPU 当前空闲显存
    if torch.cuda.is_available():
        free_mb = (
            torch.cuda.get_device_properties(0).total_memory
            - torch.cuda.memory_allocated(0)
        ) / 1024**2
        print(f"  [INFO] GPU 当前可用显存: {free_mb:.0f} MB")

    # 8. nvidia-smi 快照
    print("\n--- nvidia-smi ---")
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,temperature.gpu",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10
        )
        print(" ", result.stdout.strip())
    except Exception:
        print("  [WARN] nvidia-smi 不可用")

    # 9. 目录结构验证
    print("\n--- 项目目录结构 ---")
    required_dirs = ["configs", "scripts", "runs", "results/tables",
                     "results/figures", "results/failure_cases", "report", "data"]
    for d in required_dirs:
        path = os.path.join(PROJECT_ROOT, d)
        status = "[OK]" if os.path.isdir(path) else "[MISSING]"
        print(f"  {status} {d}/")

    # 10. 冒烟测试：yolov8n predict（只下载权重，不训练）
    print("\n--- 冒烟测试: yolov8n predict ---")
    try:
        from ultralytics import YOLO
        import numpy as np
        model = YOLO("yolov8n.pt")
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        results = model.predict(dummy_img, verbose=False)
        print("  [OK] yolov8n predict 通过")
    except Exception as e:
        print(f"  [FAIL] yolov8n predict: {e}")
        all_ok = False

    # 11. 冒烟测试：yolov12n predict
    print("\n--- 冒烟测试: yolov12n predict ---")
    try:
        from ultralytics import YOLO
        import numpy as np
        model = YOLO("yolov12n.pt")
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        results = model.predict(dummy_img, verbose=False)
        print("  [OK] yolov12n predict 通过（使用 SDPA，无 flash-attn）")
    except Exception as e:
        print(f"  [FAIL] yolov12n predict: {e}")
        all_ok = False

    print("\n" + "=" * 60)
    if all_ok:
        print("验证结果: 全部通过 ✓ — 可进入阶段 1")
    else:
        print("验证结果: 存在失败项 ✗ — 请检查上述错误后重新运行")
    print("=" * 60)


if __name__ == "__main__":
    main()

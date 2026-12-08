# 布匹瑕疵检测 —— 提交推理程序说明

## 文件

| 文件 | 说明 |
|---|---|
| `infer.py` | 端到端推理程序（单文件，无本地依赖） |
| `best.pt` | YOLO26 检测模型（44 MB） |

## 环境

```bash
pip install ultralytics opencv-python numpy
```

依赖：Python 3.8+、PyTorch、ultralytics、opencv-python。GPU 非必需（自动回退 CPU，但速度慢）。

## 用法

```bash
# 单张图
python infer.py --weights best.pt --source /path/to/img.bmp

# 整个目录 + 保存结果 JSON + 可视化
python infer.py --weights best.pt --source /path/to/dir \
    --json results.json --save-vis --vis-dir vis

# 速度基准（赛题口径：预处理+推理+后处理全算）
python infer.py --weights best.pt --source /path/to/img.bmp --bench 200
```

## 输出格式

`--json` 会输出如下结构（原图坐标系）：

```json
{
  "model": "best.pt", "imgsz": 1024, "conf_thr": 0.05,
  "class_names": ["lj","bd","heidian","wy","zyc","zmty","cq","zj","bj",
                  "jt","yy","bmss","zy","pd","HD","cy","jiaodai"],
  "images": [{
    "file": "x.bmp", "width": 2048, "height": 2048,
    "time_ms": 13.5, "fps": 73.9,
    "detections": [
      {"bbox": [x1,y1,x2,y2], "score": 0.95, "class_id": 16, "class_name": "jiaodai"}
    ]
  }],
  "summary": {"n_images": 1, "mean_time_ms": 13.5, "fps": 73.9}
}
```

- `bbox` 为 `[x1, y1, x2, y2]` 原图像素坐标，已按置信度降序排列
- **默认 `--conf 0.05`**：刻意保留低分框，便于评测方自行选择置信度阈值
  （若需固定阈值，加 `--conf 0.25`）

## 速度实测（RTX 5090，单卡，含完整前后处理）

| 输入尺寸 | 均值 | 中位 | P95 |
|---|---|---|---|
| **1024×1024** | 13.53 ms → **73.9 fps** | 13.13 ms → 76.2 fps | 15.62 ms → 64.0 fps |
| 1280×1280 | 18.52 ms → 54.0 fps | 18.59 ms → 53.8 fps | 19.03 ms → 52.5 fps |

计时口径已按组委会答复执行：**从预处理到出结果的总耗时全部计入**（含图像解码、
letterbox、模型前向、NMS 后处理），基准已预热 20 次后连续计时 200 次。

> RTX 3080 上的实测数据待补（需在 3080 机器上运行同一条命令）。

## 类别顺序

推理输出的 `class_id` 与官方标注一致（0-based）：

```
0=lj  1=bd  2=heidian  3=wy  4=zyc  5=zmty  6=cq  7=zj  8=bj
9=jt  10=yy  11=bmss  12=zy  13=pd  14=HD  15=cy  16=jiaodai
```

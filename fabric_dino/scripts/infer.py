#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
布匹瑕疵检测 —— 端到端推理程序（提交用）

功能：读入原图 → 预处理 → 模型推理 → 后处理 → 输出缺陷框
      全流程计时，可直接用于「≥30fps @1024×1024」的速度测评。

用法：
    # 单张图
    python infer.py --weights best.pt --source /path/to/img.bmp

    # 整个目录 + 存 JSON + 存可视化
    python infer.py --weights best.pt --source /path/to/dir \
        --json results.json --save-vis --vis-dir vis

    # 速度基准（跑 200 次，输出平均 fps）
    python infer.py --weights best.pt --source /path/to/img.bmp --bench 200

输出 JSON 结构：
    {
      "model": "best.pt",
      "imgsz": 1024,
      "conf_thr": 0.05,
      "images": [
        {"file": "x.bmp", "width": 2048, "height": 2048,
         "time_ms": 14.8, "fps": 67.6,
         "detections": [{"bbox": [x1,y1,x2,y2], "score": 0.91,
                         "class_id": 3, "class_name": "wy"}]}
      ],
      "summary": {"n_images": 1, "mean_time_ms": 14.8, "fps": 67.6}
    }
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

# 官方 17 类（按 category_id 0..16 顺序）
CLASS_NAMES = [
    'lj', 'bd', 'heidian', 'wy', 'zyc', 'zmty', 'cq', 'zj', 'bj',
    'jt', 'yy', 'bmss', 'zy', 'pd', 'HD', 'cy', 'jiaodai',
]

IMG_EXTS = ('.bmp', '.jpg', '.jpeg', '.png', '.tif', '.tiff')


def list_images(src):
    """src 可以是图片路径或目录"""
    if os.path.isfile(src):
        return [src]
    if os.path.isdir(src):
        out = []
        for f in sorted(os.listdir(src)):
            if f.lower().endswith(IMG_EXTS):
                p = os.path.join(src, f)
                if os.path.isfile(p) or os.path.islink(p):
                    out.append(p)
        return out
    raise FileNotFoundError("找不到输入：%s" % src)


def draw(image, dets, class_names):
    vis = image.copy()
    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d['bbox']]
        color = (0, 200, 0) if d['score'] >= 0.5 else (0, 165, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        tag = "%s %.2f" % (d['class_name'], d['score'])
        cv2.putText(vis, tag, (x1, max(14, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return vis


def main():
    ap = argparse.ArgumentParser(description="布匹瑕疵检测端到端推理")
    ap.add_argument('--weights', required=True, help='模型权重 .pt')
    ap.add_argument('--source', required=True, help='图片路径或目录')
    ap.add_argument('--imgsz', type=int, default=1024, help='网络输入尺寸（默认 1024）')
    ap.add_argument('--conf', type=float, default=0.05,
                    help='置信度阈值（默认 0.05，保留低分框便于评测方自行定阈值）')
    ap.add_argument('--iou', type=float, default=0.5, help='NMS IoU 阈值')
    ap.add_argument('--max-det', type=int, default=300, help='每图最大检测数')
    ap.add_argument('--device', default='', help='如 cuda:0 / cpu，留空自动')
    ap.add_argument('--json', default=None, help='结果 JSON 输出路径')
    ap.add_argument('--save-vis', action='store_true', help='保存可视化图')
    ap.add_argument('--vis-dir', default='vis', help='可视化输出目录')
    ap.add_argument('--bench', type=int, default=0,
                    help='速度基准模式：重复推理 N 次（含完整前后处理）')
    ap.add_argument('--bench-warmup', type=int, default=20, help='基准预热次数')
    args = ap.parse_args()

    # 延迟导入，便于先给出友好报错
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as e:
        print("缺少依赖：%s\n请先 pip install ultralytics" % e)
        sys.exit(1)

    device = args.device
    if not device:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    print("加载模型：%s" % args.weights)
    model = YOLO(args.weights)
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    if len(names) != len(CLASS_NAMES):
        print("警告：模型类别数 %d 与官方 17 类不一致，将使用模型自带类名" % len(names))
        class_names = [names[i] for i in range(len(names))]
    else:
        class_names = CLASS_NAMES

    images = list_images(args.source)
    print("设备：%s | 输入尺寸：%d | 待处理 %d 张 | conf=%.2f" %
          (device, args.imgsz, len(images), args.conf))

    if args.save_vis:
        os.makedirs(args.vis_dir, exist_ok=True)

    # ---------------- 速度基准模式 ----------------
    if args.bench > 0:
        img0 = cv2.imread(images[0])
        if img0 is None:
            print("读图失败：%s" % images[0])
            sys.exit(1)
        print("预热 %d 次..." % args.bench_warmup)
        for _ in range(args.bench_warmup):
            model.predict(img0, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                          max_det=args.max_det, device=device, verbose=False)
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        times = []
        print("计时 %d 次（含读图以外的前后处理全流程）..." % args.bench)
        for _ in range(args.bench):
            t0 = time.perf_counter()
            model.predict(img0, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                          max_det=args.max_det, device=device, verbose=False)
            if device.startswith('cuda'):
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        times = np.array(times)
        print()
        print("=" * 56)
        print("端到端推理基准（模型前向 + 预处理 + NMS 后处理）")
        print("  均值 %.2f ms  →  %.1f fps" % (times.mean(), 1000.0 / times.mean()))
        print("  中位 %.2f ms  →  %.1f fps" % (np.median(times), 1000.0 / np.median(times)))
        print("  P95  %.2f ms  →  %.1f fps" % (np.percentile(times, 95),
                                               1000.0 / np.percentile(times, 95)))
        print("  最快 %.2f ms / 最慢 %.2f ms" % (times.min(), times.max()))
        print("=" * 56)
        return

    # ---------------- 常规推理 ----------------
    results = []
    for p in images:
        t0 = time.perf_counter()
        img = cv2.imread(p)
        if img is None:
            print("跳过（读图失败）：%s" % p)
            continue
        H, W = img.shape[:2]

        r = model.predict(img, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                          max_det=args.max_det, device=device, verbose=False)[0]

        dets = []
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), sc, ci in zip(xyxy, confs, clss):
                dets.append(dict(bbox=[float(x1), float(y1), float(x2), float(y2)],
                                 score=float(sc),
                                 class_id=int(ci),
                                 class_name=class_names[ci] if ci < len(class_names) else str(ci)))
        dets.sort(key=lambda d: -d['score'])

        if device.startswith('cuda'):
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0

        results.append(dict(file=os.path.basename(p), width=W, height=H,
                            time_ms=round(dt, 2), fps=round(1000.0 / dt, 2),
                            detections=dets))

        if args.save_vis:
            cv2.imwrite(os.path.join(args.vis_dir, os.path.basename(p)),
                        draw(img, dets, class_names))

        print("%-46s %4dx%-5d  %3d 框  %6.1f ms" %
              (os.path.basename(p)[:46], W, H, len(dets), dt))

    if not results:
        print("没有处理任何图片")
        sys.exit(1)

    mt = float(np.mean([r['time_ms'] for r in results]))
    summary = dict(n_images=len(results), mean_time_ms=round(mt, 2),
                   fps=round(1000.0 / mt, 2))
    print()
    print("共 %d 张 | 平均 %.2f ms/张 → %.1f fps" %
          (summary['n_images'], summary['mean_time_ms'], summary['fps']))

    if args.json:
        payload = dict(model=os.path.basename(args.weights), imgsz=args.imgsz,
                       conf_thr=args.conf, iou_thr=args.iou,
                       class_names=class_names,
                       images=results, summary=summary)
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, separators=(',', ':'))
        print("结果已保存：%s" % args.json)


if __name__ == '__main__':
    main()

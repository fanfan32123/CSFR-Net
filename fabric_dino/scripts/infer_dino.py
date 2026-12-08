#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
布匹瑕疵检测 —— DINO-R50 端到端推理程序（部署用）

与 YOLO 侧的 scripts/infer.py **接口与输出格式完全一致**，便于双部署侧共用同一套
评测/集成代码：读原图 → 预处理 → 前向 → 后处理（解码+NMS）→ 输出缺陷框，全流程计时。

用法（在 fabric_dino/ 下）：
    export PYTHONPATH=$PWD
    export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

    # 单张 / 目录
    python scripts/infer_dino.py \
        --config mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v25_coco1280.py \
        --checkpoint work_dirs/dino_fabric_v25_coco1280/best_coco_bbox_mAP_50_epoch_23.pth \
        --source data/fabric_coco_official/test --json out.json

    # 半精度 + 指定输入尺寸
    python scripts/infer_dino.py ... --imgsz 1280 --fp16

    # 速度基准（预热 20 次后计时 200 次）
    python scripts/infer_dino.py ... --source a.bmp --bench 200

输出 JSON 结构与 infer.py 一致：
    {"model":..., "imgsz":..., "conf_thr":..., "images":[{...}], "summary":{...}}
"""
import argparse
import json
import os
import sys
import time

import numpy as np

CLASS_NAMES = [
    'lj', 'bd', 'heidian', 'wy', 'zyc', 'zmty', 'cq', 'zj', 'bj',
    'jt', 'yy', 'bmss', 'zy', 'pd', 'HD', 'cy', 'jiaodai',
]

IMG_EXTS = ('.bmp', '.jpg', '.jpeg', '.png', '.tif', '.tiff')


def list_images(src):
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


def set_input_size(cfg, imgsz):
    """把所有 Resize 节点改成 (imgsz, imgsz) 且不保持长宽比，与测速口径一致。"""
    n = 0
    for key in ['test_pipeline', 'val_pipeline']:
        pipe = cfg.get(key, None)
        if pipe:
            for t in pipe:
                if t['type'] == 'Resize':
                    t['scale'] = (imgsz, imgsz)
                    t['keep_ratio'] = False
                    n += 1
    for dl in ['test_dataloader', 'val_dataloader']:
        d = cfg.get(dl, None)
        if d and 'dataset' in d and 'pipeline' in d['dataset']:
            for t in d['dataset']['pipeline']:
                if t.get('type') == 'Resize':
                    t['scale'] = (imgsz, imgsz)
                    t['keep_ratio'] = False
                    n += 1
    if n == 0:
        print("警告：配置里没有找到 Resize 节点，--imgsz 未生效")


def main():
    ap = argparse.ArgumentParser(description="DINO-R50 端到端推理（部署用）")
    ap.add_argument('--config', required=True, help='mmdet 配置 .py')
    ap.add_argument('--checkpoint', required=True, help='训练权重 .pth')
    ap.add_argument('--source', required=True, help='图片路径或目录')
    ap.add_argument('--imgsz', type=int, default=1024, help='网络输入尺寸（默认 1024）')
    ap.add_argument('--conf', type=float, default=0.05, help='置信度阈值（默认 0.05）')
    ap.add_argument('--fp16', action='store_true', help='开启半精度推理')
    ap.add_argument('--device', default='cuda:0', help='cuda:0 / cpu')
    ap.add_argument('--json', default=None, help='结果 JSON 输出路径')
    ap.add_argument('--bench', type=int, default=0, help='速度基准：重复推理 N 次')
    ap.add_argument('--bench-warmup', type=int, default=20, help='基准预热次数')
    args = ap.parse_args()

    try:
        import torch
        import mmcv
        from mmengine.config import Config
        from mmdet.apis import init_detector, inference_detector
    except ImportError as e:
        print("缺少依赖：%s\n请先按 README §1 安装 DINO 侧环境" % e)
        sys.exit(1)

    cfg = Config.fromfile(args.config)
    set_input_size(cfg, args.imgsz)

    print("加载模型：%s" % args.checkpoint)
    model = init_detector(cfg, args.checkpoint, device=args.device)
    classes = model.dataset_meta.get('classes', CLASS_NAMES) if model.dataset_meta else CLASS_NAMES

    images = list_images(args.source)
    print("设备：%s | 输入尺寸：%d | fp16：%s | 待处理 %d 张 | conf=%.2f"
          % (args.device, args.imgsz, args.fp16, len(images), args.conf))

    def run(img):
        with torch.autocast('cuda', enabled=args.fp16 and args.device.startswith('cuda')):
            return inference_detector(model, img)

    def to_dets(res):
        dets = []
        bboxes = res.pred_instances.bboxes
        scores = res.pred_instances.scores
        labels = res.pred_instances.labels
        if len(scores) == 0:
            return dets
        b = bboxes.cpu().numpy()
        s = scores.cpu().numpy()
        l = labels.cpu().numpy().astype(int)
        keep = s >= args.conf
        for (x1, y1, x2, y2), sc, ci in zip(b[keep], s[keep], l[keep]):
            dets.append(dict(bbox=[float(x1), float(y1), float(x2), float(y2)],
                             score=float(sc),
                             class_id=int(ci),
                             class_name=classes[ci] if ci < len(classes) else str(ci)))
        dets.sort(key=lambda d: -d['score'])
        return dets

    # ---------------- 速度基准 ----------------
    if args.bench > 0:
        img0 = mmcv.imread(images[0])
        if img0 is None:
            print("读图失败：%s" % images[0])
            sys.exit(1)
        print("预热 %d 次..." % args.bench_warmup)
        for _ in range(args.bench_warmup):
            run(img0)
        torch.cuda.synchronize() if args.device.startswith('cuda') else None
        if args.device.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats()
        times = []
        print("计时 %d 次（含预处理与后处理全流程）..." % args.bench)
        for _ in range(args.bench):
            t0 = time.perf_counter()
            run(img0)
            if args.device.startswith('cuda'):
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        times = np.array(times)
        mem = (torch.cuda.max_memory_allocated() / 1024 ** 2) if args.device.startswith('cuda') else 0
        print()
        print("=" * 56)
        print("端到端推理基准（预处理 + 前向 + 后处理）")
        print("  均值 %.2f ms  →  %.1f fps" % (times.mean(), 1000.0 / times.mean()))
        print("  中位 %.2f ms  →  %.1f fps" % (np.median(times), 1000.0 / np.median(times)))
        print("  P95  %.2f ms  →  %.1f fps" % (np.percentile(times, 95),
                                               1000.0 / np.percentile(times, 95)))
        print("  峰值显存 %.0f MB" % mem)
        print("=" * 56)
        return

    # ---------------- 常规推理 ----------------
    results = []
    for p in images:
        t0 = time.perf_counter()
        img = mmcv.imread(p)
        if img is None:
            print("跳过（读图失败）：%s" % p)
            continue
        H, W = img.shape[:2]
        dets = to_dets(run(img))
        if args.device.startswith('cuda'):
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        results.append(dict(file=os.path.basename(p), width=int(W), height=int(H),
                            time_ms=round(dt, 2), fps=round(1000.0 / dt, 2),
                            detections=dets))
        print("%-46s %4dx%-5d  %3d 框  %6.1f ms" %
              (os.path.basename(p)[:46], W, H, len(dets), dt))

    if not results:
        print("没有处理任何图片")
        sys.exit(1)

    mt = float(np.mean([r['time_ms'] for r in results]))
    summary = dict(n_images=len(results), mean_time_ms=round(mt, 2), fps=round(1000.0 / mt, 2))
    print()
    print("共 %d 张 | 平均 %.2f ms/张 → %.1f fps" %
          (summary['n_images'], summary['mean_time_ms'], summary['fps']))

    if args.json:
        payload = dict(model=os.path.basename(args.checkpoint), imgsz=args.imgsz,
                       conf_thr=args.conf, fp16=bool(args.fp16),
                       class_names=list(classes), images=results, summary=summary)
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, separators=(',', ':'))
        print("结果已保存：%s" % args.json)


if __name__ == '__main__':
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Visualize DINO predictions on a few val images (run inside the mmdetection env).

Usage (from fabric_dino/, with mmdetection installed):
  python scripts/infer_demo.py ^
      --config mmdetection/configs/dino/custom_dino_r50_4scale_fabric.py ^
      --checkpoint work_dirs/dino_fabric/best_coco_bbox_mAP_epoch_24.pth ^
      --src data/fabric_coco/val ^
      --out outputs/preview ^
      --num 8 --score-thr 0.3
"""
import argparse
import os
import glob

from mmdet.apis import init_detector, inference_detector
from mmdet.visualization import DetLocalVisualizer
import mmcv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--src", default="data/fabric_coco/val")
    ap.add_argument("--out", default="outputs/preview")
    ap.add_argument("--num", type=int, default=8)
    ap.add_argument("--score-thr", type=float, default=0.3)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    from mmengine.config import Config
    cfg = Config.fromfile(args.config)
    model = init_detector(cfg, args.checkpoint, device=args.device)
    visualizer = DetLocalVisualizer()
    visualizer.dataset_meta = model.dataset_meta
    os.makedirs(args.out, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.src, "*.jpg")) +
                   glob.glob(os.path.join(args.src, "*.bmp")))[:args.num]
    for fp in files:
        result = inference_detector(model, fp)
        img = mmcv.imread(fp)
        out_file = os.path.join(args.out, os.path.basename(fp))
        visualizer.add_datasample(
            "result", img, data_sample=result,
            draw_gt=False, show=False,
            out_file=out_file, pred_score_thr=args.score_thr)
        print("saved", out_file)
    print(f"done. {len(files)} images -> {args.out}")


if __name__ == "__main__":
    main()

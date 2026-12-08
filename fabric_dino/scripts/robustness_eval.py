# -*- coding: utf-8 -*-
"""鲁棒性评测：对测试集施加图像质量退化，量化部署模型（YOLO26）的性能保持能力。

动机：决赛为组委会私有测试集，采集条件（光照、对焦、压缩）可能与训练数据不同。
      本实验测"输入质量下降时检出率掉多少"，是泛化能力的直接证据。

退化条件（9 种，全部在推理前实时施加，不落盘）：
  clean       对照
  noise_15/30 高斯噪声 σ=15 / 30
  blur_5/11   高斯模糊核 5×5 / 11×11
  bright_0.6  亮度 ×0.6（偏暗）
  bright_1.5  亮度 ×1.5（过曝）
  jpeg_30     JPEG 质量 30
  contrast_0.6 对比度 ×0.6（低对比）

输出：<out_dir>/rob_<cond>.pkl —— mmdet raw.pkl 格式，可直接用
      sweep_competition_metrics.py / metric_variants.py 评测。

用法：
  CUDA_VISIBLE_DEVICES=0 python robustness_eval.py <weights> <gt.json> <img_dir> <out_dir> [imgsz]
"""
import json
import os
import pickle
import sys

import cv2
import numpy as np
import torch
from ultralytics import YOLO

W = sys.argv[1]
GT_JSON = sys.argv[2]
IMG_DIR = sys.argv[3]
OUT_DIR = sys.argv[4]
IMGSZ = int(sys.argv[5]) if len(sys.argv) > 5 else 1024

DEFAULT_CONDS = ['clean', 'noise_15', 'noise_30', 'blur_5', 'blur_11',
                 'bright_0.6', 'bright_1.5', 'jpeg_30', 'contrast_0.6']
# 可用环境变量 ROB_CONDS 指定只跑部分条件，如 ROB_CONDS=clean,noise_30
CONDS = os.environ.get('ROB_CONDS', ','.join(DEFAULT_CONDS)).split(',')

rng = np.random.default_rng(20261008)


def degrade(img, kind):
    if kind == 'clean':
        return img
    if kind.startswith('noise_'):
        sigma = float(kind.split('_')[1])
        n = rng.normal(0, sigma, img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    if kind.startswith('blur_'):
        k = int(kind.split('_')[1])
        return cv2.GaussianBlur(img, (k, k), 0)
    if kind.startswith('bright_'):
        f = float(kind.split('_')[1])
        return np.clip(img.astype(np.float32) * f, 0, 255).astype(np.uint8)
    if kind.startswith('contrast_'):
        f = float(kind.split('_')[1])
        m = img.mean()
        return np.clip((img.astype(np.float32) - m) * f + m, 0, 255).astype(np.uint8)
    if kind.startswith('jpeg_'):
        q = int(kind.split('_')[1])
        ok, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)
    raise ValueError(kind)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    gt = json.load(open(GT_JSON))
    by_name = {im['file_name']: im['id'] for im in gt['images']}
    files = [f for f in sorted(os.listdir(IMG_DIR)) if f in by_name]
    print('测试图 %d 张，退化条件 %d 种' % (len(files), len(CONDS)))

    model = YOLO(W)
    for cond in CONDS:
        out = os.path.join(OUT_DIR, 'rob_%s.pkl' % cond)
        if os.path.exists(out):
            print('[skip] %s' % cond)
            continue
        dets = []
        for f in files:
            img = cv2.imread(os.path.join(IMG_DIR, f))
            img = degrade(img, cond)
            res = model.predict(img, imgsz=IMGSZ, device='cuda:0', verbose=False,
                                conf=0.001, max_det=300)[0]
            if res.boxes is None:
                b = torch.zeros((0, 4))
                s = torch.zeros((0,))
                l = torch.zeros((0,), dtype=torch.long)
            else:
                b = res.boxes.xyxy.cpu().float()
                s = res.boxes.conf.cpu().float()
                l = res.boxes.cls.cpu().long()
            dets.append(dict(img_id=int(by_name[f]),
                             pred_instances=dict(bboxes=b, scores=s, labels=l)))
        with open(out, 'wb') as fh:
            pickle.dump(dets, fh)
        print('[done ] %s' % cond)


if __name__ == '__main__':
    main()

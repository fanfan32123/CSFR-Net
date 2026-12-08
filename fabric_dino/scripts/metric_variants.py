# -*- coding: utf-8 -*-
"""口径对照：同一份预测在不同评测口径下的真实指标（每个口径的定义写清楚）。

⚠️ 背景：`eval_all_metrics.py` 的 image_level() 只按 IoU 匹配、**未校验类别**，
   算出的其实是"不分类的实例召回"，不能当作图像级 mAP/检出率使用。
   本脚本给出三个定义明确的口径。

用法：python metric_variants.py <GT.json> <pred.pkl> [conf]
"""
import json
import pickle
import sys

import numpy as np
import torch

GT = sys.argv[1]
PRED = sys.argv[2]
CONF = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
IOUS = [0.50, 0.75, 0.80]

gt = json.load(open(GT))
gt_by_img = {}
for a in gt['annotations']:
    x, y, w, h = a['bbox']
    gt_by_img.setdefault(a['image_id'], []).append(
        [int(a['category_id']), [x, y, x + w, y + h], False])
n_gt = sum(len(v) for v in gt_by_img.values())
n_pairs = len({(iid, g[0]) for iid, v in gt_by_img.items() for g in v})


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


with open(PRED, 'rb') as f:
    raw = pickle.load(f)
dets = []
for e in raw:
    pi = e['pred_instances']
    b = torch.as_tensor(pi['bboxes']).reshape(-1, 4).cpu().float().numpy()
    s = torch.as_tensor(pi['scores']).cpu().float().numpy().ravel()
    lb = torch.as_tensor(pi['labels']).cpu().long().numpy().ravel()
    for box, sc, l in zip(b, s, lb):
        if sc >= CONF:
            dets.append((int(e['img_id']), int(l), [float(v) for v in box], float(sc)))
dets.sort(key=lambda x: -x[3])

print('预测 %d 框（conf>=%.2f） | GT %d 框 / %d 图 / %d 个(图,类)组合'
      % (len(dets), CONF, n_gt, len(gt_by_img), n_pairs))
print()
print('%-11s | %-28s | %-28s | %s' %
      ('IoU 阈值', '实例级检出率（按类匹配）', '图像级检出率（图×类）', '未分类实例召回*'))
print('-' * 104)
for thr in IOUS:
    for v in gt_by_img.values():
        for g in v:
            g[2] = False
    # 实例级：每个 GT 框被"同类"预测框命中（贪心，按分数降序）
    for iid, cls, box, sc in dets:
        for g in gt_by_img.get(iid, []):
            if g[2] or g[0] != cls:
                continue
            if iou(box, g[1]) >= thr:
                g[2] = True
                break
    inst = sum(1 for v in gt_by_img.values() for g in v if g[2])
    pairs = {}
    for iid, v in gt_by_img.items():
        for g in v:
            pairs.setdefault((iid, g[0]), []).append(g)
    hitp = sum(1 for k, gs in pairs.items() if any(g[2] for g in gs))
    # 未分类实例召回（= 旧脚本 image_level 的口径，仅 IoU 匹配）
    for v in gt_by_img.values():
        for g in v:
            g[2] = False
    for iid, cls, box, sc in dets:
        for g in gt_by_img.get(iid, []):
            if g[2]:
                continue
            if iou(box, g[1]) >= thr:
                g[2] = True
                break
    nocls = sum(1 for v in gt_by_img.values() for g in v if g[2])
    print('%-11.2f | %6.3f (%3d/%3d)            | %6.3f (%3d/%3d)            | %6.3f'
          % (thr, inst / n_gt, inst, n_gt, hitp / n_pairs, hitp, n_pairs, nocls / n_gt))
print('-' * 104)
print('* 未分类实例召回 = 只按位置匹配、不检查类别的口径（旧脚本 image_level() 的实际行为），')
print('  数值偏高，不能与按类匹配的指标并列比较。')

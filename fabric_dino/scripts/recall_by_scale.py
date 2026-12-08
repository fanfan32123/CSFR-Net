# -*- coding: utf-8 -*-
"""按目标尺度段统计检出率：验证"大目标反而漏检"这一反常现象。

用法：python recall_by_scale.py <GT.json> <pred.pkl> [--conf 0.30]
"""
import json
import pickle
import sys

import numpy as np
import torch

GT = sys.argv[1]
PRED = sys.argv[2]
CONF = 0.30
for i, a in enumerate(sys.argv):
    if a == '--conf':
        CONF = float(sys.argv[i + 1])
MATCH_IOU = 0.5

gt = json.load(open(GT))
names = {int(c['id']): c['name'] for c in gt['categories']}
gt_by_img = {}
for a in gt['annotations']:
    x, y, w, h = a['bbox']
    gt_by_img.setdefault(a['image_id'], []).append(
        [int(a['category_id']), [x, y, x + w, y + h], False])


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

for iid, cls, box, sc in sorted(dets, key=lambda x: -x[3]):
    for g in gt_by_img.get(iid, []):
        if g[2] or g[0] != cls:
            continue
        if iou(box, g[1]) >= MATCH_IOU:
            g[2] = True
            break

BINS = [(0, 20), (20, 40), (40, 60), (60, 100), (100, 200), (200, 1e9)]
print('conf=%.2f, IoU>=%.1f' % (CONF, MATCH_IOU))
print()
print('%-9s | ' % '全局' + ' | '.join(
    '%7s' % ('%g-%g' % (a, b) if b < 1e9 else '>%g' % a) for a, b in BINS))
print('-' * 78)


def row(tag, items):
    cells = []
    for lo, hi in BINS:
        sub = [g for g in items if lo <= np.sqrt(
            (g[1][2] - g[1][0]) * (g[1][3] - g[1][1])) < hi]
        if not sub:
            cells.append('   —   ')
            continue
        hit = sum(1 for g in sub if g[2])
        cells.append('%3d/%-3d' % (hit, len(sub)))
    print('%-9s | ' % tag + ' | '.join(cells))


allg = [g for v in gt_by_img.values() for g in v]
row('全部', allg)
print('-' * 78)
for cid, nm in sorted(names.items(), key=lambda kv: kv[1]):
    items = [g for g in allg if g[0] == cid]
    if items:
        row(nm, items)

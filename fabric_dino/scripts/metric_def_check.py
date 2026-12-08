# 检出率口径敏感性分析：同一个模型，不同匹配标准下指标差多少
# 用法（fabric_dino/ 下）：
#   python scripts/metric_def_check.py <gt_json> <pkl>
import json
import pickle
import sys

import numpy as np
import torch

GT_JSON = sys.argv[1]
PKL = sys.argv[2]
NMS_IOU = 0.5

gt = json.load(open(GT_JSON))
gt_by_img = {}
for a in gt['annotations']:
    x, y, w, h = a['bbox']
    gt_by_img.setdefault(a['image_id'], []).append(dict(cls=a['category_id'], box=[x, y, x + w, y + h]))
n_gt = sum(len(v) for v in gt_by_img.values())

raw = pickle.load(open(PKL, 'rb'))
dets = []
for e in raw:
    if isinstance(e, tuple):
        iid, c, box, sc = e
        dets.append((int(iid), int(c), [float(v) for v in box], float(sc)))
    else:
        pi = e['pred_instances']
        b = torch.as_tensor(pi['bboxes']).reshape(-1, 4).cpu().float().numpy()
        s = torch.as_tensor(pi['scores']).cpu().float().numpy().ravel()
        l = torch.as_tensor(pi['labels']).cpu().long().numpy().ravel()
        for (x1, y1, x2, y2), sc, lb in zip(b, s, l):
            dets.append((int(e['img_id']), int(lb), [float(x1), float(y1), float(x2), float(y2)], float(sc)))


def nms_fast(boxes, scores):
    b = np.asarray(boxes, dtype=np.float32)
    order = np.argsort(-np.asarray(scores, dtype=np.float32))
    b = b[order]
    keep = []
    while len(b):
        x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        area = (x2 - x1) * (y2 - y1)
        keep.append(int(order[0]))
        if len(b) == 1:
            break
        xx1 = np.maximum(x1[0], x1[1:])
        yy1 = np.maximum(y1[0], y1[1:])
        xx2 = np.minimum(x2[0], x2[1:])
        yy2 = np.minimum(y2[0], y2[1:])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        ov = inter / (area[0] + area[1:] - inter + 1e-6)
        idx = np.where(ov < NMS_IOU)[0] + 1
        b = b[idx]
        order = order[idx]
    return keep


kept = []
by_img = {}
for d in dets:
    by_img.setdefault(d[0], {}).setdefault(d[1], []).append(d)
for iid, pc in by_img.items():
    for c, ds in pc.items():
        for i in nms_fast([x[2] for x in ds], [x[3] for x in ds]):
            kept.append(ds[i])
print('NMS 后 %d 框，GT %d 框' % (len(kept), n_gt))


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def center_in(p, g):
    cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
    return g[0] <= cx <= g[2] and g[1] <= cy <= g[3]


def evaluate(thr, mode):
    tp = mis = fp = 0
    used = {}
    for d in sorted([x for x in kept if x[3] >= thr], key=lambda x: -x[3]):
        iid, c, box, sc = d
        gts = gt_by_img.get(iid, [])
        bi, bv = -1, 0
        for i, g in enumerate(gts):
            if (iid, i) in used:
                continue
            if mode == 'center':
                v = 1.0 if center_in(box, g['box']) else 0.0
            elif mode == 'any':
                v = 1.0 if iou(box, g['box']) > 0 else 0.0
            else:
                v = iou(box, g['box'])
            if v > bv:
                bi, bv = i, v
        if mode in ('center', 'any'):
            ok = bv > 0
        else:
            ok = bv >= float(mode)
        if ok and bi >= 0:
            g = gts[bi]
            used[(iid, bi)] = 1
            if g['cls'] == c:
                tp += 1
            else:
                mis += 1
        else:
            fp += 1
    rec = tp / max(n_gt, 1)
    prec = tp / max(tp + mis + fp, 1)
    return rec, prec, 2 * prec * rec / max(prec + rec, 1e-9), mis, fp


print()
print('%-28s %-8s %8s %8s %8s' % ('匹配口径', '阈值', '检出率R', '精确率P', 'F1'))
for mode, label in [('0.5', 'IoU>=0.5（当前口径）'), ('0.3', 'IoU>=0.3'), ('0.1', 'IoU>=0.1'),
                    ('any', '只要有重叠'), ('center', '中心点落在GT内')]:
    for thr in [0.35, 0.05]:
        r, p, f, mis, fp = evaluate(thr, mode)
        print('%-28s %-8.2f %8.3f %8.3f %8.3f' % (label, thr, r, p, f))

# 图像级：只看这张图有没有检到该类缺陷，不看框位置
print()
print('图像级（每图每类只要命中一次就算检出，不管框在哪）:')
for thr in [0.35, 0.05]:
    hit = tot = 0
    pairs = {}
    for iid, gts in gt_by_img.items():
        for g in gts:
            pairs.setdefault((iid, g['cls']), 0)
            pairs[(iid, g['cls'])] += 1
    predset = set()
    for d in kept:
        if d[3] >= thr:
            predset.add((d[0], d[1]))
    for (iid, c) in pairs:
        tot += 1
        if (iid, c) in predset:
            hit += 1
    print('  阈值 %.2f  图像级检出率 %.3f（%d/%d）' % (thr, hit / max(tot, 1), hit, tot))

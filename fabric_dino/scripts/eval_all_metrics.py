# 多口径评测表 —— 一份预测，输出所有可能的口径
#
# 用途：赛题「缺陷检出率≥95% / 过检率≤5% / 误检率≤5%」的评测口径尚未确定
#       （框级 vs 图像级？IoU 阈值多少？），本脚本一次性给出全部口径的数字，
#       无论组委会采用哪种都能对上。
#
# 用法：python eval_all_metrics.py <GT.json> <pred.pkl 或 pred.coco.json>
import json
import os
import pickle
import sys

import numpy as np
import torch

GT = sys.argv[1]
PRED = sys.argv[2]

IOU_LIST = [0.50, 0.75, 0.80]
SCORE_THRS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70]

gt = json.load(open(GT))
NAMES = [c['name'] for c in sorted(gt['categories'], key=lambda c: c['id'])]
NC = len(NAMES)

gt_by_img = {}
for a in gt['annotations']:
    x, y, w, h = a['bbox']
    gt_by_img.setdefault(a['image_id'], []).append((a['category_id'], (x, y, x + w, y + h)))
n_gt = sum(len(v) for v in gt_by_img.values())
n_img = len(gt['images'])


def load_pred(p):
    """支持 mmdet pkl 和 COCO json 两种格式"""
    if p.endswith('.json'):
        dets = json.load(open(p))
        return [(d['image_id'], d['category_id'],
                 d['bbox'][0], d['bbox'][1],
                 d['bbox'][0] + d['bbox'][2], d['bbox'][1] + d['bbox'][3],
                 d['score']) for d in dets]
    with open(p, 'rb') as f:
        raw = pickle.load(f)
    out = []
    for e in raw:
        pi = e['pred_instances']
        b = torch.as_tensor(pi['bboxes']).reshape(-1, 4).cpu().float().numpy()
        s = torch.as_tensor(pi['scores']).cpu().float().numpy().ravel()
        l = torch.as_tensor(pi['labels']).cpu().long().numpy().ravel()
        for (x1, y1, x2, y2), sc, lb in zip(b, s, l):
            out.append((int(e['img_id']), int(lb), float(x1), float(y1),
                        float(x2), float(y2), float(sc)))
    return out


DETS = sorted(load_pred(PRED), key=lambda d: -d[6])


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def box_level(iou_thr, score_thr):
    used = {}
    tp = mis = fp = 0
    for iid, c, x1, y1, x2, y2, sc in DETS:
        if sc < score_thr:
            break
        box = (x1, y1, x2, y2)
        gts = gt_by_img.get(iid, [])
        best_i, best_v = -1, 0.0
        for i, (gc, gb) in enumerate(gts):
            if (iid, i) in used:
                continue
            v = iou(box, gb)
            if v > best_v:
                best_i, best_v = i, v
        if best_v >= iou_thr:
            used[(iid, best_i)] = 1
            if gts[best_i][0] == c:
                tp += 1
            else:
                mis += 1
        else:
            fp += 1
    fn = n_gt - tp - mis
    rec = tp / max(n_gt, 1)
    prec = tp / max(tp + mis + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    over = (mis + fp) / max(tp + mis + fp, 1)     # 过检率
    mrate = mis / max(tp + mis, 1)                # 误检率
    return tp, mis, fp, fn, rec, prec, f1, over, mrate


def image_level(iou_thr, score_thr):
    """图像级：每张图每类，只要有命中就算该图该类检出"""
    hits = {}
    for iid, c, x1, y1, x2, y2, sc in DETS:
        if sc < score_thr:
            break
        for i, (gc, gb) in enumerate(gt_by_img.get(iid, [])):
            if (iid, i) in hits:
                continue
            if iou((x1, y1, x2, y2), gb) >= iou_thr:
                hits[(iid, i)] = 1
    return len(hits) / max(n_gt, 1)


print("=" * 96)
print("多口径评测表")
print("  GT: %s（%d 图 / %d 框 / %d 类）" % (os.path.basename(GT), n_img, n_gt, NC))
print("  预测: %s（%d 个框）" % (os.path.basename(PRED), len(DETS)))
print("=" * 96)

for iou_thr in IOU_LIST:
    print()
    print("─" * 96)
    print("【框级口径】IoU ≥ %.2f    （预测框与真值框同类且重叠达阈值才算检出）" % iou_thr)
    print("─" * 96)
    print("%-7s %6s %6s %7s %6s %9s %9s %7s %9s %9s" %
          ("阈值", "TP", "错类", "背景FP", "漏检", "检出率R", "精确率P", "F1", "过检率", "误检率"))
    rows = []
    for st in SCORE_THRS:
        r = box_level(iou_thr, st)
        rows.append((st,) + r)
        print("%-7.2f %6d %6d %7d %6d %9.3f %9.3f %7.3f %9.3f %9.3f" % ((st,) + r))
    best = max(rows, key=lambda x: x[7])
    print("  → 最佳 F1 在阈值 %.2f：R=%.3f P=%.3f F1=%.3f 过检=%.3f 误检=%.3f"
          % (best[0], best[5], best[6], best[7], best[8], best[9]))
    hi = max(rows, key=lambda x: x[5])
    print("  → 最高检出率在阈值 %.2f：R=%.3f（此时过检=%.3f）"
          % (hi[0], hi[5], hi[8]))

print()
print("─" * 96)
print("【图像级口径】每张图每类，只要有任一命中即算检出（不重复计数）")
print("─" * 96)
print("%-9s %s" % ("IoU阈值", "  ".join("%6.2f" % s for s in SCORE_THRS)))
for iou_thr in IOU_LIST:
    vals = [image_level(iou_thr, st) for st in SCORE_THRS]
    print("%-9.2f %s" % (iou_thr, "  ".join("%6.3f" % v for v in vals)))

print()
print("=" * 96)
print("口径对比小结（同一份预测，最高检出率）")
print("=" * 96)
b50 = max(box_level(0.50, st)[4] for st in SCORE_THRS)
b75 = max(box_level(0.75, st)[4] for st in SCORE_THRS)
b80 = max(box_level(0.80, st)[4] for st in SCORE_THRS)
i50 = max(image_level(0.50, st) for st in SCORE_THRS)
print("  框级 IoU≥0.50 : %.3f" % b50)
print("  框级 IoU≥0.75 : %.3f" % b75)
print("  框级 IoU≥0.80 : %.3f" % b80)
print("  图像级 IoU≥0.50: %.3f" % i50)
print("  → 口径间最大差距 %.1f 个百分点" % ((max(b50, b75, b80, i50) - min(b50, b75, b80, i50)) * 100))
print("ALL_METRICS_DONE")

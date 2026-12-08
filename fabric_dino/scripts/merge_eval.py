# 多模型结果融合评估：把若干份预测（原图坐标）合并后做赛题口径扫描
# 用法（fabric_dino/ 下）：
#   python scripts/merge_eval.py <gt_json> <pkl1> [pkl2 ...]
#   支持两类输入：
#     - test.py --out 的 raw.pkl（mmdet 格式：img_id + pred_instances）
#     - tile_infer_eval.py 的缓存 pkl（元素为 (img_id, cls, box, score)）
import json
import pickle
import sys

import numpy as np
import torch

GT_JSON = sys.argv[1]
PKLS = sys.argv[2:]
NMS_IOU = 0.5
MATCH_IOU = 0.5

gt = json.load(open(GT_JSON))
CLASSES = [c['name'] for c in sorted(gt['categories'], key=lambda c: c['id'])]
gt_by_img = {}
for a in gt['annotations']:
    x, y, w, h = a['bbox']
    gt_by_img.setdefault(a['image_id'], []).append(dict(cls=a['category_id'], box=[x, y, x + w, y + h]))
n_gt = sum(len(v) for v in gt_by_img.values())

dets = []
for p in PKLS:
    raw = pickle.load(open(p, 'rb'))
    n0 = len(dets)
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
                dets.append((int(e['img_id']), int(lb),
                             [float(x1), float(y1), float(x2), float(y2)], float(sc)))
    print('载入 %-52s %7d 框' % (p.split('/')[-1], len(dets) - n0))
print('合并后 %d 框' % len(dets))


def nms_fast(boxes, scores):
    b = np.asarray(boxes, dtype=np.float32)
    order = np.argsort(-np.asarray(scores, dtype=np.float32))
    b = b[order]
    if len(b) > 800:
        b = b[:800]
        order = order[:800]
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


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


kept = []
by_img = {}
for d in dets:
    by_img.setdefault(d[0], {}).setdefault(d[1], []).append(d)
for iid, per_cls in by_img.items():
    for c, ds in per_cls.items():
        for i in nms_fast([x[2] for x in ds], [x[3] for x in ds]):
            kept.append(ds[i])
print('NMS 后 %d 框' % len(kept))


def evaluate(thr):
    tp = mis = fp = 0
    pc_tp = {c: 0 for c in range(len(CLASSES))}
    pc_gt = {c: 0 for c in range(len(CLASSES))}
    for vs in gt_by_img.values():
        for v in vs:
            pc_gt[v['cls']] += 1
    used = {}
    for d in sorted([x for x in kept if x[3] >= thr], key=lambda x: -x[3]):
        iid, c, box, sc = d
        gts = gt_by_img.get(iid, [])
        bi, bv = -1, 0
        for i, g in enumerate(gts):
            if (iid, i) in used:
                continue
            v = iou(box, g['box'])
            if v > bv:
                bi, bv = i, v
        if bv >= MATCH_IOU:
            g = gts[bi]
            used[(iid, bi)] = 1
            if g['cls'] == c:
                tp += 1
                pc_tp[c] += 1
            else:
                mis += 1
        else:
            fp += 1
    rec = tp / max(n_gt, 1)
    prec = tp / max(tp + mis + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return dict(thr=thr, tp=tp, mis=mis, fp=fp, rec=rec, prec=prec, f1=f1,
                over=(mis + fp) / max(tp + mis + fp, 1), misc=mis / max(tp + mis, 1),
                pc_tp=pc_tp, pc_gt=pc_gt)


print()
print('阈值   TP   错类   背景FP   检出率R  精确率P   F1    过检率  误检率')
rows = [evaluate(round(0.05 * i, 2)) for i in range(1, 20)]
for r in rows:
    print('%.2f  %4d  %4d   %5d    %.3f   %.3f   %.3f  %.3f  %.3f'
          % (r['thr'], r['tp'], r['mis'], r['fp'], r['rec'], r['prec'], r['f1'], r['over'], r['misc']))
bf = max(rows, key=lambda r: r['f1'])
br = max(rows, key=lambda r: r['rec'])
print()
print('最佳F1: thr=%.2f R=%.3f P=%.3f F1=%.3f 过检=%.3f 误检=%.3f'
      % (bf['thr'], bf['rec'], bf['prec'], bf['f1'], bf['over'], bf['misc']))
print('最高检出率: thr=%.2f R=%.3f P=%.3f 过检=%.3f' % (br['thr'], br['rec'], br['prec'], br['over']))
print()
print('--- 最佳F1 阈值下逐类检出率 ---')
for c, name in enumerate(CLASSES):
    g = bf['pc_gt'].get(c, 0)
    if g:
        print('%-8s %3d/%3d  %.3f' % (name, bf['pc_tp'].get(c, 0), g, bf['pc_tp'].get(c, 0) / g))

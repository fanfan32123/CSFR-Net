# 按类别路由的融合评估：整图模型负责大目标类，切块模型负责指定的小目标类
#
# 背景：v21（官方数据+切块）整体不如 v20（官方整图），但逐类看
#   bd .070→.316、wy .132→.250、heidian .300→.360、lj .333→.381 全涨，
#   而 bj/HD/cq/zyc 等大目标类崩。所以按类别路由，取两家之长。
#
# 用法（fabric_dino/ 下）：
#   python scripts/routed_merge_eval.py <gt_json> <pkl_whole> <pkl_tile> <tile负责的类id,逗号分隔>
#   类 id 对应 config 里的顺序：0 lj, 1 bd, 2 heidian, 3 wy, 4 zyc, 5 zmty, 6 cq, 7 zj,
#   8 bj, 9 jt, 10 yy, 11 bmss, 12 zy, 13 pd, 14 HD, 15 cy, 16 jiaodai
import json
import pickle
import sys

import numpy as np
import torch

GT_JSON = sys.argv[1]
PKL_WHOLE = sys.argv[2]
PKL_TILE = sys.argv[3]
TILE_CLASSES = set(int(x) for x in sys.argv[4].split(',')) if len(sys.argv) > 4 else set()
NMS_IOU = 0.5
MATCH_IOU = 0.5

gt = json.load(open(GT_JSON))
CLASSES = [c['name'] for c in sorted(gt['categories'], key=lambda c: c['id'])]
gt_by_img = {}
for a in gt['annotations']:
    x, y, w, h = a['bbox']
    gt_by_img.setdefault(a['image_id'], []).append(dict(cls=a['category_id'], box=[x, y, x + w, y + h]))
n_gt = sum(len(v) for v in gt_by_img.values())


def load(p):
    raw = pickle.load(open(p, 'rb'))
    out = []
    for e in raw:
        if isinstance(e, tuple):
            iid, c, box, sc = e
            out.append((int(iid), int(c), [float(v) for v in box], float(sc)))
        else:
            pi = e['pred_instances']
            b = torch.as_tensor(pi['bboxes']).reshape(-1, 4).cpu().float().numpy()
            s = torch.as_tensor(pi['scores']).cpu().float().numpy().ravel()
            l = torch.as_tensor(pi['labels']).cpu().long().numpy().ravel()
            for (x1, y1, x2, y2), sc, lb in zip(b, s, l):
                out.append((int(e['img_id']), int(lb),
                            [float(x1), float(y1), float(x2), float(y2)], float(sc)))
    return out


whole = load(PKL_WHOLE)
tile = [d for d in load(PKL_TILE) if d[1] in TILE_CLASSES]
whole_kept = [d for d in whole if d[1] not in TILE_CLASSES]
print('整图模型 %d 框（去掉切块负责的类后 %d）' % (len(whole), len(whole_kept)))
print('切块模型 %d 框（只留类 %s）' % (len(tile), sorted(CLASSES[c] for c in TILE_CLASSES)))
dets = whole_kept + tile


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
for iid, pc in by_img.items():
    for c, ds in pc.items():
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
        tag = ' [切块]' if c in TILE_CLASSES else ''
        print('%-8s %3d/%3d  %.3f%s' % (name, bf['pc_tp'].get(c, 0), g, bf['pc_tp'].get(c, 0) / g, tag))

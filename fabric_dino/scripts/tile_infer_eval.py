# 切片（tile）推理 + 赛题口径评估
# 动机：模型在 704~832 尺度训练，整图放大到 1280 反而掉点（域外尺度）。
#      改成把 2024 原图切小块、每块缩到模型熟悉的 800，再把框拼回原图。
#
# 用法（fabric_dino/ 下）：
#   CUDA_VISIBLE_DEVICES=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONPATH=. \
#   python scripts/tile_infer_eval.py <config> <ckpt> <gt_json> [grid] [overlap]
import json
import os
import pickle
import sys

import numpy as np
import mmcv
from mmdet.apis import init_detector, inference_detector

CFG = sys.argv[1]
CKPT = sys.argv[2]
GT_JSON = sys.argv[3]
GRID = int(sys.argv[4]) if len(sys.argv) > 4 else 3
OVERLAP = float(sys.argv[5]) if len(sys.argv) > 5 else 0.25
TARGET = 800
NMS_IOU = 0.5
MATCH_IOU = 0.5
PRE = 0.02
TILE_SIZE = int(sys.argv[6]) if len(sys.argv) > 6 else 0

gt = json.load(open(GT_JSON))
CLASSES = [c['name'] for c in sorted(gt['categories'], key=lambda c: c['id'])]
img_dir = os.path.normpath(os.path.join(os.path.dirname(GT_JSON), '..', 'test'))
gt_by_img = {}
for a in gt['annotations']:
    x, y, w, h = a['bbox']
    gt_by_img.setdefault(a['image_id'], []).append(dict(cls=a['category_id'], box=[x, y, x + w, y + h]))
n_gt = sum(len(v) for v in gt_by_img.values())


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


CACHE = 'work_dirs/tile_cache_g%d_o%.2f_t%d.pkl' % (GRID, OVERLAP, TILE_SIZE)
if os.path.exists(CACHE):
    dets = pickle.load(open(CACHE, 'rb'))
    print('命中缓存 %s：%d 框，跳过推理' % (CACHE, len(dets)))
else:
    model = init_detector(CFG, CKPT, device='cuda:0')
    dets = []

    def infer_tiles(img):
        H, W = img.shape[:2]
        if TILE_SIZE > 0:
            th, tw = min(TILE_SIZE, H), min(TILE_SIZE, W)
            ys = [0] if H <= th else [0, H - th]
            xs = [0] if W <= tw else [0, W - tw]
        else:
            th, tw = H / GRID, W / GRID
            step_h, step_w = th * (1 - OVERLAP), tw * (1 - OVERLAP)
            ys = list(np.arange(0, H - th + 1, step_h))
            xs = list(np.arange(0, W - tw + 1, step_w))
        if not ys or ys[-1] < H - th - 1:
            ys.append(max(H - th, 0))
        if not xs or xs[-1] < W - tw - 1:
            xs.append(max(W - tw, 0))
        out = []
        for y0 in ys:
            for x0 in xs:
                y0, x0 = int(round(y0)), int(round(x0))
                tile = img[y0:y0 + int(round(th)), x0:x0 + int(round(tw))]
                scale = TARGET / max(tile.shape[0], tile.shape[1])
                rs = mmcv.imrescale(tile, scale, return_scale=False)
                pi = inference_detector(model, rs).pred_instances
                b = pi.bboxes.cpu().numpy()
                s = pi.scores.cpu().numpy()
                l = pi.labels.cpu().numpy()
                for (x1, y1, x2, y2), sc, lb in zip(b, s, l):
                    out.append((int(lb),
                                [x1 / scale + x0, y1 / scale + y0, x2 / scale + x0, y2 / scale + y0],
                                float(sc)))
        return out

    for im in gt['images']:
        img = mmcv.imread(os.path.join(img_dir, os.path.basename(im['file_name'])))
        for lb, bb, sc in infer_tiles(img):
            dets.append((im['id'], lb, bb, sc))
    os.makedirs('work_dirs', exist_ok=True)
    pickle.dump(dets, open(CACHE, 'wb'))
print('切片后原始框 %d 个（%d 图，%dx%d 网格，重叠 %.0f%%）' % (len(dets), len(gt['images']), GRID, GRID, OVERLAP * 100))

dets = [d for d in dets if d[3] >= PRE]
print('分数 >= %.2f 预筛后 %d 框' % (PRE, len(dets)))


def nms_fast(boxes, scores):
    b = np.asarray(boxes, dtype=np.float32)
    order = np.argsort(-np.asarray(scores, dtype=np.float32))
    b = b[order]
    if len(b) > 500:
        b = b[:500]
        order = order[:500]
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
    by_img.setdefault(d[0], []).append(d)
for iid, ds in by_img.items():
    for c in set(x[1] for x in ds):
        sub = [x for x in ds if x[1] == c]
        for i in nms_fast([x[2] for x in sub], [x[3] for x in sub]):
            kept.append(sub[i])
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

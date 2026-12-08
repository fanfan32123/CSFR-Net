# 用不同 IoU 阈值重算 mAP50，量化"标注格式/定位精度"的影响
# 自检：IoU=0.5 的结果应与 pycocotools 的 macro mAP50 一致
import json, pickle, sys
import numpy as np
import torch

GT = sys.argv[1]; PKL = sys.argv[2]

gt = json.load(open(GT))
NAMES = [c['name'] for c in sorted(gt['categories'], key=lambda c: c['id'])]
by_img = {}
for a in gt['annotations']:
    x, y, w, h = a['bbox']
    by_img.setdefault(a['image_id'], []).append([a['category_id'], [x, y, x + w, y + h]])

raw = pickle.load(open(PKL, 'rb'))
all_dets = []
for e in raw:
    pi = e['pred_instances']
    b = torch.as_tensor(pi['bboxes']).reshape(-1, 4).cpu().float().numpy()
    s = torch.as_tensor(pi['scores']).cpu().float().numpy().ravel()
    l = torch.as_tensor(pi['labels']).cpu().long().numpy().ravel()
    for (x1, y1, x2, y2), sc, lb in zip(b, s, l):
        all_dets.append((float(sc), int(e['img_id']), int(lb),
                         [float(x1), float(y1), float(x2), float(y2)]))
all_dets.sort(key=lambda x: -x[0])
print("预测框总数", len(all_dets))


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


n_gt_cls = {c: 0 for c in range(len(NAMES))}
for iid, gs in by_img.items():
    for g in gs:
        n_gt_cls[g[0]] += 1


def ap50_at(iou_thr):
    used = set()
    tp = {c: 0 for c in range(len(NAMES))}
    fp = {c: 0 for c in range(len(NAMES))}
    pts = {c: [] for c in range(len(NAMES))}
    for sc, iid, lb, box in all_dets:
        if lb >= len(NAMES):
            continue
        gs = by_img.get(iid, [])
        bi, bv = -1, 0.0
        for i, g in enumerate(gs):
            if g[0] != lb or (iid, i) in used:
                continue
            v = iou(box, g[1])
            if v > bv:
                bi, bv = i, v
        if bv >= iou_thr:
            used.add((iid, bi)); tp[lb] += 1
        else:
            fp[lb] += 1
        pts[lb].append((tp[lb], fp[lb]))
    aps = {}
    for c in range(len(NAMES)):
        n = n_gt_cls[c]
        if n == 0 or not pts[c]:
            aps[c] = 0.0
            continue
        tot = 0.0
        for t in np.linspace(0, 1, 101):
            mx = 0.0
            for tpn, fpn in pts[c]:
                r = tpn / n
                if r >= t:
                    p = tpn / (tpn + fpn)
                    if p > mx:
                        mx = p
            tot += mx / 101
        aps[c] = tot
    return aps


res = {thr: ap50_at(thr) for thr in [0.5, 0.4, 0.3, 0.2]}
print()
print("%-9s %6s %9s %9s %9s %9s" % ("类别", "GT数", "IoU0.5", "IoU0.4", "IoU0.3", "IoU0.2"))
print("-" * 58)
for c in range(len(NAMES)):
    print("%-9s %6d %9.4f %9.4f %9.4f %9.4f"
          % (NAMES[c], n_gt_cls[c], res[0.5][c], res[0.4][c], res[0.3][c], res[0.2][c]))
print("-" * 58)
for thr in [0.5, 0.4, 0.3, 0.2]:
    m = float(np.mean([res[thr][c] for c in range(len(NAMES))]))
    print("macro mAP50 @ IoU%.1f = %.4f" % (thr, m))
print()
print("参考：pycocotools 官方口径 (IoU0.5, maxDets1000) = 0.6070")

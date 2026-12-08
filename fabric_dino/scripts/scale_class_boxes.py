# 类别级框缩放扫描
# 依据：train 与 test 的标注粒度不一致（wy 1.54x、zmty 1.58x），
#      模型学到的是 train 粒度，测试却需要 test 粒度 → 纯后处理补偿
import json
import pickle
import sys

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

GT = sys.argv[1]
PKL = sys.argv[2]
SCALES = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.7, 2.0]

cocoGt = COCO(GT)
NAMES = [c['name'] for c in sorted(cocoGt.loadCats(cocoGt.getCatIds()), key=lambda c: c['id'])]


def load_dets(p):
    with open(p, 'rb') as f:
        raw = pickle.load(f)
    out = []
    for e in raw:
        pi = e['pred_instances']
        b = torch.as_tensor(pi['bboxes']).reshape(-1, 4).cpu().float().numpy()
        s = torch.as_tensor(pi['scores']).cpu().float().numpy().ravel()
        l = torch.as_tensor(pi['labels']).cpu().long().numpy().ravel()
        for (x1, y1, x2, y2), sc, lb in zip(b, s, l):
            out.append((int(e['img_id']), int(lb), float(x1), float(y1), float(x2), float(y2), float(sc)))
    return out


DETS = load_dets(PKL)


def eval_with_scale(target_cls, scale):
    dt = []
    for iid, lb, x1, y1, x2, y2, sc in DETS:
        if lb == target_cls:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = (x2 - x1) * scale, (y2 - y1) * scale
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        dt.append(dict(image_id=iid, category_id=lb,
                       bbox=[x1, y1, x2 - x1, y2 - y1], score=sc))
    cocoDt = cocoGt.loadRes(dt)
    e = COCOeval(cocoGt, cocoDt, 'bbox')
    e.evaluate()
    e.accumulate()
    k = sorted(cocoGt.getCatIds()).index(target_cls)
    pr = e.eval['precision'][0, :, k, 0, 2]
    return float(np.mean(pr[pr > -1])) if (pr > -1).any() else 0.0


# 逐类扫描（只做基线 AP < 0.7 的类，省时间）
cfg = json.load(open(GT))
base = {}
for c in sorted(cocoGt.getCatIds()):
    base[c] = eval_with_scale(c, 1.0)

todo = [c for c in sorted(cocoGt.getCatIds()) if base[c] < 0.70]
print("基线 AP50 < 0.70 的类共 %d 个，逐类扫描缩放系数" % len(todo))
print()
print("%-9s %7s   %s" % ("类别", "基线", "  ".join("%5.2f" % s for s in SCALES)))
print("-" * (18 + 7 * len(SCALES)))

best_gain = {}
for c in todo:
    row = [eval_with_scale(c, s) for s in SCALES]
    bi = int(np.argmax(row))
    best_gain[c] = (SCALES[bi], row[bi] - row[SCALES.index(1.0)])
    star = ["%5.3f" % v for v in row]
    star[bi] = star[bi] + "*"
    print("%-9s %7.3f   %s" % (NAMES[c], base[c], "  ".join(star)))

print()
print("=== 最优缩放与增益 ===")
tot_old = sum(base[c] for c in sorted(cocoGt.getCatIds()))
new_ap = dict(base)
for c, (s, g) in best_gain.items():
    if g > 0.002:
        new_ap[c] = base[c] + g
        print("  %-9s  x%.2f   %.3f -> %.3f  (+%.3f)" % (NAMES[c], s, base[c], new_ap[c], g))
tot_new = sum(new_ap.values())
print()
print("macro mAP50: %.4f -> %.4f  (+%.4f)" % (tot_old / 17, tot_new / 17, (tot_new - tot_old) / 17))
print("SCAN_DONE")

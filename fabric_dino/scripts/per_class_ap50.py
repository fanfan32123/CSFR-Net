# 逐类 mAP50 分析（COCO 官方口径，IoU=0.5）
import json, pickle, sys, os
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

GT = sys.argv[1]
PKLS = sys.argv[2:]

def pkl_to_coco(p):
    with open(p, 'rb') as f:
        raw = pickle.load(f)
    out = []
    for e in raw:
        pi = e['pred_instances']
        b = torch.as_tensor(pi['bboxes']).reshape(-1, 4).cpu().float().numpy()
        s = torch.as_tensor(pi['scores']).cpu().float().numpy().ravel()
        lb = torch.as_tensor(pi['labels']).cpu().long().numpy().ravel()
        for (x1, y1, x2, y2), sc, l in zip(b, s, lb):
            out.append(dict(image_id=int(e['img_id']), category_id=int(l),
                            bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                            score=float(sc)))
    return out

cocoGt = COCO(GT)
cats = sorted(cocoGt.loadCats(cocoGt.getCatIds()), key=lambda c: c['id'])
names = [c['name'] for c in cats]
cids = [c['id'] for c in cats]

anns = cocoGt.loadAnns(cocoGt.getAnnIds())
gt_cnt, gt_area = {c: 0 for c in cids}, {c: [] for c in cids}
for a in anns:
    gt_cnt[a['category_id']] += 1
    gt_area[a['category_id']].append(a['bbox'][2] * a['bbox'][3])

results = {}
for p in PKLS:
    dt = pkl_to_coco(p)
    if not dt:
        continue
    cocoDt = cocoGt.loadRes(dt)
    e = COCOeval(cocoGt, cocoDt, 'bbox')
    e.evaluate(); e.accumulate()
    ap50 = {}
    for k, c in enumerate(cids):
        pr = e.eval['precision'][0, :, k, 0, 2]
        ap50[c] = float(np.mean(pr[pr > -1])) if (pr > -1).any() else 0.0
    results[os.path.basename(os.path.dirname(p)) or os.path.basename(p)] = ap50

tag = list(results.keys())
print("类别         GT框数  中位边长px  " + "  ".join("%-12s" % t[:12] for t in tag))
print("-" * (30 + 14 * len(tag)))
for k, c in enumerate(cids):
    side = np.median(np.sqrt(gt_area[c])) if gt_area[c] else 0
    row = "%-10s %6d  %8.1f   " % (names[k], gt_cnt[c], side)
    row += "  ".join("%-12.4f" % results[t][c] for t in tag)
    print(row)
print("-" * (30 + 14 * len(tag)))
macro = {t: float(np.mean([results[t][c] for c in cids])) for t in tag}
print("%-20s" % "macro mAP50" + "  ".join("%-12.4f" % macro[t] for t in tag))
print()
for t in tag:
    low = [names[k] for k, c in enumerate(cids) if results[t][c] < 0.5]
    print("[%s] <0.5 的类 (%d个): %s" % (t, len(low), ", ".join(low)))

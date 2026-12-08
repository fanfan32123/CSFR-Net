# -*- coding: utf-8 -*-
"""逐类召回对比：框级 IoU>=0.5，固定置信度阈值，同口径比较多个 pkl。

用法：python scripts/recall_cmp.py <GT.json> <thr> <pkl1> [pkl2 ...]
"""
import os
import sys

import numpy as np
from pycocotools.coco import COCO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wbf_lib as L  # noqa: E402

GT_JSON = sys.argv[1]
THR = float(sys.argv[2])
PKLS = sys.argv[3:]

g = COCO(GT_JSON)
names = {int(c['id']): c['name'] for c in g.loadCats(g.getCatIds())}
imgs = sorted(g.getImgIds())
GT = {}
for a in g.loadAnns(g.getAnnIds(imgIds=imgs)):
    x, y, w, h = a['bbox']
    GT.setdefault(int(a['image_id']), []).append(
        (int(a['category_id']), np.array([x, y, x + w, y + h], dtype=np.float64)))


def recall(pkl):
    preds = L.load(pkl)
    hit = {c: 0 for c in names}
    tot = {c: 0 for c in names}
    for iid in imgs:
        gts = GT.get(iid, [])
        for c, _ in gts:
            tot[c] += 1
        if iid not in preds:
            continue
        pb, ps, pl = preds[iid]
        sel_all = ps >= THR
        pb, ps, pl = pb[sel_all], ps[sel_all], pl[sel_all]
        for c in sorted(set(x[0] for x in gts)):
            gb = np.array([x[1] for x in gts if x[0] == c])
            used = np.zeros(len(gb), dtype=bool)
            m = pl == c
            cb, cs = pb[m], ps[m]
            for k in np.argsort(-cs):
                iou = L.iou_1toN(cb[k], gb)
                iou[used] = -1.0
                j = int(np.argmax(iou))
                if iou[j] >= 0.5:
                    used[j] = True
                    hit[c] += 1
    return hit, tot


res = {}
for p in PKLS:
    tag = os.path.basename(p).replace('ev_', '').replace('.pkl', '')
    try:
        res[tag] = recall(p)
    except Exception as e:
        print(tag, 'ERR', e)

print("阈值 thr=%.2f，框级 IoU>=0.5" % THR)
print()
hdr = list(res)
print("%-10s %6s %s" % ("类别", "GT数", "".join("%16s" % h for h in hdr)))
for c in sorted(names):
    n = res[hdr[0]][1][c] if hdr else 0
    cells = "".join("%16s" % ("%.3f(%d)" % (res[h][0][c] / max(res[h][1][c], 1), res[h][0][c]))
                    for h in hdr)
    print("%-10s %6d %s" % (names[c], n, cells))
print("-" * (18 + 16 * len(hdr)))
print("%-10s %6s %s" % ("合计", str(sum(res[hdr[0]][1].values())) if hdr else 0,
                        "".join("%16s" % ("%.3f(%d)" % (sum(res[h][0].values()) / max(sum(res[h][1].values()), 1),
                                                        sum(res[h][0].values()))) for h in hdr)))
print("RECALL_CMP_DONE")

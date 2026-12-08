# 分离分析：定位能力（忽略类别）vs 分类能力
import json, pickle, sys
import numpy as np, torch

GT = sys.argv[1]; PKL = sys.argv[2]
SCORE_THR = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05

gt = json.load(open(GT))
NAMES = [c['name'] for c in sorted(gt['categories'], key=lambda c: c['id'])]
by_img = {}
for a in gt['annotations']:
    x, y, w, h = a['bbox']
    by_img.setdefault(a['image_id'], []).append((a['category_id'], [x, y, x + w, y + h]))

raw = pickle.load(open(PKL, 'rb'))
dets = {}
for e in raw:
    pi = e['pred_instances']
    b = torch.as_tensor(pi['bboxes']).reshape(-1, 4).cpu().float().numpy()
    s = torch.as_tensor(pi['scores']).cpu().float().numpy().ravel()
    l = torch.as_tensor(pi['labels']).cpu().long().numpy().ravel()
    dets[e['img_id']] = [([float(x1), float(y1), float(x2), float(y2)], int(li), float(sc))
                         for (x1, y1, x2, y2), sc, li in zip(b, s, l) if sc >= SCORE_THR]

def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua > 0 else 0.0

stat = {c: dict(n=0, loc=0, cls=0, best_iou=[], conf=[], miscls={}) for c in range(len(NAMES))}
for iid, gts in by_img.items():
    ds = dets.get(iid, [])
    for c, gbox in gts:
        stat[c]['n'] += 1
        loc_ok = cls_ok = False
        biou, bconf, bcls = 0.0, 0.0, -1
        for dbox, dl, dsc in ds:
            v = iou(gbox, dbox)
            if v > biou:
                biou, bconf, bcls = v, dsc, dl
            if v >= 0.5:
                loc_ok = True
                if dl == c:
                    cls_ok = True
        stat[c]['best_iou'].append(biou)
        if loc_ok:
            stat[c]['loc'] += 1
            stat[c]['conf'].append(bconf)
        if cls_ok:
            stat[c]['cls'] += 1
        elif loc_ok and bcls != c:
            stat[c]['miscls'][NAMES[bcls]] = stat[c]['miscls'].get(NAMES[bcls], 0) + 1

print("阈值 score>=%.2f" % SCORE_THR)
print("%-9s %5s %10s %10s %9s %10s  %s" % ("类别", "GT", "定位召回", "分类召回", "分类损失", "中位IoU", "主要误判去向"))
print("-" * 95)
tot = dict(n=0, loc=0, cls=0)
for c in range(len(NAMES)):
    s = stat[c]
    if s['n'] == 0:
        continue
    loc = s['loc']/s['n']; cls = s['cls']/s['n']
    top = sorted(s['miscls'].items(), key=lambda x: -x[1])[:2]
    tops = ", ".join("%s×%d" % t for t in top) if top else "-"
    print("%-9s %5d %10.3f %10.3f %9.3f %10.3f  %s"
          % (NAMES[c], s['n'], loc, cls, loc-cls, np.median(s['best_iou']), tops))
    tot['n'] += s['n']; tot['loc'] += s['loc']; tot['cls'] += s['cls']
print("-" * 95)
print("%-9s %5d %10.3f %10.3f %9.3f" % ("总体", tot['n'], tot['loc']/tot['n'], tot['cls']/tot['n'],
                                        (tot['loc']-tot['cls'])/tot['n']))

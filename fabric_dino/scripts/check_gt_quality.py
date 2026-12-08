# 检查高置信度"假阳性"是不是漏标
# 输出：每类假阳性统计 + 假阳性最多的若干张图（GT 绿框 / TP 蓝框 / FP 红框）
import json, pickle, os, sys
import numpy as np
import cv2
import torch

GT = sys.argv[1]
PKL = sys.argv[2]
IMG_DIR = sys.argv[3]
OUT = sys.argv[4]
TOPN = int(sys.argv[5]) if len(sys.argv) > 5 else 6
SCORE = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5

gt = json.load(open(GT))
NAMES = {c['id']: c['name'] for c in gt['categories']}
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
                         for (x1, y1, x2, y2), sc, li in zip(b, s, l)]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


stat = {}
fp_per_img = {}
for iid, ds in dets.items():
    gts = by_img.get(iid, [])
    for box, lb, sc in ds:
        if sc < SCORE:
            continue
        st = stat.setdefault(lb, dict(pred=0, tp=0, fp=0))
        st['pred'] += 1
        hit = False
        for gc, gbox in gts:
            if gc == lb and iou(box, gbox) >= 0.5:
                hit = True
                break
        if hit:
            st['tp'] += 1
        else:
            st['fp'] += 1
            fp_per_img[iid] = fp_per_img.get(iid, 0) + 1

print("score>=%.2f 的预测框统计" % SCORE)
print("%-9s %8s %8s %8s %10s" % ("类别", "预测数", "命中", "假阳性", "假阳性率"))
print("-" * 50)
tp_t = fp_t = 0
for c in sorted(stat, key=lambda x: -stat[x]['fp']):
    s = stat[c]
    tp_t += s['tp']; fp_t += s['fp']
    print("%-9s %8d %8d %8d %9.1f%%" % (NAMES[c], s['pred'], s['tp'], s['fp'], 100*s['fp']/max(s['pred'], 1)))
print("-" * 50)
print("%-9s %8d %8d %8d %9.1f%%" % ("合计", tp_t + fp_t, tp_t, fp_t, 100*fp_t/max(tp_t+fp_t, 1)))

imgs = {im['id']: im['file_name'] for im in gt['images']}
top = sorted(fp_per_img.items(), key=lambda x: -x[1])[:TOPN]
os.makedirs(OUT, exist_ok=True)
print("\n假阳性最多的 %d 张图：" % TOPN)
for iid, n in top:
    fn = os.path.basename(imgs[iid])
    p = os.path.join(IMG_DIR, fn)
    img = cv2.imread(p)
    if img is None:
        print("  读不到", p); continue
    print("  %s  假阳性 %d 个" % (fn, n))
    for gc, gbox in by_img.get(iid, []):
        x1, y1, x2, y2 = [int(v) for v in gbox]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 4)
        cv2.putText(img, NAMES[gc], (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 0), 3)
    for box, lb, sc in dets.get(iid, []):
        if sc < SCORE:
            continue
        hit = any(gc == lb and iou(box, gbox) >= 0.5 for gc, gbox in by_img.get(iid, []))
        col = (255, 120, 0) if hit else (0, 0, 255)
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
        cv2.putText(img, "%s %.2f" % (NAMES[lb], sc), (x1, min(img.shape[0]-10, y2 + 26)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    img = cv2.resize(img, (1100, 1100))
    cv2.imwrite(os.path.join(OUT, "fp_%s_%d.jpg" % (os.path.splitext(fn)[0], n)), img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
print("\n可视化已存到", OUT)

# 赛题口径指标扫描：检出率 / 过检率 / 误检率 / F1，随 score 阈值变化
import json, pickle, sys
import numpy as np
import torch

PKL = sys.argv[1] if len(sys.argv) > 1 else 'work_dirs/test_v18_ep21/raw.pkl'
GT  = sys.argv[2] if len(sys.argv) > 2 else 'data/fabric_coco_v7/annotations/instances_test.json'
NMS_IOU = 0.5
MATCH_IOU = 0.5

gt = json.load(open(GT))
CLASSES = [c['name'] for c in sorted(gt['categories'], key=lambda c: c['id'])]
gt_by_img = {}
for a in gt['annotations']:
    x, y, w, h = a['bbox']
    gt_by_img.setdefault(a['image_id'], []).append(
        dict(cls=a['category_id'], box=[x, y, x + w, y + h]))

with open(PKL, 'rb') as f:
    raw = pickle.load(f)

def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0

dets = []   # (img, cls, box, score)
for e in raw:
    pi = e['pred_instances']
    b = torch.as_tensor(pi['bboxes']).reshape(-1, 4).cpu().float().numpy()
    s = torch.as_tensor(pi['scores']).cpu().float().numpy().ravel()
    lab = torch.as_tensor(pi['labels']).cpu().long().numpy().ravel()
    for (x1, y1, x2, y2), sc, lb in zip(b, s, lab):
        dets.append((e['img_id'], int(lb), [float(x1), float(y1), float(x2), float(y2)], float(sc)))

n_gt_all = sum(len(v) for v in gt_by_img.values())
ga = np.array([ (v['box'][2]-v['box'][0])*(v['box'][3]-v['box'][1]) for vs in gt_by_img.values() for v in vs ])
da = np.array([ (d[2][2]-d[2][0])*(d[2][3]-d[2][1]) for d in dets if d[3] > 0.3 ])
print("GT 框 %d 个，中位面积 %.0f | pred(score>0.3) 中位面积 %.0f  -> 坐标尺度%s"
      % (n_gt_all, np.median(ga), np.median(da), "一致" if 0.5 < np.median(ga)/max(np.median(da),1e-6) < 2 else "不一致!"))

# 每图每类 NMS
kept = []
by_img = {}
for d in dets:
    by_img.setdefault(d[0], []).append(d)
for iid, ds in by_img.items():
    for c in set(x[1] for x in ds):
        sub = sorted([x for x in ds if x[1] == c], key=lambda x: -x[3])
        while sub:
            best = sub.pop(0)
            kept.append(best)
            sub = [x for x in sub if iou(best[2], x[2]) < NMS_IOU]
print("NMS 后保留 %d 框（原始 %d）" % (len(kept), len(dets)))

def evaluate(thr):
    tp = mis = fp = 0
    per_cls_tp = {c: 0 for c in range(len(CLASSES))}
    per_cls_gt = {c: 0 for c in range(len(CLASSES))}
    for vs in gt_by_img.values():
        for v in vs:
            per_cls_gt[v['cls']] += 1
    used = {}
    for d in sorted([x for x in kept if x[3] >= thr], key=lambda x: -x[3]):
        iid, c, box, sc = d
        gts = gt_by_img.get(iid, [])
        best_i, best_v = -1, 0
        for i, g in enumerate(gts):
            if (iid, i) in used:
                continue
            v = iou(box, g['box'])
            if v > best_v:
                best_i, best_v = i, v
        if best_v >= MATCH_IOU:
            g = gts[best_i]
            used[(iid, best_i)] = 1
            if g['cls'] == c:
                tp += 1
                per_cls_tp[c] += 1
            else:
                mis += 1
        else:
            fp += 1
    fn = n_gt_all - tp - mis
    rec = tp / max(n_gt_all, 1)
    prec = tp / max(tp + mis + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    overkill = (mis + fp) / max(tp + mis + fp, 1)     # 过检率：报出来的框里有多少不是真缺陷
    misc_rate = mis / max(tp + mis, 1)                # 误检率：检到的缺陷里类别判错的比例
    return dict(thr=thr, tp=tp, mis=mis, fp=fp, fn=fn, rec=rec, prec=prec, f1=f1,
                over=overkill, misc=misc_rate, per_cls_tp=per_cls_tp, per_cls_gt=per_cls_gt)

print("\n阈值   TP   错类   背景FP  漏检   检出率R  精确率P   F1    过检率   误检率")
rows = []
for thr in [round(0.05 * i, 2) for i in range(1, 20)]:
    r = evaluate(thr)
    rows.append(r)
    print("%.2f  %4d  %4d   %5d   %4d   %.3f   %.3f   %.3f  %.3f   %.3f"
          % (r['thr'], r['tp'], r['mis'], r['fp'], r['fn'], r['rec'], r['prec'], r['f1'], r['over'], r['misc']))

best_f1 = max(rows, key=lambda r: r['f1'])
best_r = max(rows, key=lambda r: r['rec'])
print("\n最佳F1: thr=%.2f  R=%.3f P=%.3f F1=%.3f 过检=%.3f 误检=%.3f"
      % (best_f1['thr'], best_f1['rec'], best_f1['prec'], best_f1['f1'], best_f1['over'], best_f1['misc']))
print("最高检出率: thr=%.2f  R=%.3f P=%.3f 过检=%.3f" % (best_r['thr'], best_r['rec'], best_r['prec'], best_r['over']))
print("\n--- 最佳F1 阈值下逐类检出率 ---")
for c, name in enumerate(CLASSES):
    g = best_f1['per_cls_gt'].get(c, 0)
    t = best_f1['per_cls_tp'].get(c, 0)
    if g:
        print("%-8s %3d/%3d  %.3f" % (name, t, g, t / g))

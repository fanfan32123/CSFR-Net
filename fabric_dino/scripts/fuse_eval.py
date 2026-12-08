# 多模型/多尺度预测融合评估（NMS 集成）
# 用法: python fuse_eval.py <gt.json> <a.pkl> <b.pkl> [...] [--nms=0.6]
import json, pickle, sys
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

NMS_IOU = 0.6
for a in sys.argv[1:]:
    if a.startswith('--nms'):
        NMS_IOU = float(a.split('=')[1]) if '=' in a else 0.6
args = [a for a in sys.argv[1:] if not a.startswith('--')]

GT, PKLS = args[0], args[1:]

cocoGt = COCO(GT)
cats = sorted(cocoGt.loadCats(cocoGt.getCatIds()), key=lambda c: c['id'])
cids = [c['id'] for c in cats]
names = [c['name'] for c in cats]

pool = {}
per_model = {}
for mi, p in enumerate(PKLS):
    with open(p, 'rb') as f:
        raw = pickle.load(f)
    n = 0
    local = {}
    for e in raw:
        pi = e['pred_instances']
        b = torch.as_tensor(pi['bboxes']).reshape(-1, 4).cpu().float().numpy()
        s = torch.as_tensor(pi['scores']).cpu().float().numpy().ravel()
        l = torch.as_tensor(pi['labels']).cpu().long().numpy().ravel()
        for (x1, y1, x2, y2), sc, lb in zip(b, s, l):
            if sc < 0.02:
                continue
            box = [float(x1), float(y1), float(x2), float(y2)]
            pool.setdefault((int(e['img_id']), int(lb)), []).append((box, float(sc), mi))
            local.setdefault((int(e['img_id']), int(lb)), []).append((box, float(sc)))
            n += 1
    per_model[mi] = local
    print("  模型%d %s : %d 框" % (mi, p, n))

print("合并池 %d 框" % sum(len(v) for v in pool.values()))


def nms_fast(boxes, scores, thr, cap=300):
    b = np.asarray(boxes, dtype=np.float32)
    o = np.argsort(-np.asarray(scores, dtype=np.float32))
    b = b[o]; order = o.copy()
    if len(b) > cap:
        b = b[:cap]; order = order[:cap]
    keep = []
    while len(b):
        x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        area = (x2 - x1) * (y2 - y1)
        keep.append(int(order[0]))
        if len(b) == 1:
            break
        xx1 = np.maximum(x1[0], x1[1:]); yy1 = np.maximum(y1[0], y1[1:])
        xx2 = np.minimum(x2[0], x2[1:]); yy2 = np.minimum(y2[0], y2[1:])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        ov = inter / (area[0] + area[1:] - inter + 1e-6)
        idx = np.where(ov < thr)[0] + 1
        b = b[idx]; order = order[idx]
    return keep


def evaluate(dt, tag):
    cocoDt = cocoGt.loadRes(dt)
    e = COCOeval(cocoGt, cocoDt, 'bbox')
    e.evaluate(); e.accumulate()
    ap50 = {}
    for k, c in enumerate(cids):
        pr = e.eval['precision'][0, :, k, 0, 2]
        ap50[c] = float(np.mean(pr[pr > -1])) if (pr > -1).any() else 0.0
    m = float(np.mean(list(ap50.values())))
    pa = e.eval['precision'][:, :, :, 0, 2]
    mAP = float(np.mean(pa[pa > -1])) if (pa > -1).any() else 0.0
    print("[%s] mAP(50-95)=%.4f  macro mAP50=%.4f" % (tag, mAP, m))
    return ap50, m


# 1) 各模型单独
solo = {}
for mi, local in per_model.items():
    dt = []
    for (iid, c), items in local.items():
        k = nms_fast([x[0] for x in items], [x[1] for x in items], NMS_IOU)
        for i in k:
            box, sc = items[i]
            dt.append(dict(image_id=iid, category_id=c,
                           bbox=[box[0], box[1], box[2] - box[0], box[3] - box[1]], score=sc))
    solo[mi] = evaluate(dt, "单独 模型%d" % mi)

# 2) 融合
dt = []
for (iid, c), items in pool.items():
    k = nms_fast([x[0] for x in items], [x[1] for x in items], NMS_IOU)
    for i in k:
        box, sc, mi = items[i]
        dt.append(dict(image_id=iid, category_id=c,
                       bbox=[box[0], box[1], box[2] - box[0], box[3] - box[1]], score=sc))
fused, mf = evaluate(dt, "融合 %d 模型" % len(PKLS))

print()
print("类别        " + "".join("%-12s" % ("单%d" % mi) for mi in per_model) + "融合")
for k, c in enumerate(cids):
    row = "%-10s  " % names[k]
    row += "".join("%-12.4f" % solo[mi][0][c] for mi in per_model)
    row += "%.4f" % fused[c]
    print(row)
print("%-10s  " % "macro" + "".join("%-12.4f" % solo[mi][1] for mi in per_model) + "%.4f" % mf)
print("__RESULT__" + json.dumps({names[k]: round(fused[c], 4) for k, c in enumerate(cids)},
                                ensure_ascii=False))

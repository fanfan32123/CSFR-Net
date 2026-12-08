# WBF（Weighted Box Fusion）融合评估：用 WBF 替代 NMS
# 与 fuse_eval.py 唯一的差别就是融合算子，便于对照
import json
import hashlib
import os
import pickle
import sys

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

GT = sys.argv[1]
PKLS = sys.argv[2:]
IOU_THR = float(os.environ.get('WBF_IOU', '0.55'))
CONF_TYPE = os.environ.get('WBF_CONF', 'avg')   # avg | max
BOX_SCALE = float(os.environ.get('BOX_SCALE', '1.0'))   # 融合后统一缩放
PRE_SCALE = float(os.environ.get('PRE_SCALE', '1.0'))   # 每个模型输入先缩放
SUBSET = os.environ.get('IMAGE_SUBSET', 'all')   # all | a | b（用于交叉验证）
DUMP_PKL = os.environ.get('DUMP_PKL', '')   # 若设置，把融合结果导出为 mmdet 风格 pkl


def keep_img(iid):
    if SUBSET == 'all':
        return True
    h = int(hashlib.md5(str(iid).encode()).hexdigest(), 16) % 2
    return (h == 0) if SUBSET == 'a' else (h == 1)

cocoGt = COCO(GT)
NAMES = [c['name'] for c in sorted(cocoGt.loadCats(cocoGt.getCatIds()), key=lambda c: c['id'])]


def load(p):
    with open(p, 'rb') as f:
        raw = pickle.load(f)
    out = {}
    for e in raw:
        pi = e['pred_instances']
        b = torch.as_tensor(pi['bboxes']).reshape(-1, 4).cpu().float().numpy()
        s = torch.as_tensor(pi['scores']).cpu().float().numpy().ravel()
        l = torch.as_tensor(pi['labels']).cpu().long().numpy().ravel()
        out[int(e['img_id'])] = (b, s, l)
    return out


def iou_mat(a, b):
    """a: (N,4) b: (4,) -> (N,)"""
    ix1 = np.maximum(a[:, 0], b[0])
    iy1 = np.maximum(a[:, 1], b[1])
    ix2 = np.minimum(a[:, 2], b[2])
    iy2 = np.minimum(a[:, 3], b[3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / np.maximum(ua, 1e-9)


def nms_class(boxes, scores, iou_thr=0.55):
    """模型内部的同类 NMS：WBF 前必须先去重，否则同模型的重叠框会被平均掉分数"""
    if len(boxes) == 0:
        return boxes, scores
    order = np.argsort(-scores)
    boxes = boxes[order]
    scores = scores[order]
    while len(boxes):
        yield boxes[:1], scores[:1]
        if len(boxes) == 1:
            return
        ov = iou_mat(boxes[1:], boxes[0])
        sel = np.where(ov <= iou_thr)[0] + 1
        boxes = boxes[sel]
        scores = scores[sel]


def nms_class_all(boxes, scores, iou_thr=0.55):
    if len(boxes) == 0:
        return boxes, scores
    kb, ks = [], []
    for b, s in nms_class(boxes, scores, iou_thr):
        kb.append(b[0])
        ks.append(s[0])
    return np.array(kb), np.array(ks)


def wbf_class(boxes, scores, n_models, iou_thr=IOU_THR):
    """同一类别内部的 WBF"""
    if len(boxes) == 0:
        return np.zeros((0, 4)), np.zeros((0,))
    order = np.argsort(-scores)
    boxes = boxes[order]
    scores = scores[order]
    used = np.zeros(len(boxes), dtype=bool)
    ob, os_ = [], []
    for i in range(len(boxes)):
        if used[i]:
            continue
        idx = [i]
        used[i] = True
        rest = np.where(~used)[0]
        if len(rest):
            ov = iou_mat(boxes[rest], boxes[i])
            hit = rest[ov > iou_thr]
            idx.extend(hit.tolist())
            used[hit] = True
        idx = np.array(idx)
        w = scores[idx]
        ob.append(np.average(boxes[idx], axis=0, weights=w))
        if CONF_TYPE == 'max':
            os_.append(w.max())
        else:
            os_.append(w.mean() * min(len(idx), n_models) / n_models)
    return np.array(ob), np.array(os_)


def fuse(pkl_list):
    per = [load(p) for p in pkl_list]
    n_models = len(per)
    ids = [i for i in sorted(set().union(*[set(d.keys()) for d in per])) if keep_img(i)]
    out = []
    for iid in ids:
        allb, alls, alll = [], [], []
        for d in per:
            if iid not in d:
                continue
            b, s, l = d[iid]
            allb.append(b)
            alls.append(s)
            alll.append(l)
        if not allb:
            continue
        # 每个模型内部先做同类 NMS
        rb, rs, rl = [], [], []
        for b, s, l in zip(allb, alls, alll):
            if PRE_SCALE != 1.0 and len(b):
                cx = (b[:, 0] + b[:, 2]) / 2
                cy = (b[:, 1] + b[:, 3]) / 2
                w = (b[:, 2] - b[:, 0]) * PRE_SCALE
                h = (b[:, 3] - b[:, 1]) * PRE_SCALE
                b = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
            for c in np.unique(l):
                m = l == c
                cb, cs = nms_class_all(b[m], s[m])
                if len(cb):
                    rb.append(cb)
                    rs.append(cs)
                    rl.append(np.full(len(cb), c))
        B = np.concatenate(rb)
        S = np.concatenate(rs)
        L = np.concatenate(rl)
        fb, fs, fl = [], [], []
        for c in np.unique(L):
            m = L == c
            cb, cs = wbf_class(B[m], S[m], n_models)
            if len(cb):
                fb.append(cb)
                fs.append(cs)
                fl.append(np.full(len(cb), c))
        if not fb:
            continue
        fb = np.concatenate(fb)
        fs = np.concatenate(fs)
        fl = np.concatenate(fl)
        for (x1, y1, x2, y2), sc, lb in zip(fb, fs, fl):
            if BOX_SCALE != 1.0:
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                x1, x2 = cx - (cx - x1) * BOX_SCALE, cx + (x2 - cx) * BOX_SCALE
                y1, y2 = cy - (cy - y1) * BOX_SCALE, cy + (y2 - cy) * BOX_SCALE
            out.append(dict(image_id=int(iid), category_id=int(lb),
                            bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                            score=float(sc)))
    return out


def evaluate(dt, tag):
    if not dt:
        return None, 0.0
    cocoDt = cocoGt.loadRes(dt)
    e = COCOeval(cocoGt, cocoDt, 'bbox')
    e.evaluate()
    e.accumulate()
    e.summarize()
    ap50 = {}
    cids = sorted(cocoGt.getCatIds())
    for k, c in enumerate(cids):
        pr = e.eval['precision'][0, :, k, 0, 2]
        ap50[c] = float(np.mean(pr[pr > -1])) if (pr > -1).any() else 0.0
    macro = float(np.mean(list(ap50.values())))
    print("[%s] mAP(50-95)=%.4f  macro mAP50=%.4f" % (tag, e.stats[0], macro), flush=True)
    return ap50, macro


rel = [os.path.basename(os.path.dirname(p)) for p in PKLS]
print("融合 %d 份（WBF, iou_thr=%.2f, conf=%s）:" % (len(PKLS), IOU_THR, CONF_TYPE))
for r in rel:
    print("   -", r)
print()

# 单份基线
singles = {}
for p, r in zip(PKLS, rel):
    _, m = evaluate(fuse([p]), r)
    singles[r] = m

ap, macro = evaluate(fuse(PKLS), "WBF融合")
print()
print("=" * 62)
print("单模型:  " + "  ".join("%s=%.4f" % (k, v) for k, v in singles.items()))
print("WBF融合: %.4f    (最高单模型 %.4f, +%.4f)" % (macro, max(singles.values()), macro - max(singles.values())))
if ap:
    print()
    print("逐类 mAP50:")
    for i, n in enumerate(NAMES):
        if i in ap:
            print("  %-9s %.4f" % (n, ap[i]))
if DUMP_PKL:
    dt = fuse(PKLS)
    by_img = {}
    for d in dt:
        by_img.setdefault(d['image_id'], []).append(d)
    out = []
    for iid, ds in by_img.items():
        b = torch.tensor([[d['bbox'][0], d['bbox'][1],
                           d['bbox'][0] + d['bbox'][2], d['bbox'][1] + d['bbox'][3]]
                          for d in ds], dtype=torch.float32)
        s_ = torch.tensor([d['score'] for d in ds], dtype=torch.float32)
        l_ = torch.tensor([d['category_id'] for d in ds], dtype=torch.long)
        out.append(dict(img_id=int(iid),
                        pred_instances=dict(bboxes=b, scores=s_, labels=l_)))
    with open(DUMP_PKL, 'wb') as f:
        pickle.dump(out, f)
    print("融合结果已导出：%s（%d 张图 / %d 框）" % (DUMP_PKL, len(out), len(dt)))
print("WBF_DONE")

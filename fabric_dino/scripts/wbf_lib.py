# -*- coding: utf-8 -*-
"""WBF 自适应融合公共库。

供 scripts/wbf_adaptive.py 与 scripts/search_class_params.py 复用。
所有函数与 scripts/wbf_eval.py 中的对应实现保持数值一致，保证可对照。
"""
import pickle

import numpy as np
import torch


# --------------------------------------------------------------------------
# 数据载入
# --------------------------------------------------------------------------
def load(p):
    """载入 mmdet 风格 pkl -> {img_id: (bboxes(N,4), scores(N,), labels(N,))}"""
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


def dump_preds(dt, path):
    """把融合结果写成 mmdet 风格 pkl（与 wbf_eval.py 的 DUMP_PKL 一致）"""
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
    with open(path, 'wb') as f:
        pickle.dump(out, f)
    return len(out), len(dt)


# --------------------------------------------------------------------------
# IoU
# --------------------------------------------------------------------------
def iou_mat(a, b):
    """a: (N,4), b: (4,) -> (N,)"""
    ix1 = np.maximum(a[:, 0], b[0])
    iy1 = np.maximum(a[:, 1], b[1])
    ix2 = np.minimum(a[:, 2], b[2])
    iy2 = np.minimum(a[:, 3], b[3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / np.maximum(ua, 1e-9)


def iou_1toN(box, gts):
    """box: (4,), gts: (M,4) -> (M,)"""
    if len(gts) == 0:
        return np.zeros(0)
    ix1 = np.maximum(gts[:, 0], box[0])
    iy1 = np.maximum(gts[:, 1], box[1])
    ix2 = np.minimum(gts[:, 2], box[2])
    iy2 = np.minimum(gts[:, 3], box[3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (gts[:, 2] - gts[:, 0]) * (gts[:, 3] - gts[:, 1]) + (box[2] - box[0]) * (box[3] - box[1]) - inter
    return inter / np.maximum(ua, 1e-9)


# --------------------------------------------------------------------------
# NMS（模型内部的同类去重，WBF 前必须做）
# --------------------------------------------------------------------------
def nms_class(boxes, scores, iou_thr=0.55):
    if len(boxes) == 0:
        return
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


# --------------------------------------------------------------------------
# 框变换
# --------------------------------------------------------------------------
def scale_boxes(b, alpha):
    """保持中心不变的等比缩放"""
    if alpha == 1.0 or len(b) == 0:
        return b
    b = np.asarray(b, dtype=np.float64)
    cx = (b[:, 0] + b[:, 2]) / 2.0
    cy = (b[:, 1] + b[:, 3]) / 2.0
    w = (b[:, 2] - b[:, 0]) * alpha
    h = (b[:, 3] - b[:, 1]) * alpha
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


def shift_center(b, dx, dy):
    b = np.asarray(b, dtype=np.float64)
    if dx == 0.0 and dy == 0.0:
        return b
    return np.stack([b[:, 0] + dx, b[:, 1] + dy, b[:, 2] + dx, b[:, 3] + dy], axis=1)


def box_short(b):
    b = np.asarray(b, dtype=np.float64)
    return np.minimum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])


def size_weight(b, size_w, brk):
    """按框短边像素分桶给权重：[s(<brk0), m(<brk1), l(其余)]"""
    if not size_w or len(b) == 0:
        return np.ones(len(b))
    sh = box_short(b)
    w = np.ones(len(b))
    w[sh >= brk[0]] = size_w.get('m', 1.0)
    w[sh >= brk[1]] = size_w.get('l', 1.0)
    w[sh < brk[0]] = size_w.get('s', 1.0)
    return w


# --------------------------------------------------------------------------
# 加权 WBF
# --------------------------------------------------------------------------
def wbf_weighted(boxes, scores, weights, n_models, iou_thr,
                 conf_type='avg', conf_src='raw'):
    """同类内部加权 WBF。

    boxes   : (N,4) 已做过模型内 NMS 的框
    scores  : (N,)  原始分数（用于输出分数的平均）
    weights : (N,)  融合权重 = score * w_m * w_c * w_s
    """
    if len(boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0)
    order = np.argsort(-weights)
    boxes = boxes[order]
    scores = scores[order]
    weights = weights[order]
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
        ob.append(np.average(boxes[idx], axis=0, weights=weights[idx]))
        src = weights[idx] if conf_src == 'weighted' else scores[idx]
        if conf_type == 'max':
            os_.append(float(src.max()))
        else:
            os_.append(float(src.mean() * min(len(idx), n_models) / n_models))
    return np.array(ob), np.array(os_)


# --------------------------------------------------------------------------
# 快速单类 AP50（COCO 风格，用于参数搜索；正式数字仍以 pycocotools 为准）
# --------------------------------------------------------------------------
def ap50_from_dets(gt_by_img, dets, thr=0.5):
    """gt_by_img: {iid: (M,4)}；dets: [(iid, box(4,), score), ...]"""
    npos = int(sum(len(v) for v in gt_by_img.values()))
    if npos == 0:
        return float('nan')
    if not dets:
        return 0.0
    scores = np.array([d[2] for d in dets], dtype=np.float64)
    order = np.argsort(-scores, kind='stable')
    matched = {k: np.zeros(len(v), dtype=bool) for k, v in gt_by_img.items()}
    tp = np.zeros(len(dets))
    fp = np.zeros(len(dets))
    for rank, k in enumerate(order):
        iid, box = dets[k][0], np.asarray(dets[k][1], dtype=np.float64)
        g = gt_by_img.get(iid)
        if g is None or len(g) == 0:
            fp[rank] = 1
            continue
        iou = iou_1toN(box, g)
        iou[matched[iid]] = -1.0
        j = int(np.argmax(iou))
        if iou[j] >= thr:
            tp[rank] = 1
            matched[iid][j] = True
        else:
            fp[rank] = 1
    ctp = np.cumsum(tp)
    cfp = np.cumsum(fp)
    rec = ctp / npos
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    mpre = np.maximum.accumulate(prec[::-1])[::-1]
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], mpre, [0.0]])
    rthr = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(mrec, rthr, side='left')
    idx = np.clip(idx, 0, len(mpre) - 1)
    return float(np.mean(mpre[idx]))

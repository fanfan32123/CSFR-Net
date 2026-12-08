# -*- coding: utf-8 -*-
"""标注粒度诊断：定位 train/test 的框尺度差异，并量化"模型预测框 vs GT 框"的尺度比。

用法：
  python granularity_diag.py <ann_dir> [pred.pkl]

结论要看两件事：
  1) 同一类别在 train 与 test 上的 GT 框尺度分布是否一致（标注粒度是否可比）
  2) 在 test 上，命中框（IoU≥0.5）的 pred/GT 面积比 —— 大于 1 说明模型学到的框比标注松
"""
import json
import os
import pickle
import sys

import numpy as np

ANN = sys.argv[1] if len(sys.argv) > 1 else 'data/fabric_coco_official/annotations'
PRED = sys.argv[2] if len(sys.argv) > 2 else None
MATCH_IOU = 0.5


def load(split):
    d = json.load(open(os.path.join(ANN, 'instances_%s.json' % split)))
    names = {int(c['id']): c['name'] for c in d['categories']}
    per = {}
    for a in d['annotations']:
        x, y, w, h = a['bbox']
        per.setdefault(int(a['category_id']), []).append((w, h, a['image_id']))
    return names, per, d


nt, pt, dt = load('train')
nv, pv, dv = load('val')
ns, ps, ds = load('test')

print('=' * 108)
print('一、GT 框尺度：同一类别在 train / val / test 上的分布')
print('=' * 108)
print('%-9s | %-22s | %-22s | %-22s | %s' %
      ('类别', 'train  中位(w,h) √A', 'val    中位(w,h) √A', 'test   中位(w,h) √A', 'train/test'))
print('-' * 108)


def stat(v):
    a = np.array([[x[0], x[1]] for x in v], dtype=float)
    w, h = np.median(a[:, 0]), np.median(a[:, 1])
    return w, h, float(np.sqrt(w * h)), len(v)


rows = []
for cid, nm in sorted(nt.items(), key=lambda kv: kv[1][0][0]):
    wt, ht, st, ntr = stat(pt.get(cid, []))
    wv, hv, sv, nva = stat(pv.get(cid, []))
    ws, hs, ss, nte = stat(ps.get(cid, []))
    ratio = st / max(ss, 1e-6)
    rows.append((nm, ntr, wv, hv, sv, nva, ws, hs, ss, nte, ratio))
    print('%-9s | %6.1f %6.1f  %6.1f (%4d) | %6.1f %6.1f  %6.1f (%3d) | %6.1f %6.1f  %6.1f (%3d) | %5.2f%s'
          % (nm, wt, ht, st, ntr, wv, hv, sv, nva, ws, hs, ss, nte, ratio,
             '  ⚠' if ratio > 1.3 or ratio < 0.77 else ''))

sq = np.array([r[10] for r in rows])
print('-' * 108)
print('train/test 尺度比 中位 %.2f，最大 %.2f（%s），最小 %.2f（%s）'
      % (np.median(sq), sq.max(), rows[int(np.argmax(sq))][0],
         sq.min(), rows[int(np.argmin(sq))][0]))

# ---------------- 二、预测框 vs GT 框 ----------------
if PRED:
    print()
    print('=' * 108)
    print('二、在 test 上，命中框的 pred/GT 面积比（>1 = 模型框比标注松）')
    print('=' * 108)

    def iou_one(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / ua if ua > 0 else 0.0

    gt_by_img = {}
    for a in ds['annotations']:
        x, y, w, h = a['bbox']
        gt_by_img.setdefault(a['image_id'], []).append(
            [int(a['category_id']), [x, y, x + w, y + h], False])

    with open(PRED, 'rb') as f:
        raw = pickle.load(f)
    import torch
    dets = []
    for e in raw:
        pi = e['pred_instances']
        b = torch.as_tensor(pi['bboxes']).reshape(-1, 4).cpu().float().numpy()
        s = torch.as_tensor(pi['scores']).cpu().float().numpy().ravel()
        lb = torch.as_tensor(pi['labels']).cpu().long().numpy().ravel()
        for box, sc, l in zip(b, s, lb):
            dets.append((int(e['img_id']), int(l), [float(v) for v in box], float(sc)))

    ratios = {}
    for iid, cls, box, sc in sorted(dets, key=lambda x: -x[3]):
        for g in gt_by_img.get(iid, []):
            # 官方数据 cat_id 为 0-based（lj=0 … jiaodai=16），与 pkl 的 label 直接对应，
            # 千万不能 +1 —— 错位后仍能"匹配"出看似合理的比值，是典型陷阱。
            if g[0] != cls or g[2]:
                continue
            if iou_one(box, g[1]) >= MATCH_IOU:
                ga = (g[1][2] - g[1][0]) * (g[1][3] - g[1][1])
                pa = (box[2] - box[0]) * (box[3] - box[1])
                ratios.setdefault(cls, []).append((np.sqrt(pa / ga), sc))
                g[2] = True
                break

    print('%-9s | %-5s | %-24s | %-10s | %-18s' %
          ('类别', '命中', 'pred/GT 边长比 中位(p25,p75)', '最低命中分', '命中GT √A / 漏检GT √A'))
    print('-' * 108)
    for cid, nm in sorted(ns.items(), key=lambda kv: kv[1]):
        r = ratios.get(cid, [])
        gts = [g for g in (x for v in gt_by_img.values() for x in v) if g[0] == cid]
        ms = [np.sqrt((g[1][2] - g[1][0]) * (g[1][3] - g[1][1])) for g in gts if g[2]]
        us = [np.sqrt((g[1][2] - g[1][0]) * (g[1][3] - g[1][1])) for g in gts if not g[2]]
        sz = '%6.1f / %6.1f' % (np.median(ms) if ms else 0,
                                np.median(us) if us else 0)
        if not r:
            print('%-9s | %5d | —                        | —          | %-18s'
                  % (nm, 0, sz))
            continue
        arr = np.array([x[0] for x in r])
        scs = np.array([x[1] for x in r])
        ratio = np.median(arr)
        flag = '  ⚠大' if ratio > 1.25 else ('  ⚠小' if ratio < 0.8 else '')
        print('%-9s | %5d | %6.2f  (%5.2f, %5.2f)%s | %6.3f     | %-18s'
              % (nm, len(r), ratio, np.percentile(arr, 25),
                 np.percentile(arr, 75), flag, np.median(scs), sz))
    print('-' * 108)
    print('边长比 >1 表示模型框比标注更松；"命中GT / 漏检GT"两列差异大 → 漏检与尺度有关。')
else:
    print('\n（未提供预测 pkl，跳过第二部分）')

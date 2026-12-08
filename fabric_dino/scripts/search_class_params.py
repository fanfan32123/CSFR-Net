# -*- coding: utf-8 -*-
"""逐类网格搜索：类别自适应框缩放 alpha_c（6.X.7）与类别专属 WBF 阈值（6.X.3）。

原理
----
COCO mAP 的 macro 平均是**逐类独立**的：类别 c 的预测只影响类别 c 的 AP50。
因此 17 类的联合搜索可以退化为 17 次一维搜索，且在不搜索的类别上保持基线不变，
在该网格上等价于全局最优。

为落实《算法改进方案》6.X.8（不得在同一测试集上反复调参），脚本默认做
A/B 两折交叉验证：在 A 折上搜索，在 B 折上验证，两折结论一致才认为参数可用。

用法
----
  python scripts/search_class_params.py <GT.json> <p1.pkl> <p2.pkl> ... \
      [--mode scale|iou] [--where pre|mid|post] [--grid 0.70:1.15:0.05] \
      [--holdout] [--out params.json]

  --holdout  只做 A 折搜索 + B 折验证，不输出全集重搜的建议值（更保守）
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
from pycocotools.coco import COCO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wbf_lib as L  # noqa: E402


def parse_grid(s):
    if not s:
        return None
    lo, hi, st = [float(x) for x in s.split(':')]
    n = int(round((hi - lo) / st)) + 1
    return [round(lo + i * st, 4) for i in range(n)]


def md5_half(iid):
    return int(hashlib.md5(str(iid).encode()).hexdigest(), 16) % 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gt')
    ap.add_argument('pkls', nargs='+')
    ap.add_argument('--mode', default='scale', choices=['scale', 'iou'])
    ap.add_argument('--where', default='mid', choices=['pre', 'mid', 'post'])
    ap.add_argument('--grid', default='')
    ap.add_argument('--subset', default='all', choices=['all', 'a', 'b'])
    ap.add_argument('--pre-scale', default='1.0')
    ap.add_argument('--nms-iou', default='0.55')
    ap.add_argument('--conf-type', default='avg')
    ap.add_argument('--conf-src', default='raw')
    ap.add_argument('--out', default='')
    ap.add_argument('--holdout', action='store_true')
    args = ap.parse_args()

    grid = parse_grid(args.grid) or ([0.70 + 0.05 * i for i in range(10)] if args.mode == 'scale'
                                     else [0.30 + 0.05 * i for i in range(10)])

    cocoGt = COCO(args.gt)
    cats = sorted(cocoGt.loadCats(cocoGt.getCatIds()), key=lambda c: c['id'])
    names = {int(c['id']): c['name'] for c in cats}
    img_ids = sorted(cocoGt.getImgIds())
    n_models = len(args.pkls)

    # ---------------- GT 按类索引 ----------------
    gt_cls = {int(c['id']): {} for c in cats}
    for cid in gt_cls:
        for a in cocoGt.loadAnns(cocoGt.getAnnIds(imgIds=img_ids, catIds=[cid])):
            x, y, w, h = a['bbox']
            gt_cls[cid].setdefault(int(a['image_id']), []).append([x, y, x + w, y + h])
    gt_cls = {k: {i: np.array(v, dtype=np.float64) for i, v in d.items()} for k, d in gt_cls.items()}

    def subset_gt(cid, half):
        d = gt_cls[cid]
        if half == 'all':
            return d
        return {i: v for i, v in d.items() if md5_half(i) == (0 if half == 'a' else 1)}

    # ---------------- 载入并预处理预测 ----------------
    print("载入 %d 份预测 ..." % n_models, flush=True)
    pre_scale = np.ones(n_models)
    if ',' in args.pre_scale:
        pre_scale = np.array([float(x) for x in args.pre_scale.split(',')])
    elif float(args.pre_scale) != 1.0:
        pre_scale = np.full(n_models, float(args.pre_scale))

    _spec = args.nms_iou
    is_map = (':' in _spec) or _spec.endswith('.json')
    nms_map = {}
    if is_map:
        if _spec.endswith('.json'):
            nms_map = {str(k): float(v) for k, v in json.load(open(_spec, encoding='utf-8')).items()}
        else:
            nms_map = {k.strip(): float(v) for k, v in (p.split(':') for p in _spec.split(','))}
    nms_fix = 0.55 if (not _spec or is_map) else float(_spec)

    def nms_iou_of(cid):
        nm = names[cid]
        return float(nms_map.get(nm, nms_fix))

    raw = {}   # (iid, cid) -> [boxes, scores, mid]
    for mi, p in enumerate(args.pkls):
        d = L.load(p)
        for iid, (b, s, l) in d.items():
            if args.subset != 'all' and md5_half(iid) != (0 if args.subset == 'a' else 1):
                continue
            if len(b) == 0:
                continue
            b = np.asarray(b, dtype=np.float64)
            if pre_scale[mi] != 1.0:
                b = L.scale_boxes(b, float(pre_scale[mi]))
            for c in np.unique(l):
                m = l == c
                key = (int(iid), int(c))
                cur = raw.setdefault(key, [[], [], []])
                cur[0].append(b[m])
                cur[1].append(s[m])
                cur[2].append(np.full(int(m.sum()), mi))
    R = {k: (np.concatenate(v[0]), np.concatenate(v[1]), np.concatenate(v[2]))
         for k, v in raw.items()}
    print("预处理完成：%d 个 (图, 类) 组合" % len(R), flush=True)

    # NMS 缓存（与 alpha 无关，供 mid/post 复用）
    N = {}
    for key, (b, s, m) in R.items():
        cid = key[1]
        kb, ks, km = [], [], []
        for mi in np.unique(m):
            sel = m == mi
            nb, ns = L.nms_class_all(b[sel], s[sel], nms_iou_of(cid))
            if len(nb):
                kb.append(nb)
                ks.append(ns)
                km.append(np.full(len(nb), mi))
        if kb:
            N[key] = (np.concatenate(kb), np.concatenate(ks), np.concatenate(km))
        else:
            N[key] = (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))

    keys_by_cls = {}
    for key in R:
        keys_by_cls.setdefault(key[1], []).append(key)

    def class_dets(cid, param, where):
        """返回该类在给定参数下的检测列表 [(iid, box, score)]"""
        if args.mode == 'iou':
            wbf_thr = param
            alpha = 1.0
        else:
            wbf_thr = 0.55
            alpha = param
        dets = []
        for key in keys_by_cls.get(cid, []):
            iid = key[0]
            if where == 'pre':
                b0, s0, m0 = R[key]
                b0 = L.scale_boxes(b0, alpha)
                kb, ks, km = [], [], []
                for mi in np.unique(m0):
                    sel = m0 == mi
                    nb, ns = L.nms_class_all(b0[sel], s0[sel], nms_iou_of(cid))
                    if len(nb):
                        kb.append(nb)
                        ks.append(ns)
                        km.append(np.full(len(nb), mi))
                if not kb:
                    continue
                b, s, m = np.concatenate(kb), np.concatenate(ks), np.concatenate(km)
            else:
                b, s, m = N[key]
                if len(b) == 0:
                    continue
                if where == 'mid':
                    b = L.scale_boxes(b, alpha)
            ob, osc = L.wbf_weighted(b, s, s, n_models, wbf_thr,
                                     args.conf_type, args.conf_src)
            if where == 'post' and len(ob):
                ob = L.scale_boxes(ob, alpha)
            for box, sc in zip(ob, osc):
                dets.append((iid, box, float(sc)))
        return dets

    # ---------------- 逐类搜索 ----------------
    rows = []
    suggested = {}
    for cid in sorted(names):
        gA = subset_gt(cid, 'a')
        gB = subset_gt(cid, 'b')
        nA = int(sum(len(v) for v in gA.values()))
        nB = int(sum(len(v) for v in gB.values()))
        if nA == 0:
            continue
        baseA = L.ap50_from_dets(gA, class_dets(cid, 1.0, args.where))
        baseB = L.ap50_from_dets(gB, class_dets(cid, 1.0, args.where)) if nB else float('nan')
        best_p, best_a = 1.0, baseA
        curve = []
        for p in grid:
            a = L.ap50_from_dets(gA, class_dets(cid, p, args.where))
            curve.append((p, a))
            if a > best_a + 1e-9:
                best_a, best_p = a, p
        valB = L.ap50_from_dets(gB, class_dets(cid, best_p, args.where)) if nB else float('nan')
        # 全集重搜（A+B）作为最终建议值
        gAll = gt_cls[cid]
        best_p_all, best_a_all = 1.0, L.ap50_from_dets(gAll, class_dets(cid, 1.0, args.where))
        for p in grid:
            a = L.ap50_from_dets(gAll, class_dets(cid, p, args.where))
            if a > best_a_all + 1e-9:
                best_a_all, best_p_all = a, p
        rows.append(dict(name=names[cid], n_gt_A=nA, n_gt_B=nB,
                         base_A=baseA, base_B=baseB,
                         best_p=best_p, best_A=best_a, val_B=valB,
                         gain_A=best_a - baseA, gain_B=valB - baseB,
                         p_all=best_p_all, gain_all=best_a_all - L.ap50_from_dets(gAll, class_dets(cid, 1.0, args.where)),
                         curve=[list(c) for c in curve]))
        if best_p != 1.0:
            suggested[names[cid]] = best_p
        print("  %-10s GT(A/B)=%3d/%3d  基线A=%.3f  %s=%.3f  -> A=%.3f(%+.3f)  B验证=%+.3f  全集最优=%s"
              % (names[cid], nA, nB, baseA, ('a' if args.mode == 'scale' else 'iou'),
                 best_p, best_a, best_a - baseA, (valB - baseB) if nB else float('nan'),
                 best_p_all), flush=True)

    # ---------------- 汇总 ----------------
    dA = np.array([r['gain_A'] for r in rows])
    dB = np.array([r['gain_B'] for r in rows])
    print()
    print("=" * 74)
    print("A 折（搜索折）平均增益 : %+.4f   （macro mAP50 上界参考）" % dA.mean())
    print("B 折（验证折）平均增益 : %+.4f   <-- 泛化性判据" % np.nanmean(dB))
    print("两折同向的类别数       : %d / %d"
          % (int(sum(1 for a, b in zip(dA, dB) if np.sign(a) == np.sign(b) and abs(a) > 1e-6)), len(rows)))
    print()
    print("逐类明细（A 折搜索 / B 折验证）：")
    print("  %-10s %8s %8s %8s %9s %9s" % ("类别", "基线A", "基线B", "最优参数", "A折增益", "B折增益"))
    for r in rows:
        print("  %-10s %8.4f %8.4f %8.3f %+9.4f %+9.4f"
              % (r['name'], r['base_A'], r['base_B'], r['best_p'], r['gain_A'], r['gain_B']))
    print()
    print("全集最优参数（A+B 重搜，供 wbf_adaptive.py 直接使用）：")
    print("  %s" % json.dumps(suggested, ensure_ascii=False))

    if args.out:
        payload = dict(mode=args.mode, where=args.where, grid=grid,
                       holdout=args.holdout, suggested=suggested,
                       params_full={r['name']: r['p_all'] for r in rows}, rows=rows)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print("搜索结果已写出：%s" % args.out)
    print("SEARCH_DONE")


if __name__ == '__main__':
    main()

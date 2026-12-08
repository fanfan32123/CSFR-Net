# -*- coding: utf-8 -*-
"""重复随机交叉验证：估计后处理参数的**泛化增益**。

背景
----
《算法改进方案》6.X.8 明确指出「持续针对同一个测试集调参容易过拟合」。
本项目测试集只有 273 张图，逐类 GT 少则 4 个框、多则几十个框，
单次 A/B 折的指标波动可以大到 ±0.3（例如 bj 类 A 折 0.282 / B 折 0.778）。
在这种规模下，任何单次搜索得到的「最优参数 + 增益」几乎都是噪声。

本脚本用 N 次随机 2 折交叉验证，报告
    「A 折选出的参数落到 B 折上的增益」的分布（均值 / 标准差 / 为正比例），
只有显著为正（均值 >> 标准差）的方向才允许进入最终方案。

用法
----
  python scripts/cv_search.py <GT.json> <p1.pkl> ... \
      --param global_scale|class_scale|class_iou \
      --where pre|mid|post --grid 0.80:1.15:0.05 --repeats 10
"""
import argparse
import json
import os
import sys

import numpy as np
from pycocotools.coco import COCO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wbf_lib as L  # noqa: E402


def parse_grid(s, lo=0.70, hi=1.20, st=0.05):
    if not s:
        return [round(lo + st * i, 4) for i in range(int(round((hi - lo) / st)) + 1)]
    a, b, c = [float(x) for x in s.split(':')]
    return [round(a + c * i, 4) for i in range(int(round((b - a) / c)) + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gt')
    ap.add_argument('pkls', nargs='+')
    ap.add_argument('--param', default='global_scale',
                    choices=['global_scale', 'class_scale', 'class_iou'])
    ap.add_argument('--where', default='mid', choices=['pre', 'mid', 'post'])
    ap.add_argument('--grid', default='')
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--ratio', type=float, default=0.5, help='搜索折占比')
    ap.add_argument('--pre-scale', default='1.0')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    grid = parse_grid(args.grid)
    cocoGt = COCO(args.gt)
    cats = sorted(cocoGt.loadCats(cocoGt.getCatIds()), key=lambda c: c['id'])
    names = {int(c['id']): c['name'] for c in cats}
    img_ids = sorted(cocoGt.getImgIds())
    n_models = len(args.pkls)

    gt_cls = {}
    for cid in names:
        d = {}
        for a in cocoGt.loadAnns(cocoGt.getAnnIds(imgIds=img_ids, catIds=[cid])):
            x, y, w, h = a['bbox']
            d.setdefault(int(a['image_id']), []).append([x, y, x + w, y + h])
        gt_cls[cid] = {i: np.array(v, dtype=np.float64) for i, v in d.items()}

    # ---------- 载入预测 + 模型内 NMS ----------
    pre = np.ones(n_models)
    if ',' in args.pre_scale:
        pre = np.array([float(x) for x in args.pre_scale.split(',')])
    elif float(args.pre_scale) != 1.0:
        pre = np.full(n_models, float(args.pre_scale))

    print("载入 %d 份预测 ..." % n_models, flush=True)
    raw = {}
    for mi, p in enumerate(args.pkls):
        d = L.load(p)
        for iid, (b, s, l) in d.items():
            if len(b) == 0:
                continue
            b = np.asarray(b, dtype=np.float64)
            if pre[mi] != 1.0:
                b = L.scale_boxes(b, float(pre[mi]))
            for c in np.unique(l):
                m = l == c
                cur = raw.setdefault((int(iid), int(c)), [[], [], []])
                cur[0].append(b[m])
                cur[1].append(s[m])
                cur[2].append(np.full(int(m.sum()), mi))
    R = {k: (np.concatenate(v[0]), np.concatenate(v[1]), np.concatenate(v[2]))
         for k, v in raw.items()}
    keys_by_cls = {}
    for k in R:
        keys_by_cls.setdefault(k[1], []).append(k)
    print("预处理完成：%d 个 (图,类) 组合" % len(R), flush=True)

    # NMS 结果缓存（与 alpha 无关）
    NC = {}
    for key, (b, s, m) in R.items():
        kb, ks, km = [], [], []
        for mi in np.unique(m):
            sel = m == mi
            nb, ns = L.nms_class_all(b[sel], s[sel], 0.55)
            if len(nb):
                kb.append(nb)
                ks.append(ns)
                km.append(np.full(len(nb), mi))
        NC[key] = (np.concatenate(kb), np.concatenate(ks), np.concatenate(km)) if kb \
            else (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))

    _dets_cache = {}

    def dets_of(cid, param):
        """param: class_scale/iou -> 该类的标量；global_scale -> 全局标量"""
        key = (cid, round(float(param), 4))
        if key in _dets_cache:
            return _dets_cache[key]
        where = args.where
        is_iou = args.param == 'class_iou'
        wbf_thr = float(param) if is_iou else 0.55
        alpha = 1.0 if is_iou else float(param)
        out = []
        for k in keys_by_cls.get(cid, []):
            iid = k[0]
            if where == 'pre':
                b0, s0, m0 = R[k]
                b0 = L.scale_boxes(b0, alpha)
                kb, ks, km = [], [], []
                for mi in np.unique(m0):
                    sel = m0 == mi
                    nb, ns = L.nms_class_all(b0[sel], s0[sel], 0.55)
                    if len(nb):
                        kb.append(nb)
                        ks.append(ns)
                        km.append(np.full(len(nb), mi))
                if not kb:
                    continue
                b, s, m = np.concatenate(kb), np.concatenate(ks), np.concatenate(km)
            else:
                b, s, m = NC[k]
                if len(b) == 0:
                    continue
                if where == 'mid':
                    b = L.scale_boxes(b, alpha)
            ob, osc = L.wbf_weighted(b, s, s, n_models, wbf_thr, 'avg', 'raw')
            if where == 'post' and len(ob):
                ob = L.scale_boxes(ob, alpha)
            for box, sc in zip(ob, osc):
                out.append((iid, box, float(sc)))
        _dets_cache[key] = out
        return out

    def macro_ap(sel, param_map):
        """param_map: {cid: param}；sel: set of iid"""
        aps = []
        for cid in sorted(names):
            g = {i: v for i, v in gt_cls[cid].items() if i in sel}
            if not g:
                continue
            d = [x for x in dets_of(cid, param_map[cid]) if x[0] in sel]
            aps.append(L.ap50_from_dets(g, d))
        return (float(np.mean(aps)) if aps else 0.0), aps

    cls_ok = [c for c in sorted(names) if sum(len(v) for v in gt_cls[c].values()) > 0]
    ids = np.array([i for i in img_ids if any(i in gt_cls[c] or True for c in cls_ok)])

    print("参数类型=%s  where=%s  网格=%d 值  重复=%d 次\n"
          % (args.param, args.where, len(grid), args.repeats), flush=True)

    per_repeat = []
    cls_gain = {c: [] for c in cls_ok}

    for rip in range(args.repeats):
        rng = np.random.default_rng(1000 + rip)
        perm = rng.permutation(ids)
        nsel = int(len(perm) * args.ratio)
        selA = set(perm[:nsel].tolist())
        selB = set(perm[nsel:].tolist())

        if args.param == 'global_scale':
            curve = []
            for p in grid:
                m, _ = macro_ap(selA, {c: p for c in cls_ok})
                curve.append((p, m))
            best_p = max(curve, key=lambda x: x[1])[0]
            baseA, _ = macro_ap(selA, {c: 1.0 for c in cls_ok})
            baseB, _ = macro_ap(selB, {c: 1.0 for c in cls_ok})
            bestB, _ = macro_ap(selB, {c: best_p for c in cls_ok})
            per_repeat.append((best_p, bestB - baseB, bestB, baseB))
            print("  rep%-2d  A折选中 alpha=%.2f (A:+%+.4f)  ->  B折 %+.4f  [baseB=%.4f]"
                  % (rip, best_p, max(curve, key=lambda x: x[1])[1] - baseA,
                     bestB - baseB, baseB), flush=True)
        else:
            gains = []
            for c in cls_ok:
                curve = [(p, L.ap50_from_dets(
                    {i: v for i, v in gt_cls[c].items() if i in selA},
                    [x for x in dets_of(c, p) if x[0] in selA])) for p in grid]
                bA = L.ap50_from_dets({i: v for i, v in gt_cls[c].items() if i in selA},
                                      [x for x in dets_of(c, 1.0 if args.param == 'class_scale' else 0.55)
                                       if x[0] in selA])
                bp = max(curve, key=lambda x: x[1])
                best_p = bp[0] if bp[1] > bA + 1e-9 else (1.0 if args.param == 'class_scale' else 0.55)
                gB = {i: v for i, v in gt_cls[c].items() if i in selB}
                bB = L.ap50_from_dets(gB, [x for x in dets_of(c, 1.0 if args.param == 'class_scale' else 0.55)
                                           if x[0] in selB])
                vB = L.ap50_from_dets(gB, [x for x in dets_of(c, best_p) if x[0] in selB])
                cls_gain[c].append(vB - bB)
                gains.append(vB - bB)
            per_repeat.append((None, float(np.mean(gains)), None, None))
            print("  rep%-2d  逐类搜索后 B 折平均增益 %+.4f" % (rip, float(np.mean(gains))), flush=True)

    print()
    print("=" * 74)
    g = np.array([x[1] for x in per_repeat], dtype=np.float64)
    print("【%s @ %s】%d 次重复的 B 折（验证折）增益：" % (args.param, args.where, args.repeats))
    print("   均值   = %+.4f" % g.mean())
    print("   标准差 = %.4f" % g.std(ddof=1))
    print("   为正   = %d / %d" % (int((g > 0).sum()), len(g)))
    print("   t 值   = %.2f  (|t|>2 才算有统计意义)" % (g.mean() / (g.std(ddof=1) / np.sqrt(len(g)) + 1e-12)))
    if args.param == 'global_scale':
        print("   A 折选中的 alpha 分布：%s" % [x[0] for x in per_repeat])

    if args.param != 'global_scale':
        print()
        print("逐类 B 折增益（%.0f 次重复的均值 ± 标准差）：" % args.repeats)
        rows = []
        for c in cls_ok:
            v = np.array(cls_gain[c], dtype=np.float64)
            rows.append((names[c], v.mean(), v.std(ddof=1), int((v > 0).sum()), sum(len(x) for x in gt_cls[c].values())))
        rows.sort(key=lambda r: -r[1])
        for nm, mu, sd, pos, ngt in rows:
            flag = '  <== 稳定为正' if (mu > 0 and mu > sd) else ''
            print("   %-10s %+.4f ± %.4f   为正 %2d/%d   GT框=%d%s"
                  % (nm, mu, sd, pos, args.repeats, ngt, flag))

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(dict(param=args.param, where=args.where, grid=grid,
                           repeats=args.repeats,
                           gains=[float(x) for x in g],
                           best_params=[x[0] for x in per_repeat],
                           per_class={names[c]: [float(x) for x in cls_gain[c]] for c in cls_ok},
                           summary=dict(mean=float(g.mean()), std=float(g.std(ddof=1)),
                                        pos=int((g > 0).sum()), n=len(g))),
                      f, ensure_ascii=False, indent=2)
        print("\n结果已写出：%s" % args.out)
    print("CV_DONE")


if __name__ == '__main__':
    main()

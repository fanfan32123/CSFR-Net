# -*- coding: utf-8 -*-
"""直接对 mmdet 风格 pkl 做 pycocotools 评测（不做任何 NMS/WBF 后处理）。

用法：
  python scripts/eval_pkl.py <GT.json> <pkl1> [pkl2 ...] [--per-class] [--subset a|b|all]
"""
import argparse
import hashlib
import pickle

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def load_dets(p):
    with open(p, 'rb') as f:
        raw = pickle.load(f)
    out = []
    for e in raw:
        pi = e['pred_instances']
        b = np.asarray(pi['bboxes']).reshape(-1, 4)
        s = np.asarray(pi['scores']).ravel()
        l = np.asarray(pi['labels']).ravel()
        for k in range(len(b)):
            out.append(dict(image_id=int(e['img_id']), category_id=int(l[k]),
                            bbox=[float(b[k, 0]), float(b[k, 1]),
                                  float(b[k, 2] - b[k, 0]), float(b[k, 3] - b[k, 1])],
                            score=float(s[k])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gt')
    ap.add_argument('pkls', nargs='+')
    ap.add_argument('--per-class', action='store_true')
    ap.add_argument('--subset', default='all', choices=['all', 'a', 'b'])
    args = ap.parse_args()

    def keep(iid):
        if args.subset == 'all':
            return True
        h = int(hashlib.md5(str(iid).encode()).hexdigest(), 16) % 2
        return (h == 0) if args.subset == 'a' else (h == 1)

    g = COCO(args.gt)
    cats = sorted(g.loadCats(g.getCatIds()), key=lambda c: c['id'])
    names = {int(c['id']): c['name'] for c in cats}
    img_ids = [i for i in sorted(g.getImgIds()) if keep(i)]

    results = {}
    for p in args.pkls:
        dt = [d for d in load_dets(p) if keep(d['image_id'])]
        cdt = g.loadRes(dt)
        e = COCOeval(g, cdt, 'bbox')
        e.params.imgIds = img_ids
        e.evaluate()
        e.accumulate()
        # 本机 pycocotools 的 accumulate() 不填 e.stats，统一自己从 precision 算
        pr = e.eval['precision']            # (T, R, K, A, M)
        tv = pr[:, :, :, 0, 2]
        map5095 = float(np.mean([np.mean(x[x > -1]) if (x > -1).any() else 0.0 for x in tv]))
        ap50 = {}
        for k, c in enumerate(sorted(g.getCatIds())):
            x = pr[0, :, k, 0, 2]
            ap50[int(c)] = float(np.mean(x[x > -1])) if (x > -1).any() else 0.0
        macro = float(np.mean(list(ap50.values())))
        results[p] = ap50
        print("%-46s mAP50-95=%.4f  macro_mAP50=%.4f  (%d 框, subset=%s)"
              % (p.split('/')[-1], map5095, macro, len(dt), args.subset))
    if args.per_class and len(results) > 1:
        keys = list(results)
        print()
        print("%-10s %s" % ("类别", "".join("%14s" % k.split('/')[-1][:13] for k in keys)))
        for c in sorted(names):
            print("%-10s %s" % (names[c], "".join("%14.4f" % results[k][c] for k in keys)))
        print("%-10s %s" % ("macro", "".join("%14.4f" % np.mean(list(results[k].values())) for k in keys)))
    print("EVAL_DONE")


if __name__ == '__main__':
    main()

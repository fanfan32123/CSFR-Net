"""按类路由的 **交叉验证** 版本：路由规则在 A 折上选、在 B 折上测，反之亦然。

避免「用测试集自己的逐类 AP 选路由」的数据窥探问题。

用法（fabric_dino/ 下）：
    python scripts/route_cv.py <gt.json> <pkl_A> <pkl_B> [--out merged.pkl]

折划分与 eval_pkl.py 的 --subset 完全一致：md5(str(img_id)) % 2，0=a 1=b。
"""
import argparse
import hashlib
import json
import pickle

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def fold_of(iid):
    return int(hashlib.md5(str(iid).encode()).hexdigest(), 16) % 2


def load_dets(path):
    raw = pickle.load(open(path, 'rb'))
    out = {}
    for e in raw:
        pi = e['pred_instances']
        bb = np.asarray(pi['bboxes'], dtype=np.float32).reshape(-1, 4)
        sc = np.asarray(pi['scores'], dtype=np.float32).ravel()
        lb = np.asarray(pi['labels']).ravel().astype(int)
        out[int(e['img_id'])] = (bb, sc, lb)
    return out


def ap50_per_class(gt, dets, img_ids, cat_ids):
    """在给定图片子集上，逐类算 AP50。

    注意：pycocotools 的 E.stats 只有调用 summarize() 才会被填充，
    这里直接读 E.eval['precision']（形状 [T, R, K, A, M]），避免多余的打印。
    """
    ids = set(img_ids)
    sub = {
        'images': [im for im in gt['images'] if im['id'] in ids],
        'annotations': [a for a in gt['annotations'] if a['image_id'] in ids],
        'categories': gt['categories'],
    }
    cg = COCO()
    cg.dataset = sub
    cg.createIndex()

    res = []
    for iid in img_ids:
        if iid not in dets:
            continue
        bb, sc, lb = dets[iid]
        for (x1, y1, x2, y2), s, c in zip(bb, sc, lb):
            # pkl 里的 label 已是 0-based，与 GT 的 category_id 一致，不要 +1
            res.append({'image_id': int(iid), 'category_id': int(c),
                        'bbox': [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        'score': float(s)})

    out = {c: 0.0 for c in cat_ids}
    if not res:
        return out

    cd = cg.loadRes(res)
    E = COCOeval(cg, cd, 'bbox')
    E.evaluate()
    E.accumulate()

    # evaluate() 内部会重建 params.catIds 为「子集中实际出现的类别」
    order = list(E.params.catIds)
    prec = E.eval['precision']            # [T, R, K, A, M]
    for c in cat_ids:
        if c not in order:
            continue
        k = order.index(c)
        p = prec[0, :, k, 0, -1]          # IoU=0.50, area=all, maxDets=100
        p = p[p > -1]
        out[c] = float(p.mean()) if p.size else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gt')
    ap.add_argument('pkl_a')
    ap.add_argument('pkl_b')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    gt = json.load(open(args.gt))
    dets_a = load_dets(args.pkl_a)
    dets_b = load_dets(args.pkl_b)
    img_ids = sorted(dets_a.keys())
    cat_ids = sorted(c['id'] for c in gt['categories'])
    names = {c['id']: c['name'] for c in gt['categories']}

    folds = {0: [i for i in img_ids if fold_of(i) == 0],
             1: [i for i in img_ids if fold_of(i) == 1]}
    print('折划分: a=%d 张, b=%d 张' % (len(folds[0]), len(folds[1])))

    merged = {}
    routes = {}
    for train_f in (0, 1):
        test_f = 1 - train_f
        aa = ap50_per_class(gt, dets_a, folds[train_f], cat_ids)
        ab = ap50_per_class(gt, dets_b, folds[train_f], cat_ids)
        # 路由结果：B 更好的类交给 B
        route = {c for c in cat_ids if ab[c] > aa[c]}
        routes[train_f] = route
        print('\n[在 %s 折上选路由 → 应用到 %s 折]' %
              ('a' if train_f == 0 else 'b', 'a' if test_f == 0 else 'b'))
        print('  交给 B(DINO) 的类 %d 个: %s' %
              (len(route), ', '.join(names[c] for c in sorted(route))))
        print('  仍用 A(YOLO) 的类 %d 个: %s' %
              (len(cat_ids) - len(route), ', '.join(names[c] for c in sorted(set(cat_ids) - route))))

        for iid in folds[test_f]:
            ba, sa, la = dets_a[iid]
            bb, sb, lb = dets_b[iid]
            ka = ~np.isin(la, list(route))
            kb = np.isin(lb, list(route))
            merged[iid] = (np.concatenate([ba[ka], bb[kb]], 0),
                           np.concatenate([sa[ka], sb[kb]], 0),
                           np.concatenate([la[ka], lb[kb]], 0))

    # 全测试集评估
    sub = {'images': [im for im in gt['images'] if im['id'] in merged],
           'annotations': [a for a in gt['annotations'] if a['image_id'] in merged],
           'categories': gt['categories']}
    cg = COCO()
    cg.dataset = sub
    cg.createIndex()
    res = []
    for iid, (bb, sc, lb) in merged.items():
        for (x1, y1, x2, y2), s, c in zip(bb, sc, lb):
            res.append({'image_id': int(iid), 'category_id': int(c),
                        'bbox': [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        'score': float(s)})
    cd = cg.loadRes(res)
    E = COCOeval(cg, cd, 'bbox')
    E.evaluate()
    E.accumulate()
    prec = E.eval['precision']            # [T, R, K, A, M]
    vals = []
    for k in range(len(E.params.catIds)):
        p = prec[0, :, k, 0, -1]
        p = p[p > -1]
        vals.append(p.mean() if p.size else 0.0)
    macro = float(np.mean(vals))
    allp = prec[:, :, :, 0, -1]
    allp = allp[allp > -1]
    m5095 = float(allp.mean()) if allp.size else 0.0

    print('\n=== 交叉验证后的路由方案 ===')
    print('  macro mAP50 = %.4f | mAP50-95 = %.4f | 框数 %d' % (macro, m5095, len(res)))

    if args.out:
        out = []
        for iid in sorted(merged):
            bb, sc, lb = merged[iid]
            out.append({'img_id': iid,
                        'pred_instances': {'bboxes': bb, 'scores': sc, 'labels': lb}})
        pickle.dump(out, open(args.out, 'wb'))
        print('  已保存 -> %s' % args.out)


if __name__ == '__main__':
    main()

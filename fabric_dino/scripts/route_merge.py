"""按类别路由合并两份预测：route 指定的类取 B（如 DINO），其余取 A（如 YOLO）。

用法（fabric_dino/ 下）：
    python scripts/route_merge.py <gt.json> <pkl_A> <pkl_B> <逗号分隔的类id> <out.pkl>

类 id 0..16 对应：lj bd heidian wy zyc zmty cq zj bj jt yy bmss zy pd HD cy jiaodai
"""
import pickle
import sys

import numpy as np

GT, PA, PB, ROUTE, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
route = set(int(x) for x in ROUTE.split(',') if x.strip() != '')


def unpack(e):
    pi = e['pred_instances']
    bb = np.asarray(pi['bboxes'], dtype=np.float32).reshape(-1, 4)
    sc = np.asarray(pi['scores'], dtype=np.float32).ravel()
    lb = np.asarray(pi['labels']).ravel().astype(np.int64)
    return bb, sc, lb


a = pickle.load(open(PA, 'rb'))
b = pickle.load(open(PB, 'rb'))
assert len(a) == len(b), (len(a), len(b))

out = []
stat = {c: 0 for c in route}
for ea, eb in zip(a, b):
    ia, ib = int(ea['img_id']), int(eb['img_id'])
    assert ia == ib, (ia, ib)
    ba, sa, la = unpack(ea)
    bb, sb, lb = unpack(eb)

    keep_a = np.ones(len(la), dtype=bool) if not route else ~np.isin(la, list(route))
    keep_b = np.isin(lb, list(route))
    for c in lb[keep_b]:
        stat[int(c)] += 1

    B = np.concatenate([ba[keep_a], bb[keep_b]], 0)
    S = np.concatenate([sa[keep_a], sb[keep_b]], 0)
    L = np.concatenate([la[keep_a], lb[keep_b]], 0)
    out.append({'img_id': ia,
                'pred_instances': {'bboxes': B, 'scores': S, 'labels': L}})

pickle.dump(out, open(OUT, 'wb'))
n_box = sum(len(e['pred_instances']['labels']) for e in out)
print('已合并 -> %s | 图片 %d 张 | 总框 %d' % (OUT, len(out), n_box))
print('路由到 B 的类:', sorted(route))
print('各路由类保留框数:', {k: v for k, v in sorted(stat.items())})

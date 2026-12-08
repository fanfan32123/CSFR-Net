# -*- coding: utf-8 -*-
"""6.X.4 难负样本结构分析：把「未匹配预测框」拆成三类，判断挖负样本能解决多少。

对每个分数高于阈值的预测框，若它所在类别中没有任何 GT 与之 IoU>=0.5，则它是候选误检。
再按它与**全图所有 GT**（不限类别）的关系分成：

  A. 纯背景误检   —— 与任何 GT 的 IoU 都 < 0.1
                      => 模型对背景纹理的凭空响应，**负样本挖掘可以直接压制**
  B. 定位不准     —— 存在 GT 使 0.1 <= IoU < 0.5（同类）
                      => 位置/尺度偏了，本质是定位问题而非误检，**只能靠框回归/精修**
  C. 类别混淆     —— 存在 GT 使 IoU >= 0.5 但类别不同
                      => 分类问题，**要靠分类头/难例**

这三类的占比决定了 6.X.4（挖负样本）的真实收益上限：
如果 A 占比很低，说明「误检」大多是 B/C 伪装的，挖背景负样本基本没用。
"""
import argparse
import json
import os
import sys

import numpy as np
from pycocotools.coco import COCO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wbf_lib as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gt')
    ap.add_argument('pkls', nargs='+')
    ap.add_argument('--conf', type=float, default=0.05)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    coco = COCO(args.gt)
    cats = sorted(coco.loadCats(coco.getCatIds()), key=lambda c: c['id'])
    names = {int(c['id']): c['name'] for c in cats}
    img_ids = sorted(coco.getImgIds())

    GT_ALL = {}
    for a in coco.loadAnns(coco.getAnnIds(imgIds=img_ids)):
        x, y, w, h = a['bbox']
        GT_ALL.setdefault(int(a['image_id']), []).append(
            (int(a['category_id']), np.array([x, y, x + w, y + h], dtype=np.float64)))
    for k in GT_ALL:
        GT_ALL[k] = list(GT_ALL[k])
    n_gt = sum(len(v) for v in GT_ALL.values())

    per = [L.load(p) for p in args.pkls]
    # 合并所有模型的预测（这里不融合，只看「模型集体认为有东西」的框）
    merged = {}
    for d in per:
        for iid, (b, s, l) in d.items():
            cur = merged.setdefault(iid, [[], [], []])
            cur[0].append(np.asarray(b, dtype=np.float64))
            cur[1].append(np.asarray(s, dtype=np.float64))
            cur[2].append(np.asarray(l, dtype=np.int64))
    merged = {k: (np.concatenate(v[0]), np.concatenate(v[1]), np.concatenate(v[2]))
              for k, v in merged.items()}

    stat = {}
    hist = {'A': [], 'B': [], 'C': []}
    n_pred = 0
    for iid in sorted(merged):
        b, s, l = merged[iid]
        gts = GT_ALL.get(iid, [])
        gboxes = np.array([g[1] for g in gts]) if gts else np.zeros((0, 4))
        gcids = np.array([g[0] for g in gts], dtype=np.int64) if gts else np.zeros(0, dtype=np.int64)
        for k in range(len(b)):
            if s[k] < args.conf:
                continue
            n_pred += 1
            c = int(l[k])
            st = stat.setdefault(c, dict(pred=0, hit=0, A=0, B=0, C=0, B_iou=[]))
            st['pred'] += 1
            if len(gboxes) == 0:
                st['A'] += 1
                hist['A'].append(float(s[k]))
                continue
            iou = L.iou_1toN(b[k], gboxes)
            j = int(np.argmax(iou))
            # 同类最佳 IoU
            same = gcids == c
            best_same = float(iou[same].max()) if same.any() else 0.0
            if best_same >= 0.5:
                st['hit'] += 1
                continue
            if float(iou[j]) >= 0.5:
                st['C'] += 1
                hist['C'].append(float(s[k]))
            elif float(iou[j]) >= 0.1:
                st['B'] += 1
                st['B_iou'].append(best_same)
                hist['B'].append(float(s[k]))
            else:
                st['A'] += 1
                hist['A'].append(float(s[k]))

    print("GT 框总数 = %d   参与统计的预测框 = %d（分数 >= %.2f）" % (n_gt, n_pred, args.conf))
    print()
    print("%-10s %7s %7s %7s %7s %7s   %s" % ("类别", "预测", "命中", "A背景", "B定位", "C类混", "B 的平均 IoU"))
    print("-" * 78)
    tot = dict(pred=0, hit=0, A=0, B=0, C=0)
    for c in sorted(stat, key=lambda x: -(stat[x]['A'])):
        st = stat[c]
        for k in tot:
            tot[k] += st[k]
        bi = np.mean(st['B_iou']) if st['B_iou'] else float('nan')
        print("%-10s %7d %7d %7d %7d %7d   %.3f"
              % (names[c], st['pred'], st['hit'], st['A'], st['B'], st['C'], bi))
    print("-" * 78)
    print("%-10s %7d %7d %7d %7d %7d" % ("合计", tot['pred'], tot['hit'], tot['A'], tot['B'], tot['C']))

    miss = tot['pred'] - tot['hit']
    print()
    print("未命中框共 %d 个，构成如下：" % miss)
    for k, label in (('A', '纯背景误检（负样本挖掘可解）'),
                     ('B', '定位不准（需框回归/精修）'),
                     ('C', '类别混淆（需分类能力）')):
        n = tot[k]
        print("   %s  %6d  占未命中 %5.1f%%   占全部预测 %5.1f%%"
              % (label, n, 100.0 * n / max(miss, 1), 100.0 * n / max(tot['pred'], 1)))
    for k in ('A', 'B', 'C'):
        if hist[k]:
            v = np.array(hist[k])
            print("   %s 类误检分数分布： P50=%.3f  P90=%.3f  最高=%.3f" % (k, np.percentile(v, 50),
                                                                     np.percentile(v, 90), v.max()))
    print()
    print("=> 若 A 占比很低，说明《算法改进方案》6.X.4 的「挖背景负样本」收益有限，")
    print("   因为被当作误检的框其实是定位偏差（B）或类别错（C）。")

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(dict(tot=tot, per_class={names[c]: stat[c] for c in stat}),
                      f, ensure_ascii=False, indent=2, default=float)
        print("\n结果已写出：%s" % args.out)
    print("FP_DONE")


if __name__ == '__main__':
    main()

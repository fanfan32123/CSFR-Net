# -*- coding: utf-8 -*-
"""定位误差结构分析：区分「系统性框偏差」与「模型间随机误差」。

动机（《算法改进方案》6.X.1 / 6.X.2 / 6.X.7）
--------------------------------------------
方案假设「检测框定位不够准确」可以通过框回归 / 框校准 / 局部精修来改善。
但这两类手段的上限完全不同：

  * 确定性后处理（统一缩放、类别缩放、中心微调）只能消除**系统性偏差** —
    即对同一目标，所有模型都朝同一方向偏的那部分。
  * 如果误差主要是**模型间随机不一致**（同一目标不同模型给出的框互不相同），
    那么任何确定性函数都无法降低它，只有引入**新的信息**
    （如更高分辨率的局部特征）才可能改善。

本脚本把误差按如下方式分解（对每个类别 c、每个尺寸档）：

    总误差 Var(p - g)
      = Var_g( mean_m(p_m) - g )      <- 系统性偏差，可被确定性校准消除
      + E_g[ Var_m(p_m) ]             <- 模型间随机误差，确定性手段无解

并给出关键指标「可校准上限」，即第一项占总误差的比例。

用法
----
  python scripts/loc_error_analysis.py <GT.json> <p1.pkl> ... [--min-iou 0.1]
"""
import argparse
import json
import os
import sys

import numpy as np
from pycocotools.coco import COCO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wbf_lib as L  # noqa: E402

BINS = [(0, 16, 'XS <16px'), (16, 32, 'S 16-32'), (32, 64, 'M 32-64'), (64, 1e9, 'L >=64px')]


def bin_of(short):
    for lo, hi, nm in BINS:
        if lo <= short < hi:
            return nm
    return BINS[-1][2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gt')
    ap.add_argument('pkls', nargs='+')
    ap.add_argument('--min-iou', type=float, default=0.10)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    cocoGt = COCO(args.gt)
    cats = sorted(cocoGt.loadCats(cocoGt.getCatIds()), key=lambda c: c['id'])
    names = {int(c['id']): c['name'] for c in cats}
    img_ids = sorted(cocoGt.getImgIds())

    GT = {}
    for c in names:
        d = {}
        for a in cocoGt.loadAnns(cocoGt.getAnnIds(imgIds=img_ids, catIds=[c])):
            x, y, w, h = a['bbox']
            d.setdefault(int(a['image_id']), []).append([x, y, x + w, y + h])
        GT[c] = {i: np.array(v, dtype=np.float64) for i, v in d.items()}

    preds = [L.load(p) for p in args.pkls]
    print("模型数 = %d   最小匹配 IoU = %.2f\n" % (len(preds), args.min_iou))

    all_rows = []
    for c in sorted(names):
        gtb = GT[c]
        per_gt = {}   # (iid, gi) -> [pred boxes]
        for m in preds:
            for iid, (b, s, l) in m.items():
                sel = l == c
                if not sel.any():
                    continue
                g = gtb.get(iid)
                if g is None or len(g) == 0:
                    continue
                bs = np.asarray(b, dtype=np.float64)[sel]
                ss = s[sel]
                used = np.zeros(len(g), dtype=bool)
                for k in np.argsort(-ss):
                    iou = L.iou_1toN(bs[k], g)
                    iou[used] = -1.0
                    j = int(np.argmax(iou))
                    if iou[j] >= args.min_iou:
                        used[j] = True
                        per_gt.setdefault((iid, j), []).append(bs[k])

        if not per_gt:
            continue

        # 逐 GT 统计（先按尺寸档分组）
        buckets = {}
        for (iid, j), plist in per_gt.items():
            g = gtb[iid][j]
            short = min(g[2] - g[0], g[3] - g[1])
            scale = np.sqrt(max((g[2] - g[0]) * (g[3] - g[1]), 1.0))
            P = np.array(plist, dtype=np.float64)
            gg = np.array([g], dtype=np.float64)
            dcx = (P[:, 0] + P[:, 2]) / 2 - (g[0] + g[2]) / 2
            dcy = (P[:, 1] + P[:, 3]) / 2 - (g[1] + g[3]) / 2
            dw = np.log(np.maximum(P[:, 2] - P[:, 0], 1e-3) / max(g[2] - g[0], 1e-3))
            dh = np.log(np.maximum(P[:, 3] - P[:, 1], 1e-3) / max(g[3] - g[1], 1e-3))
            k = bin_of(short)
            buckets.setdefault(k, []).append(
                dict(cx=dcx / scale, cy=dcy / scale, w=dw, h=dh, n=len(P),
                     short=short, mcx=float(np.mean(dcx / scale)), mcy=float(np.mean(dcy / scale)),
                     mw=float(np.mean(dw)), mh=float(np.mean(dh))))

        for k, rows in buckets.items():
            if len(rows) < 3:
                continue
            cx = np.concatenate([r['cx'] for r in rows])
            cy = np.concatenate([r['cy'] for r in rows])
            dw = np.concatenate([r['w'] for r in rows])
            dh = np.concatenate([r['h'] for r in rows])
            # 系统性分量：各 GT 内取均值后，其相对于 0 的离散；随机分量：GT 内跨模型方差
            sys_cx = np.var([r['mcx'] for r in rows])
            rnd_cx = float(np.mean([np.var(r['cx']) if r['n'] > 1 else 0.0 for r in rows]))
            tot_cx = float(np.var(cx))
            sys_dw = np.var([r['mw'] for r in rows])
            rnd_dw = float(np.mean([np.var(r['w']) if r['n'] > 1 else 0.0 for r in rows]))
            tot_dw = float(np.var(dw))
            all_rows.append(dict(
                cls=names[c], bin=k, n_gt=len(rows), n_pair=len(cx),
                cx_mean=float(np.mean(cx)), cx_std=float(np.std(cx)),
                cy_mean=float(np.mean(cy)), cy_std=float(np.std(cy)),
                dw_mean=float(np.mean(dw)), dw_std=float(np.std(dw)),
                dh_mean=float(np.mean(dh)), dh_std=float(np.std(dh)),
                calib_cx=float(sys_cx / tot_cx) if tot_cx > 0 else 0.0,
                calib_dw=float(sys_dw / tot_dw) if tot_dw > 0 else 0.0,
                rnd_ratio_cx=float(rnd_cx / tot_cx) if tot_cx > 0 else 0.0,
                rnd_ratio_dw=float(rnd_dw / tot_dw) if tot_dw > 0 else 0.0,
                mean_short=float(np.mean([r['short'] for r in rows]))))

    all_rows.sort(key=lambda r: (r['cls'], r['bin']))
    print("归一化说明：Δ中心 用 GT 的 √面积 归一化；Δ尺寸 用 log(预测/GT)（+0.1 ≈ 框大 10%）\n")
    print("%-10s %-11s %5s %5s %16s %14s %10s %10s"
          % ("类别", "尺寸档", "GT数", "配对数", "Δ中心/√A (mean±sd)", "ΔlogW (mean±sd)", "可校准cx", "可校准W"))
    print("-" * 104)
    for r in all_rows:
        print("%-10s %-11s %5d %5d   %+6.3f±%.3f    %+6.3f±%.3f      %5.1f%%    %5.1f%%"
              % (r['cls'], r['bin'], r['n_gt'], r['n_pair'],
                 r['cx_mean'], r['cx_std'], r['dw_mean'], r['dw_std'],
                 100 * r['calib_cx'], 100 * r['calib_dw']))

    if all_rows:
        cc = np.array([r['calib_cx'] for r in all_rows])
        cw = np.array([r['calib_dw'] for r in all_rows])
        print()
        print("=" * 104)
        print("可校准上限（系统性方差 / 总方差）中位数： 中心 %.1f%%   尺寸 %.1f%%"
              % (100 * np.median(cc), 100 * np.median(cw)))
        print("=> 确定性后处理（缩放/类别校准/中心微调）理论上最多只能消除这部分方差。")
        print("   若该值很低，说明误差以「模型间随机不一致」为主，只能靠引入新的高分辨率信息改善。")
        # 小目标专项
        small = [r for r in all_rows if r['bin'].startswith(('XS', 'S '))]
        if small:
            print()
            print("小目标（<32px）专项：")
            for r in small:
                print("  %-10s %-9s  平均短边 %5.1fpx   Δ中心 %+.3f±%.3f   ΔlogW %+.3f±%.3f   可校准 %.1f%%/%.1f%%"
                      % (r['cls'], r['bin'], r['mean_short'], r['cx_mean'], r['cx_std'],
                         r['dw_mean'], r['dw_std'], 100 * r['calib_cx'], 100 * r['calib_dw']))

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(all_rows, f, ensure_ascii=False, indent=2)
        print("\n结果已写出：%s" % args.out)
    print("LOCERR_DONE")


if __name__ == '__main__':
    main()

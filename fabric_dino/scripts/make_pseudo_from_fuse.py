# -*- coding: utf-8 -*-
"""6.X.6 定位蒸馏 Step2：用 8 模型 WBF 融合结果给训练集补框，产出 YOLO 训练标签。

与旧的 scripts/make_pseudo_labels.py 的核心差别
------------------------------------------------
旧：教师 = 2 模型路由融合（v20 整图 + v21 切块），在线推理即出标签
新：教师 = **8 模型 WBF 融合**（与离线最优方案同构，test macro mAP50 0.6928）

为什么这样更强：
  WBF 的融合分数里含 `min(参与模型数, 8) / 8` 的衰减项，
  也就是说「有 8 个模型都检出」的框天然拿到高分、「只有 1 个模型说这里有东西」
  的框天然被打低分 —— 这本身就是一道稳定性加权，比任何后验阈值都更贴合教师共识。

补充的筛选：
  - 与 GT 的 IoU >= conflict_iou 的预测框直接丢弃（GT 更准，不覆盖）
  - 尺寸门控：短边 < min_side 或长边 > max_side 的框丢弃（滤掉退化框）

防泄漏：只处理训练集，val/test 一律不动。
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image
from pycocotools.coco import COCO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wbf_lib as L  # noqa: E402


def read_yolo(path, W, H):
    """YOLO 标签 -> (原始行, xyxy 列表)。注意标签文件可能带 BOM。"""
    lines, boxes = [], []
    if not os.path.exists(path):
        return lines, boxes
    with open(path, encoding='utf-8-sig') as f:
        for ln in f:
            p = ln.strip().split()
            if len(p) < 5:
                continue
            try:
                c = int(float(p[0]))
                cx, cy, bw, bh = (float(p[1]), float(p[2]), float(p[3]), float(p[4]))
            except ValueError:
                continue
            lines.append(' '.join(p[:5]))
            boxes.append((c, [cx * W - bw * W / 2, cy * H - bh * H / 2,
                              cx * W + bw * W / 2, cy * H + bh * H / 2]))
    return lines, boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fuse', required=True, help='教师融合 pkl')
    ap.add_argument('--ann', required=True, help='训练的 COCO json（取 img_id->文件名）')
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--gt-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--thr', type=float, default=0.30)
    ap.add_argument('--conflict-iou', type=float, default=0.30)
    ap.add_argument('--min-side', type=float, default=2.0)
    ap.add_argument('--max-side', type=float, default=1024.0)
    ap.add_argument('--classes', nargs='*', default=None,
                    help='只对这些类别补框（类别名）。留空=全部类别。')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    coco = COCO(args.ann)
    id2file = {i['id']: i['file_name'] for i in coco.loadImgs(coco.getImgIds())}
    names = {int(c['id']): c['name'] for c in coco.loadCats(coco.getCatIds())}
    keep = set(args.classes) if args.classes else None
    preds = L.load(args.fuse)
    print("教师预测：%d 张图，阈值 %.2f，冲突 IoU %.2f，类别过滤 %s"
          % (len(preds), args.thr, args.conflict_iou,
             sorted(keep) if keep else '全部'))

    n_gt = n_new = n_img = n_drop_conf = n_drop_size = 0
    per_cls_new = {}
    for iid in sorted(preds):
        fn = id2file.get(iid)
        if fn is None:
            continue
        base = os.path.splitext(fn)[0]
        try:
            with Image.open(os.path.join(args.img_dir, fn)) as im:
                W, H = im.size
        except Exception:
            continue
        gt_lines, gt_boxes = read_yolo(os.path.join(args.gt_dir, base + '.txt'), W, H)
        n_gt += len(gt_boxes)
        gb = np.array([g[1] for g in gt_boxes], dtype=np.float64) if gt_boxes else np.zeros((0, 4))
        b, s, l = preds[iid]
        for k in range(len(b)):
            if s[k] < args.thr:
                continue
            if keep is not None and names.get(int(l[k])) not in keep:
                continue
            x1, y1, x2, y2 = [float(v) for v in b[k]]
            w, h = x2 - x1, y2 - y1
            if min(w, h) < args.min_side or max(w, h) > args.max_side:
                n_drop_size += 1
                continue
            if len(gb) and L.iou_1toN(np.array([x1, y1, x2, y2]), gb).max() >= args.conflict_iou:
                n_drop_conf += 1
                continue
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            gt_lines.append('%d %.6f %.6f %.6f %.6f' % (int(l[k]), cx / W, cy / H, w / W, h / H))
            n_new += 1
            c = int(l[k])
            per_cls_new[c] = per_cls_new.get(c, 0) + 1
        with open(os.path.join(args.out, base + '.txt'), 'w') as fo:
            fo.write('\n'.join(gt_lines) + ('\n' if gt_lines else ''))
        n_img += 1

    print("处理 %d 张图" % n_img)
    print("GT 框 %d，新增伪标签 %d 框（冲突丢弃 %d，尺寸丢弃 %d）"
          % (n_gt, n_new, n_drop_conf, n_drop_size))
    print("新增占 GT 的 %.1f%%" % (100.0 * n_new / max(n_gt, 1)))
    print("按类新增：%s" % {names.get(k, k): per_cls_new[k] for k in sorted(per_cls_new)})
    print("输出：%s" % args.out)


if __name__ == '__main__':
    main()

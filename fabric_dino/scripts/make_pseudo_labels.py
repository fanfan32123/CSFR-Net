# 伪标签蒸馏 Step1：用 DINO 路由融合（v20 整图 13 类 + v21 切块 4 个小目标类）
# 给【训练集】图片补框，与原有 GT 合并，产出新的 YOLO 标签。
#
# 为什么用伪标签而不是改 loss：
#   ultralytics 的 loss 不好 hook，改错了玄学难查；伪标签是成熟做法，
#   且 DINO 的优势恰好在"它能检出 GT 之外的小目标框"（bd/wy/heidian/lj）。
#
# 防泄漏：伪标签只加在【训练集】，val/test 一律不动。
# 断点续跑：输出标签已存在的文件会跳过。
# 注意：GT 标签文件可能带 BOM，必须用 utf-8-sig 读。
#
# 用法（fabric_dino/ 下，dino-5090 环境）：
#   CUDA_VISIBLE_DEVICES=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONPATH=$PWD \
#   python scripts/make_pseudo_labels.py <img_dir> <gt_label_dir> <out_label_dir> [score_thr]
import os
import sys

import mmcv
import numpy as np
from mmdet.apis import init_detector, inference_detector

IMG_DIR = sys.argv[1]
GT_DIR = sys.argv[2]
OUT_DIR = sys.argv[3]
SCORE_THR = float(sys.argv[4]) if len(sys.argv) > 4 else 0.30
TILE_CLASSES = {0, 1, 2, 3}
TILE = 1200
TARGET = 800

CFG_V20 = 'mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v20_official.py'
CKPT_V20 = 'work_dirs/dino_fabric_v20_official/best_coco_bbox_mAP_50_epoch_21.pth'
CFG_V21 = 'mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v21_tile_official.py'
CKPT_V21 = 'work_dirs/dino_fabric_v21_tile_official/epoch_11.pth'

os.makedirs(OUT_DIR, exist_ok=True)
m20 = init_detector(CFG_V20, CKPT_V20, device='cuda:0')
m21 = init_detector(CFG_V21, CKPT_V21, device='cuda:0')


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def nms(boxes, scores, thr=0.5):
    b = np.asarray(boxes, dtype=np.float32)
    order = np.argsort(-np.asarray(scores, dtype=np.float32))
    b = b[order]
    keep = []
    while len(b):
        keep.append(b[0])
        if len(b) == 1:
            break
        rest = b[1:]
        ix1 = np.maximum(b[0][0], rest[:, 0])
        iy1 = np.maximum(b[0][1], rest[:, 1])
        ix2 = np.minimum(b[0][2], rest[:, 2])
        iy2 = np.minimum(b[0][3], rest[:, 3])
        inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
        area0 = (b[0][2] - b[0][0]) * (b[0][3] - b[0][1])
        arear = (rest[:, 2] - rest[:, 0]) * (rest[:, 3] - rest[:, 1])
        ov = inter / (area0 + arear - inter + 1e-6)
        b = rest[ov < thr]
    return keep


def dets_from(res, offset=(0, 0), scale=1.0):
    pi = res.pred_instances
    b = pi.bboxes.cpu().numpy()
    s = pi.scores.cpu().numpy()
    l = pi.labels.cpu().numpy()
    out = []
    for (x1, y1, x2, y2), sc, lb in zip(b, s, l):
        out.append((int(lb),
                    [(x1 / scale) + offset[0], (y1 / scale) + offset[1],
                     (x2 / scale) + offset[0], (y2 / scale) + offset[1]],
                    float(sc)))
    return out


files = sorted([f for f in os.listdir(IMG_DIR)
                if f.lower().endswith(('.bmp', '.jpg', '.png'))])

done = set(os.listdir(OUT_DIR))
todo = [f for f in files if (os.path.splitext(f)[0] + '.txt') not in done]
print('总图 %d，已完成 %d，本次处理 %d，阈值 %.2f'
      % (len(files), len(files) - len(todo), len(todo), SCORE_THR), flush=True)

n_gt = n_new = 0
per_class_new = {}

for i, f in enumerate(todo):
    img = mmcv.imread(os.path.join(IMG_DIR, f))
    H, W = img.shape[:2]

    dets = [d for d in dets_from(inference_detector(m20, img)) if d[0] not in TILE_CLASSES]

    th = min(TILE, H)
    tw = min(TILE, W)
    ys = [0] if H <= th else [0, H - th]
    xs = [0] if W <= tw else [0, W - tw]
    for y0 in ys:
        for x0 in xs:
            tile = img[y0:y0 + th, x0:x0 + tw]
            scale = TARGET / max(tile.shape[0], tile.shape[1])
            rs = mmcv.imrescale(tile, scale, interpolation='bilinear')
            for d in dets_from(inference_detector(m21, rs), offset=(x0, y0), scale=scale):
                if d[0] in TILE_CLASSES:
                    dets.append(d)

    merged = []
    for c in set(d[0] for d in dets):
        sub = [d for d in dets if d[0] == c and d[2] >= SCORE_THR]
        if not sub:
            continue
        for box in nms([d[1] for d in sub], [d[2] for d in sub]):
            merged.append((c, box))

    base = os.path.splitext(f)[0]
    gt_boxes = []
    gt_lines = []
    lp = os.path.join(GT_DIR, base + '.txt')
    if os.path.exists(lp):
        with open(lp, encoding='utf-8-sig') as fh:
            for line in fh:
                p = line.strip().split()
                if len(p) < 5:
                    continue
                try:
                    c = int(p[0])
                    cx, cy, bw, bh = float(p[1]), float(p[2]), float(p[3]), float(p[4])
                except ValueError:
                    continue
                gt_lines.append(' '.join(p[:5]))
                gt_boxes.append((c, [cx * W - bw * W / 2, cy * H - bh * H / 2,
                                     cx * W + bw * W / 2, cy * H + bh * H / 2]))
    n_gt += len(gt_boxes)

    for c, box in merged:
        conflict = False
        for gc, gb in gt_boxes:
            if iou(box, gb) >= 0.3:
                conflict = True
                break
        if conflict:
            continue
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
        bw, bh = (x2 - x1) / W, (y2 - y1) / H
        if not (0 < bw < 1 and 0 < bh < 1):
            continue
        gt_lines.append('%d %.6f %.6f %.6f %.6f' % (c, cx, cy, bw, bh))
        n_new += 1
        per_class_new[c] = per_class_new.get(c, 0) + 1

    with open(os.path.join(OUT_DIR, base + '.txt'), 'w') as fo:
        fo.write('\n'.join(gt_lines) + ('\n' if gt_lines else ''))
    if (i + 1) % 200 == 0:
        print('  %d/%d  GT %d  新增伪标签 %d' % (i + 1, len(todo), n_gt, n_new), flush=True)

print('完成：本次 GT %d 框，新增伪标签 %d 框' % (n_gt, n_new))
print('新增按类：%s' % {k: per_class_new[k] for k in sorted(per_class_new)})
print('输出目录: %s' % OUT_DIR)

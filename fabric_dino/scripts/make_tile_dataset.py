# 生成「切片训练数据集」（通用版，可指定源/目标）
#
# 设计要点：
#   1. 切块尺寸 T=1200（原图 2024/2048），训练输入缩到 800 → 缩放系数 0.667
#      而整图方案是 2048 缩到 800（系数 0.39）。
#      同一个 10px 缺陷：4.0px → 6.7px，约 1.7 倍像素。
#   2. 网格取 2×2，位置固定在 0 与 H-T：相邻块重叠 H-2T 之外那一段。
#      2048-1200=848，块 = [0,1200] 与 [848,2048]，重叠区 848~1200（352px）。
#      任何尺寸 < 352px 的目标必定完整落在某一块内（本数据最大缺陷约 350px），
#      因此不会把大目标切碎，也不会漏掉块边缘的目标。
#   3. 标注保留规则：目标与块的重叠面积 / 原面积 >= 0.5 才保留，框裁剪到块内；
#      空块也保留（负样本），与推理时「每块都跑」保持一致。
#   4. 类别 id 沿用源 json（本项目用 0-based，不要再 +1）。
#
# 用法（fabric_dino/ 下）：
#   python scripts/make_tile_dataset.py [tile] [target] [src] [dst]
import json
import os
import sys

import cv2
import mmcv
import numpy as np

TILE = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
TARGET = int(sys.argv[2]) if len(sys.argv) > 2 else 800
SRC = sys.argv[3] if len(sys.argv) > 3 else 'data/fabric_coco_v7'
DST = sys.argv[4] if len(sys.argv) > 4 else 'data/fabric_coco_v19_tile'
KEEP_RATIO = 0.5

os.makedirs(DST, exist_ok=True)
for split in ['train', 'val', 'test']:
    os.makedirs(os.path.join(DST, split), exist_ok=True)
os.makedirs(os.path.join(DST, 'annotations'), exist_ok=True)

for split in ['train', 'val', 'test']:
    src_json = json.load(open(os.path.join(SRC, 'annotations', 'instances_%s.json' % split)))
    img_dir = os.path.join(SRC, split)
    cats = src_json['categories']
    anns_by_img = {}
    for a in src_json['annotations']:
        anns_by_img.setdefault(a['image_id'], []).append(a)

    out_images, out_anns = [], []
    nid, naid = 0, 0
    n_drop = 0
    for im in src_json['images']:
        path = os.path.join(img_dir, os.path.basename(im['file_name']))
        if not os.path.exists(path):
            continue
        img = mmcv.imread(path)
        H, W = img.shape[:2]
        th, tw = min(TILE, H), min(TILE, W)
        ys = [0] if H <= th else [0, H - th]
        xs = [0] if W <= tw else [0, W - tw]
        gts = anns_by_img.get(im['id'], [])
        boxes = np.array([[a['bbox'][0], a['bbox'][1],
                           a['bbox'][0] + a['bbox'][2], a['bbox'][1] + a['bbox'][3]]
                          for a in gts], dtype=np.float32) if gts else np.zeros((0, 4), np.float32)
        areas = np.array([a.get('area', (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))
                          for i, a in enumerate(gts)], dtype=np.float32) if gts else np.zeros((0,), np.float32)

        for iy, y0 in enumerate(ys):
            for ix, x0 in enumerate(xs):
                tile = img[y0:y0 + th, x0:x0 + tw]
                scale = TARGET / max(tile.shape[0], tile.shape[1])
                rs = mmcv.imrescale(tile, scale, interpolation='bilinear')
                stem = os.path.splitext(os.path.basename(im['file_name']))[0]
                fn = '%s__t%d%d.jpg' % (stem, iy, ix)
                cv2.imwrite(os.path.join(DST, split, fn), rs, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                nid += 1
                out_images.append(dict(id=nid, file_name=fn,
                                       width=int(rs.shape[1]), height=int(rs.shape[0])))
                for i, a in enumerate(gts):
                    bx1, by1, bx2, by2 = boxes[i]
                    ix1, iy1 = max(bx1, x0), max(by1, y0)
                    ix2, iy2 = min(bx2, x0 + tw), min(by2, y0 + th)
                    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
                    inter = iw * ih
                    if areas[i] > 0 and inter / areas[i] < KEEP_RATIO:
                        n_drop += 1
                        continue
                    nx1, ny1 = (ix1 - x0) * scale, (iy1 - y0) * scale
                    nx2, ny2 = (ix2 - x0) * scale, (iy2 - y0) * scale
                    if nx2 - nx1 < 1 or ny2 - ny1 < 1:
                        n_drop += 1
                        continue
                    naid += 1
                    out_anns.append(dict(id=naid, image_id=nid, category_id=a['category_id'],
                                         bbox=[float(nx1), float(ny1),
                                               float(nx2 - nx1), float(ny2 - ny1)],
                                         area=float((nx2 - nx1) * (ny2 - ny1)),
                                         iscrowd=a.get('iscrowd', 0)))
    out = dict(images=out_images, annotations=out_anns, categories=cats)
    json.dump(out, open(os.path.join(DST, 'annotations', 'instances_%s.json' % split), 'w'))
    print('%-5s 源图 %4d -> 切块图 %5d | 框 %5d（跨块丢弃 %d）'
          % (split, len(src_json['images']), len(out_images), len(out_anns), n_drop))
print('输出目录:', DST)

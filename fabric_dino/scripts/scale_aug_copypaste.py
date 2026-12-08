# -*- coding: utf-8 -*-
"""类别定向尺度增广（CopyPaste 放大版）。

依据：wy 在训练集中位尺度 36.9px（模型在该尺度检出率 75%），
      但测试集中位尺度 56.7px，且 100–200px 段检出率仅 11/100。
      → 训练/测试尺度分布错配，用"把该类目标放大后粘回"来补齐大尺度样本。

做法：
  1. 从训练集里挑出指定类别的目标，以其为中心裁正方形 patch（含上下文）
  2. 按 [smin, smax] 随机放大，边缘羽化后贴到随机背景图上
  3. 粘贴位置需与已有目标 IoU < max_iou，避免覆盖
  4. 输出新图（JPG）+ 合并后的 YOLO 标签

用法：
  python scale_aug_copypaste.py --img-dir ... --lbl-dir ... \
      --out-img ... --out-lbl ... --classes 3 --n 300 --per-img 3
"""
import argparse
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

IMAGE_EXT = ('.bmp', '.jpg', '.jpeg', '.png', '.tif', '.tiff')


def read_yolo(p):
    out = []
    if not os.path.exists(p):
        return out
    with open(p, encoding='utf-8-sig') as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            v = ln.split()
            if len(v) < 5:
                continue
            out.append([int(float(v[0])), float(v[1]), float(v[2]),
                        float(v[3]), float(v[4])])
    return out


def yolo_to_xyxy(r, W, H):
    c, x, y, w, h = r
    return [c, (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H]


def xyxy_to_yolo(c, x1, y1, x2, y2, W, H):
    return '%d %.6f %.6f %.6f %.6f' % (
        c, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H)


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def feathered_mask(size, feather=10):
    """中心不透明、边缘渐隐的贴图蒙版，避免出现生硬的矩形接缝。"""
    m = Image.new('L', size, 0)
    d = ImageDraw.Draw(m)
    d.rectangle([feather, feather, size[0] - feather, size[1] - feather], fill=255)
    return m.filter(ImageFilter.GaussianBlur(feather * 0.6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--lbl-dir', required=True)
    ap.add_argument('--out-img', required=True)
    ap.add_argument('--out-lbl', required=True)
    ap.add_argument('--classes', default='3', help='逗号分隔的类别号，如 3 或 3,5')
    ap.add_argument('--smin', type=float, default=1.6)
    ap.add_argument('--smax', type=float, default=2.6)
    ap.add_argument('--n', type=int, default=300, help='生成张数')
    ap.add_argument('--per-img', type=int, default=3, help='每张粘几个目标')
    ap.add_argument('--ctx', type=float, default=2.0, help='patch 边长 / 目标长边')
    ap.add_argument('--max-iou', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=20261008)
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    want = set(int(x) for x in a.classes.split(','))

    os.makedirs(a.out_img, exist_ok=True)
    os.makedirs(a.out_lbl, exist_ok=True)

    # ---- 建立索引 ----
    stems = []
    for f in sorted(os.listdir(a.lbl_dir)):
        if f.endswith('.txt'):
            stems.append(os.path.splitext(f)[0])
    stem2img = {}
    for f in os.listdir(a.img_dir):
        s = os.path.splitext(f)[0]
        if s in set(stems) and f.lower().endswith(IMAGE_EXT):
            stem2img[s] = os.path.join(a.img_dir, f)
    size_cache = {}
    for s, p in stem2img.items():
        try:
            with Image.open(p) as im:
                size_cache[s] = im.size
        except Exception:
            pass

    # ---- 收集源目标 ----
    sources = []          # (stem, cls, x1,y1,x2,y2)
    for s in stems:
        if s not in stem2img:
            continue
        W, H = size_cache[s]
        for r in read_yolo(os.path.join(a.lbl_dir, s + '.txt')):
            if r[0] in want:
                x1, y1, x2, y2 = yolo_to_xyxy(r, W, H)[1:]
                if 6 <= (x2 - x1) and 6 <= (y2 - y1):
                    sources.append((s, r[0], x1, y1, x2, y2))
    if not sources:
        raise SystemExit('未找到目标类别的框，检查 --classes')
    print('源目标 %d 个（类别 %s），背景图 %d 张' % (len(sources), sorted(want), len(stem2img)))

    img_cache = {}

    def get_img(stem):
        if stem not in img_cache:
            img_cache[stem] = Image.open(stem2img[stem]).convert('RGB')
            if len(img_cache) > 60:
                img_cache.pop(next(iter(img_cache)))
        return img_cache[stem]

    made = 0
    tried = 0
    stat = {}
    while made < a.n and tried < a.n * 12:
        tried += 1
        bg_stem = random.choice(stems)
        if bg_stem not in stem2img:
            continue
        bg = get_img(bg_stem).copy()
        W, H = bg.size
        rows = read_yolo(os.path.join(a.lbl_dir, bg_stem + '.txt'))
        boxes = [yolo_to_xyxy(r, W, H) for r in rows]
        placed_new = []
        for _ in range(a.per_img):
            s_stem, s_cls, sx1, sy1, sx2, sy2 = random.choice(sources)
            sw, sh = sx2 - sx1, sy2 - sy1
            side = max(sw, sh) * a.ctx
            pcx, pcy = (sx1 + sx2) / 2, (sy1 + sy2) / 2
            px1, py1 = int(pcx - side / 2), int(pcy - side / 2)
            px2, py2 = px1 + int(side), py1 + int(side)
            if px1 < 0 or py1 < 0 or px2 > size_cache[s_stem][0] or py2 > size_cache[s_stem][1]:
                continue                      # 源 patch 越界，跳过
            sc = random.uniform(a.smin, a.smax)
            new_side = max(24, int(side * sc))
            if new_side >= min(W, H) * 0.9:
                continue
            patch = get_img(s_stem).crop((px1, py1, px2, py2)).resize(
                (new_side, new_side), Image.LANCZOS)
            # 目标在新 patch 中的位置（patch 以原目标中心为中心）
            ncx = new_side / 2
            ncy = new_side / 2
            tgt = [ncx - sw * sc / 2, ncy - sh * sc / 2,
                   ncx + sw * sc / 2, ncy + sh * sc / 2]
            ok = False
            for _try in range(12):
                ox = random.randint(0, max(0, W - new_side))
                oy = random.randint(0, max(0, H - new_side))
                nb = [tgt[0] + ox, tgt[1] + oy, tgt[2] + ox, tgt[3] + oy]
                if nb[0] < 0 or nb[1] < 0 or nb[2] > W or nb[3] > H:
                    continue
                if any(iou(nb, b[1:]) > a.max_iou for b in boxes):
                    continue
                if any(iou(nb, p) > a.max_iou for p in placed_new):
                    continue
                bg.paste(patch, (ox, oy), feathered_mask(patch.size))
                boxes.append([s_cls] + nb)
                placed_new.append(nb)
                stat[s_cls] = stat.get(s_cls, 0) + 1
                ok = True
                break
            if not ok:
                continue
        if not placed_new:
            continue
        name = 'aug_%04d' % made
        bg.save(os.path.join(a.out_img, name + '.jpg'), quality=95)
        with open(os.path.join(a.out_lbl, name + '.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(xyxy_to_xyxy_str(b, W, H) for b in boxes) + '\n')
        made += 1
        if made % 50 == 0:
            print('  已生成 %d/%d' % (made, a.n))

    print('完成：生成 %d 张，新增目标 %s' % (made, {k: v for k, v in sorted(stat.items())}))
    print('输出：%s / %s' % (a.out_img, a.out_lbl))


def xyxy_to_xyxy_str(b, W, H):
    return xyxy_to_yolo(b[0], b[1], b[2], b[3], b[4], W, H)


if __name__ == '__main__':
    main()

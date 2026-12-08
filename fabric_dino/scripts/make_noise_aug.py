# -*- coding: utf-8 -*-
"""噪声增强数据集生成：对训练图按比例生成高斯噪声版本。

动机：6.7 节鲁棒性测试显示噪声是最脆弱环节（σ=30 时 F1 −21.2 个百分点）。
      通过在训练集中引入噪声样本，提升该维度的鲁棒性。

用法：
  python make_noise_aug.py --img-dir ... --lbl-dir ... --out-img ... --out-lbl ... \
      --ratio 0.5 --smin 10 --smax 35
"""
import argparse
import os
import random

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--img-dir', required=True)
ap.add_argument('--lbl-dir', required=True)
ap.add_argument('--out-img', required=True)
ap.add_argument('--out-lbl', required=True)
ap.add_argument('--ratio', type=float, default=0.5, help='加噪图占比')
ap.add_argument('--smin', type=float, default=10.0)
ap.add_argument('--smax', type=float, default=35.0)
ap.add_argument('--seed', type=int, default=20261008)
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
random.seed(a.seed)

stems = sorted(os.path.splitext(f)[0] for f in os.listdir(a.lbl_dir) if f.endswith('.txt'))
random.shuffle(stems)
picked = stems[:int(round(len(stems) * a.ratio))]

os.makedirs(a.out_img, exist_ok=True)
os.makedirs(a.out_lbl, exist_ok=True)

img_map = {os.path.splitext(f)[0]: f for f in os.listdir(a.img_dir)}

n = 0
sigmas = []
for s in picked:
    if s not in img_map:
        continue
    img = cv2.imread(os.path.join(a.img_dir, img_map[s]))
    if img is None:
        continue
    sigma = float(rng.uniform(a.smin, a.smax))
    noise = rng.normal(0, sigma, img.shape).astype(np.float32)
    out = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(a.out_img, 'noise_%s.jpg' % s), out,
                [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    with open(os.path.join(a.lbl_dir, s + '.txt'), encoding='utf-8-sig') as f:
        txt = f.read()
    with open(os.path.join(a.out_lbl, 'noise_%s.txt' % s), 'w', encoding='utf-8') as f:
        f.write(txt)
    sigmas.append(sigma)
    n += 1
    if n % 100 == 0:
        print('  已处理 %d/%d' % (n, len(picked)))

s = np.array(sigmas)
print('完成：生成 %d 张加噪图（σ 范围 %.1f–%.1f，中位 %.1f）'
      % (n, s.min(), s.max(), np.median(s)))
print('输出：%s / %s' % (a.out_img, a.out_lbl))

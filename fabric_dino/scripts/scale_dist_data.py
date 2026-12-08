# -*- coding: utf-8 -*-
"""导出 wy 的尺度分布直方图数据（train / test / 增广后），供报告绘图使用。"""
import json
import os

import numpy as np

ANN = 'data/fabric_coco_official/annotations'
AUG_LBL = '/data/anonym1/yf/fabric/data_clean_scalewy/labels/train'
CLASS = 3          # wy
BINS = [0, 20, 40, 60, 80, 100, 150, 200, 300, 100000]


def sizes(split, cls=CLASS):
    d = json.load(open(os.path.join(ANN, 'instances_%s.json' % split)))
    return np.array([np.sqrt(a['bbox'][2] * a['bbox'][3])
                     for a in d['annotations'] if a['category_id'] == cls])


tr = sizes('train')
te = sizes('test')

aug = []
for f in sorted(os.listdir(AUG_LBL)):
    if not f.startswith('aug_'):
        continue
    with open(os.path.join(AUG_LBL, f), encoding='utf-8-sig') as fh:
        for ln in fh:
            p = ln.split()
            if p and int(float(p[0])) == CLASS:
                aug.append(np.sqrt(float(p[3]) * float(p[4])) * 2048)
aug = np.array(aug)

out = {}
for tag, v in (('train', tr), ('test', te), ('aug', aug)):
    h, _ = np.histogram(v, bins=BINS)
    out[tag] = [int(x) for x in h]
    out[tag + '_n'] = int(len(v))
    out[tag + '_med'] = round(float(np.median(v)), 1)

print(json.dumps(out))

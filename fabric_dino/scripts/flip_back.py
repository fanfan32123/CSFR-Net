# 把"在翻转图上推理"得到的预测框，x 坐标翻转回原图坐标系
import json
import pickle
import sys

import numpy as np
import torch

SRC_PKL = sys.argv[1]
GT = sys.argv[2]
DST_PKL = sys.argv[3]

gt = json.load(open(GT))
W = {im['id']: im['width'] for im in gt['images']}

with open(SRC_PKL, 'rb') as f:
    raw = pickle.load(f)

out = []
for e in raw:
    iid = int(e['img_id'])
    w = W.get(iid)
    pi = e['pred_instances']
    b = torch.as_tensor(pi['bboxes']).reshape(-1, 4).cpu().float().numpy().copy()
    if w is not None and len(b):
        b[:, [0, 2]] = w - b[:, [2, 0]]     # x1' = W - x2, x2' = W - x1
    e['pred_instances']['bboxes'] = torch.from_numpy(b)
    out.append(e)

with open(DST_PKL, 'wb') as f:
    pickle.dump(out, f)
print("翻转回写完成：%s -> %s（%d 张图）" % (SRC_PKL, DST_PKL, len(out)))

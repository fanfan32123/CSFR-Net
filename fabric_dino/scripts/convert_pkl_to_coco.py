# 把 mmdet test.py --out 导出的 raw.pkl 转成 COCO bbox json（供 eval_five_metrics.py 用）
# pkl 每个元素: dict(img_id, pred_instances={bboxes(xyxy),scores,labels})
# COCO category_id 是 1-based，mmdet label 是 0-based -> +1
import json
import pickle
import sys

import torch

PKL = sys.argv[1] if len(sys.argv) > 1 else 'work_dirs/dino_fabric_ft/raw.pkl'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'work_dirs/dino_fabric_ft/raw.bbox.json'

with open(PKL, 'rb') as f:
    r = pickle.load(f)

dets = []
for e in r:
    iid = e['img_id']
    pi = e['pred_instances']
    b = torch.as_tensor(pi['bboxes']).reshape(-1, 4).cpu().float().numpy()
    s = torch.as_tensor(pi['scores']).cpu().float().numpy().ravel()
    labels = torch.as_tensor(pi['labels']).cpu().long().numpy().ravel()
    for (x1, y1, x2, y2), sc, lb in zip(b, s, labels):
        dets.append(dict(
            image_id=int(iid),
            bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
            score=float(sc),
            category_id=int(lb) + 1,
        ))

json.dump(dets, open(OUT, 'w'), ensure_ascii=False)
print(f'total dets: {len(dets)} -> {OUT}')

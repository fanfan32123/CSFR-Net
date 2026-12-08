# 经验校验：yolo26 主模型的 defect_XX 索引 ↔ 真实类别 的对应关系
# 方法：在官方 train 图上跑预测，把每个预测索引与其 IoU≥0.5 命中的 GT 类别做统计，
#       打印每个预测索引命中次数最多的 3 个真实类别（避免稀有类样本太少被误判）。
import json
import os
from collections import defaultdict

import cv2
from ultralytics import YOLO

M = '/data/anonym1/yf/fabric/runs_v6/main_yolo26/weights/best.pt'
GT_JSON = '/data/anonym1/yf/fabric/fabric_dino/data/fabric_coco_official/annotations/instances_train.json'
IMG_DIR = '/data/anonym1/yf/fabric/data_official/images'
N_IMG = int(os.environ.get('N_IMG', '600'))

gt = json.load(open(GT_JSON))
CLASSES = [c['name'] for c in sorted(gt['categories'], key=lambda c: c['id'])]
by_name = {im['file_name']: im['id'] for im in gt['images']}
anns = defaultdict(list)
for a in gt['annotations']:
    x, y, w, h = a['bbox']
    anns[a['image_id']].append((a['category_id'], [x, y, x + w, y + h]))

model = YOLO(M)


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


conf = defaultdict(lambda: defaultdict(int))
files = [f for f in sorted(os.listdir(IMG_DIR)) if f in by_name][:N_IMG]
for f in files:
    iid = by_name[f]
    img = cv2.imread(os.path.join(IMG_DIR, f))
    res = model.predict(img, imgsz=1024, device='cuda:0', verbose=False, conf=0.05)[0]
    if res.boxes is None:
        continue
    boxes = res.boxes.xyxy.cpu().numpy()
    labels = res.boxes.cls.cpu().numpy().astype(int)
    for b, l in zip(boxes, labels):
        best_c, best_v = -1, 0
        for gc, gb in anns[iid]:
            v = iou(list(b), gb)
            if v > best_v:
                best_c, best_v = gc, v
        if best_v >= 0.5:
            conf[l][best_c] += 1

print('用了 %d 张 train 图' % len(files))
print('%-10s %-8s %s' % ('预测索引', '期望', '实际命中 Top3'))
mapping, weak = {}, []
for l in range(len(CLASSES)):
    tot = sum(conf[l].values())
    top = sorted(conf[l].items(), key=lambda kv: -kv[1])[:3]
    mapping[l] = top[0][0] if top else -1
    if tot < 10:
        weak.append((l, tot))
    print('defect_%02d     %-8s %s   (命中总数 %d)'
          % (l, CLASSES[l], '  '.join('%s=%d' % (CLASSES[c], n) for c, n in top), tot))
print()
print('恒等映射:', all(mapping.get(i) == i for i in range(len(CLASSES))))
print('样本不足(<10)的索引:', [(CLASSES[i], n) for i, n in weak])

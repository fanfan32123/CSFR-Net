# 用 yolo26 主模型跑官方 test 集，导出成 mmdet raw.pkl 格式，
# 以便复用 scripts/sweep_competition_metrics.py 做完全同口径的赛题指标扫描。
#
# 类别映射已用 check_yolo_mapping.py 实测为恒等：defect_i == silk.yaml 第 i 类
# （0 lj, 1 bd, 2 heidian, 3 wy, 4 zyc, 5 zmty, 6 cq, 7 zj, 8 bj, 9 jt, 10 yy,
#   11 bmss, 12 zy, 13 pd, 14 HD, 15 cy, 16 jiaodai）
#
# 用法（fabric_dino/ 下）：
#   CUDA_VISIBLE_DEVICES=1 .../yolo26_env/bin/python scripts/eval_yolo26.py \
#     <weights> <gt_json> <img_dir> <out.pkl> [imgsz]
import os
import pickle
import sys

import cv2
import torch
from ultralytics import YOLO

W = sys.argv[1]
GT_JSON = sys.argv[2]
IMG_DIR = sys.argv[3]
OUT = sys.argv[4]
IMGSZ = int(sys.argv[5]) if len(sys.argv) > 5 else 1024

gt = json = __import__('json').load(open(GT_JSON))
by_name = {im['file_name']: im['id'] for im in gt['images']}
model = YOLO(W)

dets = []
files = [f for f in sorted(os.listdir(IMG_DIR)) if f in by_name]
for f in files:
    img = cv2.imread(os.path.join(IMG_DIR, f))
    res = model.predict(img, imgsz=IMGSZ, device='cuda:0', verbose=False,
                        conf=0.001, max_det=300)[0]
    if res.boxes is None:
        b = torch.zeros((0, 4))
        s = torch.zeros((0,))
        l = torch.zeros((0,), dtype=torch.long)
    else:
        b = res.boxes.xyxy.cpu().float()
        s = res.boxes.conf.cpu().float()
        l = res.boxes.cls.cpu().long()
    dets.append(dict(img_id=int(by_name[f]),
                     pred_instances=dict(bboxes=b, scores=s, labels=l)))

pickle.dump(dets, open(OUT, 'wb'))
n = sum(len(d['pred_instances']['scores']) for d in dets)
print('导出 %d 张图 / %d 个预测框 → %s（imgsz=%d）' % (len(dets), n, OUT, IMGSZ))

# 为自标注 bd 数据生成"官方粒度"预标注 + 对比可视化
# 用途：人工重标时以模型输出为初稿（模型框天然是官方粒度 12.5px），只需确认/微调
import os
import sys
import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmdet.apis import init_detector, inference_detector

CFG = 'mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v25_coco1280.py'
CKPT = 'work_dirs/dino_fabric_v25_coco1280/best_coco_bbox_mAP_50_epoch_23.pth'
SRC_IMG = '/data/anonym1/yf/fabric/extra_upload/bd/images'
OLD_LBL = '/data/anonym1/yf/fabric/extra_upload/bd/labels'
OUT = '/data/anonym1/yf/fabric/extra_upload/bd_relabel'
BD_ID = 1                      # 官方类别 id：1 = bd
MAX_SIDE = 1400                # 可视化图最长边（省空间）

os.makedirs(os.path.join(OUT, 'labels'), exist_ok=True)
os.makedirs(os.path.join(OUT, 'preview'), exist_ok=True)

print("加载模型...", flush=True)
cfg = Config.fromfile(CFG)
for t in cfg.test_dataloader.dataset.pipeline:
    if t.get('type') == 'Resize':
        t['scale'] = (1024, 1024)
        t['keep_ratio'] = False
model = init_detector(cfg, CKPT, device='cuda:0')

files = sorted(os.listdir(SRC_IMG))
print("共 %d 张" % len(files), flush=True)

def read_old(lp, W, H):
    """读现有自标注框，返回像素 xyxy 列表"""
    out = []
    if not os.path.exists(lp):
        return out
    for line in open(lp, encoding='utf-8-sig'):
        p = line.split()
        if len(p) >= 5:
            try:
                c = int(float(p[0]))
            except ValueError:
                c = -1
            if c == BD_ID or p[0].lower() == 'bd':
                cx, cy, w, h = map(float, p[1:5])
                out.append([(cx - w / 2) * W, (cy - h / 2) * H,
                            (cx + w / 2) * W, (cy + h / 2) * H])
    return out

rows = []
for i, fn in enumerate(files):
    path = os.path.join(SRC_IMG, fn)
    img = cv2.imread(path)
    if img is None:
        continue
    H, W = img.shape[:2]
    stem = os.path.splitext(fn)[0]

    res = inference_detector(model, img)
    pi = res.pred_instances
    b = torch.as_tensor(pi.bboxes).reshape(-1, 4).cpu().float().numpy()
    s = torch.as_tensor(pi.scores).cpu().float().numpy().ravel()
    l = torch.as_tensor(pi.labels).cpu().long().numpy().ravel()
    keep = (l == BD_ID) & (s >= 0.25)
    pred = b[keep]

    # 导出预标注（YOLO 格式，只写 bd 类）
    with open(os.path.join(OUT, 'labels', stem + '.txt'), 'w') as f:
        for x1, y1, x2, y2 in pred:
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            w, h = (x2 - x1) / W, (y2 - y1) / H
            f.write("%d %.6f %.6f %.6f %.6f\n" % (BD_ID, cx, cy, w, h))

    old = read_old(os.path.join(OLD_LBL, stem + '.txt'), W, H)

    # 可视化：绿=模型预标注（官方粒度），橙=现有自标注（偏大）
    vis = img.copy()
    for x1, y1, x2, y2 in old:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 140, 255), 2)
        cv2.putText(vis, "OLD", (int(x1), max(12, int(y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 1)
    for x1, y1, x2, y2 in pred:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
        cv2.putText(vis, "MODEL", (int(x1), max(12, int(y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
    sc = MAX_SIDE / max(H, W)
    if sc < 1:
        vis = cv2.resize(vis, (int(W * sc), int(H * sc)))
    cv2.imwrite(os.path.join(OUT, 'preview', stem + '.jpg'), vis,
                [int(cv2.IMWRITE_JPEG_QUALITY), 85])

    def side(bs):
        return np.sqrt(np.array([(a[2] - a[0]) * (a[3] - a[1]) for a in bs])) if len(bs) else np.array([])

    rows.append((fn, "%dx%d" % (W, H), len(pred), len(old),
                 np.median(side(pred)) if len(pred) else 0,
                 np.median(side(old)) if len(old) else 0))

    if (i + 1) % 30 == 0:
        print("  %d/%d" % (i + 1, len(files)), flush=True)

print()
print("%-42s %-10s %6s %6s %10s %10s" % ("图片", "尺寸", "模型框", "原标注", "模型中位px", "原标注中位px"))
for r in rows[:20]:
    print("%-42s %-10s %6d %6d %10.1f %10.1f" % r)
print("...")

mp = [r[4] for r in rows if r[4] > 0]
op = [r[5] for r in rows if r[5] > 0]
if mp:
    print("\n模型框边长：中位 %.1f  p90 %.1f" % (np.median(mp), np.percentile(mp, 90)))
if op:
    print("原标注框边长：中位 %.1f  p90 %.1f" % (np.median(op), np.percentile(op, 90)))
print("\n官方 bd 参考：中位 12.5  p90 21.4")
print("输出目录：%s" % OUT)
print("PREANNOTATE_DONE")

"""DINO 评估增强（修复版）：多尺度 + 翻转 + 旋转 TTA。
相比旧 eval_tta_thr.py 的改进：
  * 真·多尺度：直接改模型 test_pipeline 的 Resize 尺度（inference_detector 内部会把输入
    强制 resize 到测试尺度，所以"预缩放输入图"做多尺度无效；必须改模型测试 Resize 才真正多尺度）。
  * 旋转 TTA：对原图做 90°倍数旋转(cv2.rotate, 精确无裁剪)，推理后把框坐标逆映射回原图。
  * 所有增强的候选框都映射回【原图坐标】后再合并 + 按类 NMS(iou=0.5)，修复旧脚本多尺度错配 bug。
用法:
  python eval_tta_msrot.py --ckpt work_dirs/dino_fabric_v5/epoch_24.pth
  python eval_tta_msrot.py --ckpt ... --tta-scales 640 800 960 --tta-rots 0 90 180 270
输出 CSV 含三套候选：base(无TTA) / flip(单尺度+翻转) / msrot(多尺度+翻转+旋转)。
"""
import argparse
import csv
import numpy as np
import torch
import cv2
import mmcv
import mmdet
from mmdet.utils import register_all_modules
register_all_modules()
from mmengine.config import Config
from mmdet.registry import DATASETS
from mmdet.apis import init_detector, inference_detector
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

parser = argparse.ArgumentParser()
parser.add_argument('--config', default='mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v5.py')
parser.add_argument('--ckpt', default='work_dirs/dino_fabric_v5/epoch_24.pth')
parser.add_argument('--ann', default='data/fabric_coco/annotations/instances_val.json')
parser.add_argument('--csv-out', default='work_dirs/dino_fabric_v5/eval_tta_msrot_sweep.csv')
parser.add_argument('--base-score-thr', type=float, default=0.001,
                    help='缓存候选框时使用的极低阈值，扫更高阈值只过滤不再推理')
parser.add_argument('--tta-scales', type=int, nargs='+', default=(640, 800, 960),
                    help='TTA 多尺度短边列表；默认 640 800 960')
parser.add_argument('--tta-rots', type=int, nargs='+', default=(0, 90, 180, 270),
                    help='TTA 旋转角度(90的倍数)；默认 0 90 180 270')
parser.add_argument('--nms-iou', type=float, default=0.5, help='跨增强合并的按类 NMS iou')
parser.add_argument('--limit', type=int, default=0, help='只跑前 N 张(冒烟用)')
args = parser.parse_args()

cfg = Config.fromfile(args.config)
val_ds = DATASETS.build(cfg.val_dataloader.dataset)
classes = val_ds.metainfo['classes']
print('num val images:', len(val_ds), '| num classes:', len(classes))

model = init_detector(cfg, args.ckpt, device='cuda:0')
model.eval()
model.test_cfg['score_thr'] = args.base_score_thr
model.test_cfg['max_per_img'] = 500

# 找到 cfg.test_pipeline 里的 Resize，运行时改其 scale 实现真·多尺度。
# inference_detector 每次调用都从 model.cfg.test_pipeline 重建 pipeline，所以改 cfg 即可生效。
resize_t = None
for t in cfg.test_pipeline:
    if t.type == 'Resize':
        resize_t = t
        break
assert resize_t is not None, 'test_pipeline 里没找到 Resize'
default_scale = tuple(resize_t.scale) if resize_t.scale is not None else (800, 1333)
print('default test Resize scale:', default_scale)

coco_gt = COCO(args.ann)
cat_ids = coco_gt.getCatIds(catNms=list(classes))


def nms_np(boxes, scores, iou_thr):
    """class-agnostic numpy NMS, 返回保留索引 (boxes xyxy)."""
    idx = scores.argsort()[::-1]
    keep = []
    while idx.size:
        i = idx[0]
        keep.append(i)
        if idx.size == 1:
            break
        rest = idx[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-9)
        idx = rest[iou <= iou_thr]
    return np.array(keep, dtype=int)


def infer_image(img, flip):
    """对单图(或翻转图)推理, 返回 (boxes xyxy 原图/输入图坐标, scores, labels)。"""
    if flip:
        h, w = img.shape[:2]
        img = mmcv.imflip(img, direction='horizontal')
    res = inference_detector(model, img)  # rescale=True -> 输入图坐标
    inst = res.pred_instances
    boxes = inst.bboxes.cpu().numpy().astype(np.float32)
    scores = inst.scores.cpu().numpy().astype(np.float32)
    labels = inst.labels.cpu().numpy().astype(int)
    if flip:
        boxes = boxes.copy()
        x1, x2 = boxes[:, 0].copy(), boxes[:, 2].copy()
        boxes[:, 0] = w - x2
        boxes[:, 2] = w - x1
    return boxes, scores, labels


def map90ccw_back_step(b, H):
    """把 [box in 90°CCW 旋转后图像] 映射回 [旋转前图像] 坐标。
    推导：rotated 像素(X,Y) <- 原像素(Y, H-1-X)。作用于框四角取并集。"""
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    nx1 = y1
    ny1 = (H - 1) - x2
    nx2 = y2
    ny2 = (H - 1) - x1
    return np.stack([nx1, ny1, nx2, ny2], axis=1)


def unrotate_boxes(b, k, H):
    """把旋转后图像(由原图旋转 k*90°CCW 得到)里的框映射回原图坐标。"""
    out = b.copy()
    for _ in range(k % 4):
        out = map90ccw_back_step(out, H)
    return out


def rotate_img(im, k):
    out = im
    for _ in range(k % 4):
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return out


def set_scale(sc):
    resize_t.scale = (sc, 1333)
    if hasattr(resize_t, 'scale_factor'):
        resize_t.scale_factor = None


N = len(val_ds) if args.limit <= 0 else min(args.limit, len(val_ds))
scales = list(args.tta_scales)
rots = list(args.tta_rots)
print(f'TTA scales={scales}  rots={rots}  nms_iou={args.nms_iou}  limit={N}')

# ---- base (无 TTA, 默认尺度) ----
base_cands = {}
with torch.no_grad():
    for i in range(N):
        ds = val_ds[i]['data_samples']
        img = mmcv.imread(ds.img_path)
        set_scale(default_scale[0])
        b, s, l = infer_image(img, flip=False)
        base_cands[int(ds.img_id)] = (b, s, l)
print(f'  base done {N}')

# ---- flip (单尺度 + 翻转) ----
flip_cands = {}
with torch.no_grad():
    for i in range(N):
        ds = val_ds[i]['data_samples']
        img = mmcv.imread(ds.img_path)
        set_scale(default_scale[0])
        allb, alls, alll = [], [], []
        for flip in (False, True):
            b, s, l = infer_image(img, flip=flip)
            allb.append(b); alls.append(s); alll.append(l)
        boxes = np.concatenate(allb, 0); scores = np.concatenate(alls, 0); labels = np.concatenate(alll, 0)
        keep = np.zeros(0, dtype=int)
        for c in np.unique(labels):
            m = labels == c
            k = nms_np(boxes[m], scores[m], iou_thr=args.nms_iou)
            keep = np.concatenate([keep, np.where(m)[0][k]])
        flip_cands[int(ds.img_id)] = (boxes[keep.astype(int)], scores[keep.astype(int)], labels[keep.astype(int)])
print(f'  flip done {N}')

# ---- msrot (多尺度 + 翻转 + 旋转) ----
msrot_cands = {}
with torch.no_grad():
    for i in range(N):
        ds = val_ds[i]['data_samples']
        img = mmcv.imread(ds.img_path)
        h0, w0 = img.shape[:2]
        allb, alls, alll = [], [], []
        for sc in scales:
            set_scale(sc)
            for k in rots:
                rimg = rotate_img(img, k)
                for flip in (False, True):
                    b, s, l = infer_image(rimg, flip=flip)  # rimg 空间坐标
                    if k != 0:
                        b = unrotate_boxes(b, k, h0)         # 映射回原图坐标
                    allb.append(b); alls.append(s); alll.append(l)
        boxes = np.concatenate(allb, 0); scores = np.concatenate(alls, 0); labels = np.concatenate(alll, 0)
        keep = np.zeros(0, dtype=int)
        for c in np.unique(labels):
            m = labels == c
            k = nms_np(boxes[m], scores[m], iou_thr=args.nms_iou)
            keep = np.concatenate([keep, np.where(m)[0][k]])
        msrot_cands[int(ds.img_id)] = (boxes[keep.astype(int)], scores[keep.astype(int)], labels[keep.astype(int)])
print(f'  msrot done {N}')


def metrics_from_cands(cands, thr):
    preds = []
    for img_id, (b, s, l) in cands.items():
        m = s >= thr
        bb, ss, ll = b[m], s[m], l[m]
        for (x1, y1, x2, y2), sc, lab in zip(bb, ss, ll):
            preds.append({
                'image_id': img_id,
                'bbox': [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                'score': float(sc),
                'category_id': int(cat_ids[int(lab)]),
            })
    if not preds:
        return (float('nan'),) * 4
    coco_dt = coco_gt.loadRes(preds)
    ev = COCOeval(coco_gt, coco_dt, 'bbox')
    ev.evaluate(); ev.accumulate(); ev.summarize()
    st = ev.stats
    prec = ev.eval['precision'][0, :, :, 0, -1]; prec = prec[prec > -1]
    rec = ev.eval['recall'][0, :, 0, -1]; rec = rec[rec > -1]
    P = float(prec.mean()) if prec.size else float('nan')
    R = float(rec.mean()) if rec.size else float('nan')
    return P, R, float(st[1]), float(st[0])  # P50, R50, mAP50, mAP50-95


THRS = [0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
cands_map = [('base', base_cands), ('flip', flip_cands), ('msrot', msrot_cands)]
rows = []
for name, cands in cands_map:
    print(f'\n==================== {name} score_thr 扫描 ====================')
    print(f'{"thr":>7}{"P@0.5":>9}{"R@0.5":>9}{"mAP50":>9}{"mAP50-95":>11}')
    for t in THRS:
        P, R, m50, m5094 = metrics_from_cands(cands, t)
        rows.append((name, t, P, R, m50, m5094))
        print(f'{t:>7.3f}{P:>9.4f}{R:>9.4f}{m50:>9.4f}{m5094:>11.4f}')

with open(args.csv_out, 'w', newline='', encoding='utf-8') as fp:
    w = csv.writer(fp)
    w.writerow(['mode', 'score_thr', 'P@0.5', 'R@0.5', 'mAP50', 'mAP50-95'])
    for r in rows:
        w.writerow([r[0], f'{r[1]:.3f}', f'{r[2]:.4f}', f'{r[3]:.4f}', f'{r[4]:.4f}', f'{r[5]:.4f}'])
print(f'\nCSV 已保存: {args.csv_out}')

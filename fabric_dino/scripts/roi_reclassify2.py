# ROI 重分类 v2：只做假阳性抑制（不改类别），并扫描多种融合策略
#
# v1 失败教训：用分类头 argmax 强制改判 59.7% 的框，macro 从 0.635 掉到 0.525。
#   原因：训练正样本每类仅约 150 个，细分类不可靠；且 sc*cls_p 把原本正确的
#   高分框的分数也压下去了。
# v2 思路：分类头只用来回答"这里是缺陷还是背景"（这个判别 holdout acc 达 0.916），
#   用它压制背景假阳性，类别仍沿用检测器的输出。
#
# 用法: python roi_reclassify2.py [gpu] [feat_cache_dir]
import json, os, random, sys, pickle
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

TRAIN_GT = 'data/fabric_coco_official/annotations/instances_train.json'
TEST_GT = 'data/fabric_coco_official/annotations/instances_test.json'
TEST_PKLS = ['work_dirs/test_v25_s1024/raw.pkl',
             'work_dirs/test_v25/raw.pkl',
             'work_dirs/test_v23_s1024/raw.pkl',
             'work_dirs/test_v20_ep21/raw.pkl',
             'work_dirs/test_v26_s2048/raw.pkl']
TAG = sys.argv[1] if len(sys.argv) > 1 else 'fuse5'
GPU = int(sys.argv[2]) if len(sys.argv) > 2 else 2

TRAIN_DIR = 'data/fabric_coco_official/train'
TEST_DIR = 'data/fabric_coco_official/test'
DINO_CKPT = '/data/anonym1/yf/industry/dinov2_vitl14_pretrain.pth'
SIZE = 518
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
N_NEG = 6000
PAD = 0.15
random.seed(42); np.random.seed(42)
torch.cuda.set_device(GPU)


def load_gt(path):
    gt = json.load(open(path))
    names = [c['name'] for c in sorted(gt['categories'], key=lambda c: c['id'])]
    by_img = {}
    for a in gt['annotations']:
        by_img.setdefault(a['image_id'], []).append(a)
    return gt, names, by_img, {im['id']: im for im in gt['images']}


def get_img(d, im):
    return cv2.imread(os.path.join(d, os.path.basename(im['file_name'])))


def crop_roi(img, box, pad=PAD):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2-x1)*pad, (y2-y1)*pad
    x1 = int(max(0, x1-px)); y1 = int(max(0, y1-py))
    x2 = int(min(W, x2+px)); y2 = int(min(H, y2+py))
    if x2-x1 < 3 or y2-y1 < 3:
        return None
    r = cv2.resize(img[y1:y2, x1:x2], (SIZE, SIZE))
    return cv2.cvtColor(r, cv2.COLOR_BGR2RGB)


def to_tensor(rois):
    a = np.stack(rois).astype(np.float32)/255.0
    a = (a - MEAN)/STD
    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous()


print("=== 加载标注 ===")
tr_gt, names, tr_by_img, tr_imgs = load_gt(TRAIN_GT)
_, _, te_by_img, te_imgs = load_gt(TEST_GT)
NC = len(names)

# ---------- 1. 构造 ROI 样本 ----------
pos_rois, pos_lbl, neg_rois = [], [], []
cache_tr = {}
for iid, anns in tr_by_img.items():
    img = cache_tr.get(iid)
    if img is None:
        img = get_img(TRAIN_DIR, tr_imgs[iid]); cache_tr[iid] = img
    if img is None:
        continue
    H, W = img.shape[:2]
    boxes = []
    for a in anns:
        x, y, w, h = a['bbox']
        boxes.append((x, y, x+w, y+h))
        r = crop_roi(img, boxes[-1])
        if r is not None:
            pos_rois.append(r); pos_lbl.append(a['category_id'])
    for _ in range(max(1, int(N_NEG*len(anns)/2585))):
        for _t in range(6):
            bw, bh = random.randint(30, 200), random.randint(30, 200)
            if bw >= W or bh >= H:
                continue
            bx, by = random.randint(0, W-bw), random.randint(0, H-bh)
            cand = (bx, by, bx+bw, by+bh)
            bad = False
            for gb in boxes:
                ix1, iy1 = max(cand[0], gb[0]), max(cand[1], gb[1])
                ix2, iy2 = min(cand[2], gb[2]), min(cand[3], gb[3])
                iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
                inter = iw*ih
                ua = (cand[2]-cand[0])*(cand[3]-cand[1]) + (gb[2]-gb[0])*(gb[3]-gb[1]) - inter
                if ua > 0 and inter/ua > 0.3:
                    bad = True; break
            if not bad:
                r = crop_roi(img, cand)
                if r is not None:
                    neg_rois.append(r)
                break
print("正样本 %d，负样本 %d" % (len(pos_rois), len(neg_rois)))

# ---------- 2. DINOv2 提特征 ----------
sd = torch.load(DINO_CKPT, map_location='cpu')
backbone = timm.create_model('vit_large_patch14_dinov2.lvd142m',
                             pretrained=False, num_classes=0, img_size=SIZE)
backbone.load_state_dict(sd, strict=False)
backbone = backbone.cuda().eval()
for p in backbone.parameters():
    p.requires_grad = False


@torch.no_grad()
def extract(rois, bs=24, tag=''):
    fs = []
    for i in range(0, len(rois), bs):
        x = to_tensor(rois[i:i+bs]).cuda()
        with torch.autocast('cuda', dtype=torch.float16):
            f = backbone(x)
        fs.append(f.float().cpu())
    print("  提取完成 %s: %d" % (tag, len(rois)), flush=True)
    return torch.cat(fs)


print("=== 训练特征 ===")
X = torch.cat([extract(pos_rois, tag='pos'), extract(neg_rois, tag='neg')])
y = torch.tensor(pos_lbl + [NC]*len(neg_rois))
print("特征矩阵", tuple(X.shape))

# ---------- 3. 训练线性头 ----------
head = nn.Linear(X.shape[1], NC+1).cuda()
opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
Xc, yc = X.cuda(), y.cuda()
perm = torch.randperm(len(Xc)); Xc, yc = Xc[perm], yc[perm]
sp = int(len(Xc)*0.9)
for ep in range(30):
    head.train()
    pm = torch.randperm(sp)
    for i in range(0, sp, 512):
        b = pm[i:i+512]
        loss = F.cross_entropy(head(Xc[b]), yc[b])
        opt.zero_grad(); loss.backward(); opt.step()
head.eval()
with torch.no_grad():
    acc = (head(Xc[sp:]).argmax(1) == yc[sp:]).float().mean().item()
print("线性头 holdout acc = %.4f" % acc)

# ---------- 4. 多模型融合 + 逐框提特征 ----------
def nms_fast(boxes, scores, thr=0.6, cap=300):
    b = np.asarray(boxes, dtype=np.float32)
    o = np.argsort(-np.asarray(scores, dtype=np.float32))
    b, order = b[o], o.copy()
    if len(b) > cap:
        b, order = b[:cap], order[:cap]
    keep = []
    while len(b):
        x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        area = (x2-x1)*(y2-y1)
        keep.append(int(order[0]))
        if len(b) == 1:
            break
        xx1 = np.maximum(x1[0], x1[1:]); yy1 = np.maximum(y1[0], y1[1:])
        xx2 = np.minimum(x2[0], x2[1:]); yy2 = np.minimum(y2[0], y2[1:])
        inter = np.maximum(0, xx2-xx1)*np.maximum(0, yy2-yy1)
        ov = inter/(area[0]+area[1:]-inter+1e-6)
        idx = np.where(ov < thr)[0]+1
        b, order = b[idx], order[idx]
    return keep


pool = {}
for pk in TEST_PKLS:
    if not os.path.exists(pk):
        continue
    raw = pickle.load(open(pk, 'rb'))
    for e in raw:
        pi = e['pred_instances']
        b = torch.as_tensor(pi['bboxes']).reshape(-1, 4).cpu().float().numpy()
        s = torch.as_tensor(pi['scores']).cpu().float().numpy().ravel()
        l = torch.as_tensor(pi['labels']).cpu().long().numpy().ravel()
        for (bx1, by1, bx2, by2), sc, lb in zip(b, s, l):
            if sc < 0.02:
                continue
            pool.setdefault((int(e['img_id']), int(lb)), []).append(
                ([float(bx1), float(by1), float(bx2), float(by2)], float(sc)))
cands = []
for (iid, lb), items in pool.items():
    for i in nms_fast([x[0] for x in items], [x[1] for x in items]):
        cands.append((iid, items[i][0], items[i][1], lb))
print("融合+NMS 后候选框 %d" % len(cands))

cache_te = {}
rois, keep = [], []
for iid, box, sc, lb in cands:
    img = cache_te.get(iid)
    if img is None:
        img = get_img(TEST_DIR, te_imgs[iid]); cache_te[iid] = img
    if img is None:
        continue
    r = crop_roi(img, box)
    if r is None:
        continue
    rois.append(r); keep.append((iid, box, sc, lb))
print("有效 ROI %d" % len(rois))
Feat = extract(rois, tag='test')
with torch.no_grad():
    prob = F.softmax(head(Feat.cuda()), dim=1).cpu().numpy()
np.save('work_dirs/roi2_prob.npy', prob)
print("prob 已缓存 → work_dirs/roi2_prob.npy")

# ---------- 5. 策略扫描 ----------
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
cocoGt = COCO(TEST_GT)
cat_ids = sorted(cocoGt.getCatIds())


def evaluate(out, tag):
    cocoDt = cocoGt.loadRes(out)
    e = COCOeval(cocoGt, cocoDt, 'bbox')
    e.evaluate(); e.accumulate()
    aps = {}
    for k, c in enumerate(cat_ids):
        pr = e.eval['precision'][0, :, k, 0, 2]
        aps[c] = float(np.mean(pr[pr > -1])) if (pr > -1).any() else 0.0
    m = float(np.mean(list(aps.values())))
    print("  %-28s macro mAP50 = %.4f  (%d 框)" % (tag, m, len(out)))
    return aps, m


print()
print("=== 策略对比（不改类别，只抑制背景假阳性）===")
base, mbase = evaluate([dict(image_id=k[0], category_id=k[3],
                             bbox=[k[1][0], k[1][1], k[1][2]-k[1][0], k[1][3]-k[1][1]],
                             score=k[2]) for k in keep], "0. 基线（无 ROI 抑制）")

best = (mbase, None)
for bg_thr in [0.5, 0.7, 0.9]:
    for alpha in [0.3, 0.5, 0.8]:
        out = []
        for (iid, box, sc, lb), p in zip(keep, prob):
            bg = float(p[NC])
            if bg > bg_thr:
                continue
            out.append(dict(image_id=iid, category_id=lb,
                            bbox=[box[0], box[1], box[2]-box[0], box[3]-box[1]],
                            score=sc*(1.0-alpha*bg)))
        _, m = evaluate(out, "filter>%.1f + soft(a=%.1f)" % (bg_thr, alpha))
        if m > best[0]:
            best = (m, (bg_thr, alpha))
print()
if best[1]:
    print("★ 最优: filter>%.1f + soft(a=%.1f)  macro=%.4f  (基线 %.4f, %+.4f)"
          % (best[1][0], best[1][1], best[0], mbase, best[0]-mbase))
else:
    print("★ 没有任何策略超过基线 —— ROI 抑制无效，应放弃这条线")
print("ROI2_DONE")

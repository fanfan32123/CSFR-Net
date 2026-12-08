# ROI 重分类：用 DINOv2 ViT-L 对检测候选框做二次判定
#
# 目的（来自诊断数据）：
#   1) 过检率 0.299 —— 大量假阳性。让一个没被检测任务"污染"的强分类器
#      复核每个候选框，能过滤掉纹理误报。
#   2) 误检率 0.123 —— 位置对但类判错。ROI 特征比检测头看得更清。
#   3) 定位召回 0.738 vs 分类召回 0.694，说明有 4.4 个点的框"找到了但判错"。
#
# 做法：DINOv2 ViT-L (518x518 原生分辨率，1024维特征) 冻结提特征，
#       在上面训一个线性分类头（17 类 + 背景 = 18 类）。
#       正样本 = train 的 GT 框；负样本 = 与 GT 无重叠的随机框。
#
# 用法:
#   python roi_reclassify.py <train_gt.json> <test_gt.json> <test_pkl> <out_pkl> [gpu]
import json, os, random, sys, pickle
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

TRAIN_GT = sys.argv[1] if len(sys.argv) > 1 else 'data/fabric_coco_official/annotations/instances_train.json'
TEST_GT = sys.argv[2] if len(sys.argv) > 2 else 'data/fabric_coco_official/annotations/instances_test.json'
TEST_PKL = sys.argv[3] if len(sys.argv) > 3 else 'work_dirs/test_v25_s1024/raw.pkl'
OUT_PKL = sys.argv[4] if len(sys.argv) > 4 else 'work_dirs/roi_recls.json'
GPU = int(sys.argv[5]) if len(sys.argv) > 5 else 2

TRAIN_DIR = 'data/fabric_coco_official/train'
TEST_DIR = 'data/fabric_coco_official/test'
DINO_CKPT = '/data/anonym1/yf/industry/dinov2_vitl14_pretrain.pth'
SIZE = 518
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
N_NEG = 6000
PAD = 0.15          # ROI 外扩比例（给分类器一点上下文）
random.seed(42)
np.random.seed(42)

torch.cuda.set_device(GPU)


def load_gt(path, img_dir):
    gt = json.load(open(path))
    names = [c['name'] for c in sorted(gt['categories'], key=lambda c: c['id'])]
    by_img = {}
    for a in gt['annotations']:
        by_img.setdefault(a['image_id'], []).append(a)
    imgs = {im['id']: im for im in gt['images']}
    return gt, names, by_img, imgs


def get_img(img_dir, im):
    return cv2.imread(os.path.join(img_dir, os.path.basename(im['file_name'])))


def crop_roi(img, box, pad=PAD):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    px, py = w * pad, h * pad
    x1 = int(max(0, x1 - px)); y1 = int(max(0, y1 - py))
    x2 = int(min(W, x2 + px)); y2 = int(min(H, y2 + py))
    if x2 - x1 < 3 or y2 - y1 < 3:
        return None
    roi = img[y1:y2, x1:x2]
    roi = cv2.resize(roi, (SIZE, SIZE))
    roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    return roi


def to_tensor(rois):
    arr = np.stack(rois).astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


print("=== 加载标注 ===")
tr_gt, names, tr_by_img, tr_imgs = load_gt(TRAIN_GT, TRAIN_DIR)
_, _, te_by_img, te_imgs = load_gt(TEST_GT, TEST_DIR)
NC = len(names)
print("类别数 %d，train 图 %d，test 图 %d" % (NC, len(tr_imgs), len(te_imgs)))

# ---------- 1. 构造 ROI 样本（正=GT，负=随机背景框）----------
pos_rois, pos_lbl = [], []
neg_rois = []
cache_tr = {}
cache_te = {}
for iid, anns in tr_by_img.items():
    im = tr_imgs[iid]
    img = cache_tr.get(iid)
    if img is None:
        img = get_img(TRAIN_DIR, im)
        cache_tr[iid] = img
    if img is None:
        continue
    H, W = img.shape[:2]
    boxes = []
    for a in anns:
        x, y, w, h = a['bbox']
        box = (x, y, x + w, y + h)
        boxes.append(box)
        r = crop_roi(img, box)
        if r is not None:
            pos_rois.append(r); pos_lbl.append(a['category_id'])
    # 负样本：随机框，与所有 GT IoU<0.3
    need = max(1, int(N_NEG * len(anns) / 2585))
    for _ in range(need):
        for _try in range(6):
            bw = random.randint(30, 200); bh = random.randint(30, 200)
            bx = random.randint(0, max(1, W - bw)); by = random.randint(0, max(1, H - bh))
            cand = (bx, by, bx + bw, by + bh)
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
print("正样本 %d 个，负样本 %d 个" % (len(pos_rois), len(neg_rois)))

# ---------- 2. 冻结 DINOv2 提特征 ----------
print("=== 加载 DINOv2 ViT-L ===")
sd = torch.load(DINO_CKPT, map_location='cpu')
backbone = timm.create_model('vit_large_patch14_dinov2.lvd142m',
                             pretrained=False, num_classes=0, img_size=SIZE)
backbone.load_state_dict(sd, strict=False)
backbone = backbone.cuda().eval()
for p in backbone.parameters():
    p.requires_grad = False


@torch.no_grad()
def extract(rois, bs=24):
    feats = []
    for i in range(0, len(rois), bs):
        x = to_tensor(rois[i:i+bs]).cuda()
        with torch.autocast('cuda', dtype=torch.float16):
            f = backbone(x)
        feats.append(f.float().cpu())
        if (i // bs) % 20 == 0:
            print("  特征提取 %d / %d" % (min(i+bs, len(rois)), len(rois)), flush=True)
    return torch.cat(feats)


print("=== 提取训练特征 ===")
Fpos = extract(pos_rois)
Fneg = extract(neg_rois)
X = torch.cat([Fpos, Fneg])
y = torch.tensor(pos_lbl + [NC] * len(neg_rois))   # NC = 背景类
print("特征矩阵", tuple(X.shape))

# ---------- 3. 训练线性分类头 ----------
print("=== 训练线性头 ===")
head = nn.Linear(X.shape[1], NC + 1).cuda()
opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
Xc, yc = X.cuda(), y.cuda()
n = len(Xc)
idx = torch.randperm(n)
Xc, yc = Xc[idx], yc[idx]
split = int(n * 0.9)
for ep in range(30):
    head.train()
    perm = torch.randperm(split)
    tot = 0.0
    for i in range(0, split, 512):
        b = perm[i:i+512]
        logit = head(Xc[b])
        loss = F.cross_entropy(logit, yc[b])
        opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item() * len(b)
    if (ep + 1) % 10 == 0:
        head.eval()
        with torch.no_grad():
            acc = (head(Xc[split:]).argmax(1) == yc[split:]).float().mean().item()
        print("  ep%-3d loss=%.4f  holdout_acc=%.4f" % (ep + 1, tot / split, acc))
head.eval()

# ---------- 4. 对 test 候选框重分类 ----------
print("=== 重分类 test 候选框 ===")
with open(TEST_PKL, 'rb') as f:
    raw = pickle.load(f)

per_img = {}
for e in raw:
    pi = e['pred_instances']
    b = torch.as_tensor(pi['bboxes']).reshape(-1, 4).cpu().float().numpy()
    s = torch.as_tensor(pi['scores']).cpu().float().numpy().ravel()
    l = torch.as_tensor(pi['labels']).cpu().long().numpy().ravel()
    per_img[int(e['img_id'])] = (b, s, l)

all_boxes, meta = [], []
for iid, (b, s, l) in per_img.items():
    for j in range(len(b)):
        if s[j] < 0.02:
            continue
        all_boxes.append((iid, b[j], float(s[j]), int(l[j])))
print("待重分类框数 %d" % len(all_boxes))

rois, keep = [], []
for iid, box, sc, lb in all_boxes:
    img = cache_te.get(iid)
    if img is None:
        img = get_img(TEST_DIR, te_imgs[iid])
        cache_te[iid] = img
    if img is None:
        continue
    r = crop_roi(img, box)
    if r is None:
        continue
    rois.append(r); keep.append((iid, box, sc, lb))

print("有效 ROI %d，提取特征..." % len(rois))
Feat = extract(rois)
with torch.no_grad():
    logit = head(Feat.cuda())
    prob = F.softmax(logit, dim=1).cpu().numpy()
Feat = None

# ---------- 5. 融合：新类别 = 分类头 argmax，新分数 = 检测分 × 类别概率 ----------
out = []
n_changed = 0
for (iid, box, sc, lb), p in zip(keep, prob):
    new_cls = int(np.argmax(p[:NC]))
    if new_cls != lb:
        n_changed += 1
    cls_p = float(p[new_cls])
    new_sc = sc * cls_p
    out.append(dict(image_id=iid, category_id=new_cls,
                    bbox=[float(box[0]), float(box[1]), float(box[2]-box[0]), float(box[3]-box[1])],
                    score=new_sc))
print("类别被改判的框: %d / %d (%.1f%%)" % (n_changed, len(keep), 100*n_changed/max(len(keep), 1)))

json.dump(out, open(OUT_PKL, 'w'))
print("已保存:", OUT_PKL)

# ---------- 6. 评估 ----------
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
cocoGt = COCO(TEST_GT)
cocoDt = cocoGt.loadRes(out)
e = COCOeval(cocoGt, cocoDt, 'bbox')
e.evaluate(); e.accumulate()
aps = {}
for k, c in enumerate(sorted(cocoGt.getCatIds())):
    pr = e.eval['precision'][0, :, k, 0, 2]
    aps[c] = float(np.mean(pr[pr > -1])) if (pr > -1).any() else 0.0
print()
print("=== ROI 重分类后 ===")
for k, c in enumerate(sorted(cocoGt.getCatIds())):
    nm = [x['name'] for x in cocoGt.loadCats([c])][0]
    print("  %-9s %.4f" % (nm, aps[c]))
print("  macro mAP50 = %.4f" % np.mean(list(aps.values())))
print("（对照：重分类前 v25@1024 单模型 = 0.6350，4 份融合 = 0.6659）")
print("ROI_DONE")

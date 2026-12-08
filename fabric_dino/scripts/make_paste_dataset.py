# Copy-Paste 小目标增强：把小目标实例复制粘贴到其他训练图
#
# 为什么不加 Mosaic：
#   Mosaic 把 4 张图缩放到同一尺寸再拼成 2x2，等于把目标再缩小 2 倍。
#   我们的核心矛盾恰恰是"目标太小"（bd 11px → @1024 只有 5.7px），
#   Mosaic 会让它变成 2.8px，方向完全相反。所以这里只做 Copy-Paste（不缩放目标）。
#
# 动机：train 里 bd 只有 58 张图/255 框、heidian 76/231、lj 77/106 —— 样本量是硬约束。
#       Copy-Paste 直接增加小目标的出现密度，不改目标尺寸。
#
# 用法：python make_paste_dataset.py [SRC] [DST] [seed]
import json, os, random, shutil, sys
import cv2
import numpy as np

SRC = sys.argv[1] if len(sys.argv) > 1 else 'data/fabric_coco_official'
DST = sys.argv[2] if len(sys.argv) > 2 else 'data/fabric_coco_paste'
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 42
random.seed(SEED)
np.random.seed(SEED)

# 增强的目标类（小目标 + 训练样本少的）
TARGET = {'bd', 'heidian', 'wy', 'lj', 'bmss', 'zmty'}
MAX_PASTE = 3        # 每张图最多粘几个
MARGIN = 2           # patch 边距（把缺陷附近的上下文一起带过去）
IOU_AVOID = 0.10     # 粘贴框与已有标注的 IoU 上限

src_ann = os.path.join(SRC, 'annotations', 'instances_train.json')
gt = json.load(open(src_ann))
cats = {c['name']: c['id'] for c in gt['categories']}
id2name = {c['id']: c['name'] for c in gt['categories']}
tgt_ids = {cats[n] for n in TARGET if n in cats}
print("增强目标类:", {n: cats[n] for n in TARGET if n in cats})

img_by_id = {im['id']: im for im in gt['images']}
anns_by_img = {}
for a in gt['annotations']:
    anns_by_img.setdefault(a['image_id'], []).append(a)


def iou_xyxy(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


# ---------- 1. 收集目标类实例 patch ----------
def load_img(im):
    p = os.path.join(SRC, 'train', os.path.basename(im['file_name']))
    return cv2.imread(p)


patches = []   # (patch_bgr, cls_id, w, h)
scanned = 0
for iid, im in img_by_id.items():
    target_anns = [a for a in anns_by_img.get(iid, []) if a['category_id'] in tgt_ids]
    if not target_anns:
        continue
    img = load_img(im)
    if img is None:
        continue
    scanned += 1
    H, W = img.shape[:2]
    for a in target_anns:
        x, y, w, h = a['bbox']
        x1 = max(0, int(x) - MARGIN); y1 = max(0, int(y) - MARGIN)
        x2 = min(W, int(x + w) + MARGIN); y2 = min(H, int(y + h) + MARGIN)
        if x2 - x1 < 3 or y2 - y1 < 3:
            continue
        patches.append((img[y1:y2, x1:x2].copy(), a['category_id']))
print("扫描 %d 张含目标类的图，提取 %d 个实例 patch" % (scanned, len(patches)))
if not patches:
    raise SystemExit("没有可用 patch")

# ---------- 2. 生成增强图 ----------
os.makedirs(os.path.join(DST, 'train'), exist_ok=True)
os.makedirs(os.path.join(DST, 'annotations'), exist_ok=True)

new_images, new_anns = [], []
ann_id = 1
n_paste_total = 0

for idx, (iid, im) in enumerate(img_by_id.items()):
    base = os.path.basename(im['file_name'])
    stem = os.path.splitext(base)[0]
    orig_anns = anns_by_img.get(iid, [])

    # 原图软链（保留原始分布）
    link = os.path.join(DST, 'train', base)
    if not os.path.exists(link):
        os.symlink(os.path.abspath(os.path.join(SRC, 'train', base)), link)
    new_images.append(dict(id=iid, file_name=base,
                           width=im['width'], height=im['height']))
    for a in orig_anns:
        new_anns.append(dict(id=ann_id, image_id=iid, category_id=a['category_id'],
                             bbox=a['bbox'], area=a['area'], iscrowd=0))
        ann_id += 1

    # 增强副本
    img = load_img(im)
    if img is None:
        continue
    H, W = img.shape[:2]
    occupied = [[a['bbox'][0], a['bbox'][1],
                 a['bbox'][0] + a['bbox'][2], a['bbox'][1] + a['bbox'][3]] for a in orig_anns]
    added = []
    n_try = random.randint(0, MAX_PASTE)
    for _ in range(n_try):
        patch, cid = patches[random.randrange(len(patches))]
        ph, pw = patch.shape[:2]
        if ph >= H or pw >= W:
            continue
        placed = False
        for _ in range(12):
            px = random.randint(0, W - pw)
            py = random.randint(0, H - ph)
            cand = [px, py, px + pw, py + ph]
            if any(iou_xyxy(cand, ob) > IOU_AVOID for ob in occupied):
                continue
            img[py:py+ph, px:px+pw] = patch
            occupied.append(cand)
            added.append((cand, cid))
            placed = True
            break
        if not placed:
            continue

    if added:
        new_id = max(img_by_id.keys()) + 1 + idx
        fn = stem + '_cp.jpg'
        cv2.imwrite(os.path.join(DST, 'train', fn), img,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        new_images.append(dict(id=new_id, file_name=fn, width=W, height=H))
        for (bx1, by1, bx2, by2), cid in added:
            new_anns.append(dict(id=ann_id, image_id=new_id, category_id=cid,
                                 bbox=[float(bx1), float(by1), float(bx2-bx1), float(by2-by1)],
                                 area=float((bx2-bx1)*(by2-by1)), iscrowd=0))
            ann_id += 1
        n_paste_total += len(added)

print("生成增强副本，粘贴实例共 %d 个" % n_paste_total)

out = dict(images=new_images,
           annotations=new_anns,
           categories=gt['categories'],
           info=gt.get('info', {}), licenses=gt.get('licenses', []))
json.dump(out, open(os.path.join(DST, 'annotations', 'instances_train.json'), 'w'))

# ---------- 3. val/test 软链 ----------
for split in ['val', 'test']:
    os.makedirs(os.path.join(DST, split), exist_ok=True)
    sdir = os.path.join(SRC, split)
    if os.path.isdir(sdir):
        for f in os.listdir(sdir):
            lp = os.path.join(DST, split, f)
            if not os.path.exists(lp):
                os.symlink(os.path.abspath(os.path.join(sdir, f)), lp)
    sf = os.path.join(SRC, 'annotations', 'instances_%s.json' % split)
    if os.path.exists(sf):
        tgt = os.path.join(DST, 'annotations', 'instances_%s.json' % split)
        if not os.path.exists(tgt):
            shutil.copy2(sf, tgt)

print("完成：train %d 图 / %d 框（原 %d 图）"
      % (len(new_images), len(new_anns), len(gt['images'])))
print("输出目录:", DST)

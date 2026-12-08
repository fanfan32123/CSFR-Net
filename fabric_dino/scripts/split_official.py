# 把官方原始数据 data_official（VOC xml + bmp）划分成 train/val/test 并转成 COCO
#
# 设计：
#   * 分层策略：每张图按其"最稀有类别"分组，组内再按 70/15/15 划分，
#     保证长尾类（yy 只有 29 个框）在 val/test 里也有样本，同时三份严格不相交。
#   * 类别 id 用 0-based（与 data/fabric_coco 一致）——
#     注意本项目自带的 convert_voc_to_coco_3split.py 输出 1-based，
#     与我们的评估脚本（预测 label 是 0-based）对不上，会重现 off-by-one 老坑。
#   * 图片用软链指向原 bmp，不复制（原图 2048²，1807 张约 21G）。
#
# 用法（fabric_dino/ 下）：
#   python scripts/split_official.py [root] [out] [seed]
import json
import os
import random
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

ROOT = sys.argv[1] if len(sys.argv) > 1 else '/data/anonym1/yf/fabric/data_official'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'data/fabric_coco_official'
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 42

CLASSES = ('lj', 'bd', 'heidian', 'wy', 'zyc', 'zmty', 'cq', 'zj', 'bj',
           'jt', 'yy', 'bmss', 'zy', 'pd', 'HD', 'cy', 'jiaodai')
c2id = {c: i for i, c in enumerate(CLASSES)}
R = 0.70, 0.15, 0.15

ann_dir = os.path.join(ROOT, 'Annotations')
img_dir = os.path.join(ROOT, 'images')

per_img = {}
global_cnt = Counter()
for fn in sorted(os.listdir(ann_dir)):
    if not fn.endswith('.xml'):
        continue
    base = fn[:-4]
    root = ET.parse(os.path.join(ann_dir, fn)).getroot()
    boxes = []
    for o in root.findall('.//object'):
        name = o.findtext('name')
        if name not in c2id:
            print('[warn] 未知类别 %s @ %s' % (name, fn))
            continue
        b = o.find('bndbox')
        x1 = float(b.findtext('xmin'))
        y1 = float(b.findtext('ymin'))
        x2 = float(b.findtext('xmax'))
        y2 = float(b.findtext('ymax'))
        if x2 <= x1 or y2 <= y1:
            continue
        cid = c2id[name]
        boxes.append((cid, x1, y1, x2 - x1, y2 - y1))
        global_cnt[cid] += 1
    img_path = os.path.join(img_dir, base + '.bmp')
    if not os.path.exists(img_path):
        print('[warn] 缺图 %s' % base)
        continue
    per_img[base] = boxes

print('图片 %d 张，框 %d 个' % (len(per_img), sum(global_cnt.values())))
print('类别框数：', ', '.join('%s=%d' % (CLASSES[c], global_cnt[c]) for c in range(len(CLASSES))))

# 每张图的"最稀有类别"（框数最少的那一类），作为分层依据
rarity = {c: global_cnt[c] for c in range(len(CLASSES))}
primary = {}
for base, boxes in per_img.items():
    if boxes:
        primary[base] = min((b[0] for b in boxes), key=lambda c: rarity[c])
    else:
        primary[base] = -1

rng = random.Random(SEED)
groups = defaultdict(list)
for base in per_img:
    groups[primary[base]].append(base)

split_of = {}
for c, members in sorted(groups.items(), key=lambda kv: rarity.get(kv[0], 0)):
    members = sorted(members)
    rng.shuffle(members)
    n = len(members)
    n_tr = int(round(n * R[0]))
    n_va = int(round(n * R[1]))
    if n >= 3:                       # 至少保证 val/test 各 1 张
        n_va = max(n_va, 1)
        n_te = max(n - n_tr - n_va, 1)
        n_tr = n - n_va - n_te
    else:
        n_va = n_te = 0
        n_tr = n
    for i, b in enumerate(members):
        split_of[b] = 'train' if i < n_tr else ('val' if i < n_tr + n_va else 'test')

for s in ['train', 'val', 'test']:
    os.makedirs(os.path.join(OUT, s), exist_ok=True)
os.makedirs(os.path.join(OUT, 'annotations'), exist_ok=True)

for split in ['train', 'val', 'test']:
    bases = sorted(b for b in per_img if split_of[b] == split)
    images, anns = [], []
    for i, base in enumerate(bases, start=1):
        src = os.path.join(img_dir, base + '.bmp')
        dst = os.path.join(OUT, split, base + '.bmp')
        if not os.path.exists(dst):
            os.symlink(src, dst)
        images.append(dict(id=i, file_name=base + '.bmp', width=2048, height=2048))
        for (cid, x, y, w, h) in per_img[base]:
            anns.append(dict(id=len(anns) + 1, image_id=i, category_id=cid,
                             bbox=[x, y, w, h], area=w * h, iscrowd=0))
    cnt = Counter(a['category_id'] for a in anns)
    out = dict(images=images, annotations=anns,
               categories=[dict(id=i, name=c) for i, c in enumerate(CLASSES)])
    json.dump(out, open(os.path.join(OUT, 'annotations', 'instances_%s.json' % split), 'w'))
    miss = [CLASSES[c] for c in range(len(CLASSES)) if cnt[c] == 0]
    print('%-5s 图 %4d  框 %4d  缺类: %s' % (split, len(images), len(anns), miss if miss else '无'))
    print('      每类框数: ' + ', '.join('%s=%d' % (CLASSES[c], cnt[c]) for c in range(len(CLASSES))))
print('输出:', OUT)

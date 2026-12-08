# 生成 few-shot 子集（口径与项目历史 detectron2 版一致）
#
# 规则（沿用 server_package/train_evaluate.py::build_few_shot_subset）：
#   K-shot = 每个类别随机抽 K 张【图】，取所有类别抽到的图的并集作为训练集，
#   保留这些图上的【全部】标注（不是只留被抽中的框）。
#
# 用法（fabric_dino/ 下）：
#   python scripts/make_fewshot_dataset.py [K...]
import json
import os
import random
import sys

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SRC_ROOT = os.path.join(BASE, 'data', 'fabric_coco_official')
SRC_TRAIN_JSON = os.path.join(SRC_ROOT, 'annotations', 'instances_train.json')
SRC_TRAIN_IMG = os.path.join(SRC_ROOT, 'train')
SEED = 42
SHOTS = [int(x) for x in sys.argv[1:]] or [1, 3, 5, 10]

data = json.load(open(SRC_TRAIN_JSON))
cat_to_images = {}
for a in data['annotations']:
    cat_to_images.setdefault(a['category_id'], set()).add(a['image_id'])

for k in SHOTS:
    rng = random.Random(SEED)
    sel = set()
    for cid in sorted(cat_to_images):
        ids = sorted(cat_to_images[cid])
        rng.shuffle(ids)
        sel.update(ids[:k])
    sub_imgs = [im for im in data['images'] if im['id'] in sel]
    sub_anns = [a for a in data['annotations'] if a['image_id'] in sel]
    out = os.path.join(BASE, 'data', 'fabric_coco_fs%d' % k)
    os.makedirs(os.path.join(out, 'annotations'), exist_ok=True)
    os.makedirs(os.path.join(out, 'train'), exist_ok=True)
    n_bad = 0
    for im in sub_imgs:
        src = os.path.join(SRC_TRAIN_IMG, os.path.basename(im['file_name']))
        dst = os.path.join(out, 'train', os.path.basename(im['file_name']))
        if os.path.islink(dst) or os.path.exists(dst):
            continue
        if not os.path.exists(src):
            n_bad += 1
            continue
        os.symlink(os.path.abspath(src), dst)   # 绝对路径，避免相对软链解析到链接自身目录
    json.dump(dict(images=sub_imgs, annotations=sub_anns, categories=data['categories']),
              open(os.path.join(out, 'annotations', 'instances_train.json'), 'w'))
    ok = sum(1 for im in sub_imgs
             if os.path.exists(os.path.join(out, 'train', os.path.basename(im['file_name']))))
    per = {}
    for a in sub_anns:
        per[a['category_id']] = per.get(a['category_id'], 0) + 1
    print('%2d-shot: 图 %3d（软链可用 %d，缺源 %d）  框 %4d'
          % (k, len(sub_imgs), ok, n_bad, len(sub_anns)))
    print('        每类框数 %s'
          % ' '.join('%s=%d' % (c['name'], per.get(c['id'], 0)) for c in data['categories']))

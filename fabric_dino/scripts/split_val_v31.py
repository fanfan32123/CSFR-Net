# v31 数据：官方 train + val 的 70%（val 剩 30% 留作干净验证集）
import json
import os
import random

base = 'data/fabric_coco_official'
tr = json.load(open(base + '/annotations/instances_train.json'))
va = json.load(open(base + '/annotations/instances_val.json'))
print("原始：train %d 图 / %d 框，val %d 图 / %d 框"
      % (len(tr['images']), len(tr['annotations']),
         len(va['images']), len(va['annotations'])))

rng = random.Random(42)
va_imgs = list(va['images'])
rng.shuffle(va_imgs)
n_train = int(len(va_imgs) * 0.7)
val_train = va_imgs[:n_train]
val_hold = va_imgs[n_train:]

val_tr_ids = {im['id'] for im in val_train}
val_ho_ids = {im['id'] for im in val_hold}


def build(img_list, ann_list, categories):
    new = {'images': [], 'annotations': [], 'categories': categories}
    idmap = {}
    for i, im in enumerate(img_list, start=1):
        idmap[im['id']] = i
        new['images'].append(dict(id=i, file_name=os.path.basename(im['file_name']),
                                  width=im['width'], height=im['height']))
    for a in ann_list:
        b = dict(a)
        b['image_id'] = idmap[a['image_id']]
        b['id'] = len(new['annotations']) + 1
        new['annotations'].append(b)
    return new


# 训练集 = train 全部 + val 的 70%
train_new = build(tr['images'] + val_train,
                  tr['annotations'] + [a for a in va['annotations'] if a['image_id'] in val_tr_ids],
                  tr['categories'])
# 验证集 = val 的 30%
val_new = build(val_hold,
                [a for a in va['annotations'] if a['image_id'] in val_ho_ids],
                tr['categories'])

p1 = base + '/annotations/instances_train_v31.json'
p2 = base + '/annotations/instances_val_v31.json'
json.dump(train_new, open(p1, 'w'))
json.dump(val_new, open(p2, 'w'))

print()
print("v31 训练集：%d 图 / %d 框  (+%.0f%%)"
      % (len(train_new['images']), len(train_new['annotations']),
         (len(train_new['images']) / len(tr['images']) - 1) * 100))
print("v31 验证集：%d 图 / %d 框（干净，未参与训练）"
      % (len(val_new['images']), len(val_new['annotations'])))

import collections
c0 = collections.Counter(a['category_id'] for a in tr['annotations'])
c1 = collections.Counter(a['category_id'] for a in train_new['annotations'])
names = {c['id']: c['name'] for c in tr['categories']}
print()
print("%-9s %8s %8s %8s" % ("类别", "原train", "v31", "增量"))
for c in sorted(names):
    print("%-9s %8d %8d %+8d" % (names[c], c0[c], c1[c], c1[c] - c0[c]))

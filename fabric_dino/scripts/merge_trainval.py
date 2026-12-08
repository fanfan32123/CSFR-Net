# 合并官方 train + val 的 GT，生成 train_plusval（图片用软链）
import json
import os

base = 'data/fabric_coco_official'
tr = json.load(open(base + '/annotations/instances_train.json'))
va = json.load(open(base + '/annotations/instances_val.json'))

print("train file_name 样例:", [im['file_name'] for im in tr['images'][:2]])
print("val   file_name 样例:", [im['file_name'] for im in va['images'][:2]])

trn = {os.path.basename(im['file_name']) for im in tr['images']}
van = {os.path.basename(im['file_name']) for im in va['images']}
print("train %d 图 / val %d 图，重名 %d 个" % (len(trn), len(van), len(trn & van)))

# 1. 图片软链
dst = base + '/train_plusval'
os.makedirs(dst, exist_ok=True)
n_link = 0
for split in ['train', 'val']:
    src = base + '/' + split
    if not os.path.isdir(src):
        print("  警告：目录不存在", src)
        continue
    for f in os.listdir(src):
        p = os.path.join(src, f)
        if not os.path.isfile(p):
            continue
        link = os.path.join(dst, f)
        if not os.path.exists(link):
            os.symlink(os.path.abspath(p), link)
            n_link += 1
print("软链 %d 张 -> %s（现共 %d 个文件）" % (n_link, dst, len(os.listdir(dst))))

# 2. 合并标注（image_id 重新编号，避免跨 split 冲突）
new = {'images': [], 'annotations': [], 'categories': tr['categories']}
idmap = {}
for i, im in enumerate(tr['images'] + va['images'], start=1):
    idmap[im['id']] = i
    new['images'].append(dict(id=i, file_name=os.path.basename(im['file_name']),
                              width=im['width'], height=im['height']))
for a in tr['annotations'] + va['annotations']:
    b = dict(a)
    b['image_id'] = idmap[a['image_id']]
    b['id'] = len(new['annotations']) + 1
    new['annotations'].append(b)

out = base + '/annotations/instances_train_plusval.json'
json.dump(new, open(out, 'w'))
print()
print("合并完成：%d 图 / %d 框 -> %s" % (len(new['images']), len(new['annotations']), out))

# 3. 逐类框数对比
import collections
c0 = collections.Counter(a['category_id'] for a in tr['annotations'])
c1 = collections.Counter(a['category_id'] for a in new['annotations'])
names = {c['id']: c['name'] for c in tr['categories']}
print()
print("%-9s %8s %8s" % ("类别", "原train", "合并后"))
for c in sorted(names):
    print("%-9s %8d %8d" % (names[c], c0[c], c1[c]))

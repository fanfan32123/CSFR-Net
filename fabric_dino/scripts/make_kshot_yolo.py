# 生成 1/3/5/10-shot 的 YOLO 格式数据集（供 few-shot 微调与自测）
# 抽样口径：每类随机抽 K 张图（seed=42），取并集，保留图上全部标注
import json
import os
import random

BASE = 'data/fabric_coco_official'
OUT_ROOT = 'data/kshot_yolo'
KS = [1, 3, 5, 10]
SEED = 42

NAMES = {}


def load(split):
    g = json.load(open('%s/annotations/instances_%s.json' % (BASE, split)))
    for c in g['categories']:
        NAMES[c['id']] = c['name']
    img2ann = {}
    for a in g['annotations']:
        img2ann.setdefault(a['image_id'], []).append(a)
    return g, img2ann


def write_split(g, img2ann, img_dir, ids, out_dir):
    """写 images/labels 到 out_dir"""
    os.makedirs(os.path.join(out_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'labels'), exist_ok=True)
    n_box = 0
    for im in g['images']:
        if im['id'] not in ids:
            continue
        fn = os.path.basename(im['file_name'])
        src = os.path.join(img_dir, fn)
        if not os.path.exists(src):
            continue
        dst_img = os.path.join(out_dir, 'images', fn)
        if not os.path.exists(dst_img):
            os.symlink(os.path.abspath(src), dst_img)
        W, H = im['width'], im['height']
        lines = []
        for a in img2ann.get(im['id'], []):
            x, y, w, h = a['bbox']
            cx, cy = (x + w / 2) / W, (y + h / 2) / H
            lines.append("%d %.6f %.6f %.6f %.6f" %
                         (a['category_id'], cx, cy, w / W, h / H))
            n_box += 1
        with open(os.path.join(out_dir, 'labels',
                               os.path.splitext(fn)[0] + '.txt'), 'w') as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
    return len(os.listdir(os.path.join(out_dir, 'images'))), n_box


def yaml(path_root, out_yaml):
    names = "\n".join("  %d: %s" % (i, NAMES[i]) for i in sorted(NAMES))
    with open(out_yaml, 'w') as f:
        f.write("path: %s\ntrain: images/train\nval: images/val\n"
                "nc: %d\nnames:\n%s\n" % (path_root, len(NAMES), names))


tr, tr_ann = load('train')
va, va_ann = load('val')
print("官方 train %d 图 / val %d 图" % (len(tr['images']), len(va['images'])))

# 每类 -> 含该类的图列表
cls2imgs = {}
for iid, anns in tr_ann.items():
    for a in anns:
        cls2imgs.setdefault(a['category_id'], set()).add(iid)

os.makedirs(OUT_ROOT, exist_ok=True)
all_val_ids = {im['id'] for im in va['images']}

print()
print("%-6s %8s %8s %8s %10s" % ("K", "图片", "框", "缺失类", "说明"))
for K in KS:
    rng = random.Random(SEED)
    sel = set()
    for c in sorted(cls2imgs):
        pool = sorted(cls2imgs[c])
        rng.shuffle(pool)
        sel.update(pool[:K])
    d = os.path.join(OUT_ROOT, '%dshot' % K)
    n_img, n_box = write_split(tr, tr_ann, BASE + '/train', sel,
                               os.path.join(d, 'train'))
    write_split(va, va_ann, BASE + '/val', all_val_ids,
                os.path.join(d, 'val'))
    yaml(os.path.abspath(d), os.path.join(d, 'data.yaml'))
    covered = {a['category_id'] for iid in sel for a in tr_ann.get(iid, [])}
    miss = len(NAMES) - len(covered)
    print("%-6s %8d %8d %8d %10s" % ("%d-shot" % K, n_img, n_box, miss,
                                     "OK" if miss == 0 else "有缺失!"))

print()
print("输出目录：%s/<K>shot/{images,labels}/{train,val} + data.yaml" % OUT_ROOT)
print("KSHOT_DONE")

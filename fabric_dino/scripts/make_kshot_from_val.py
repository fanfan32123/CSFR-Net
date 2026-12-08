# 从官方 val 抽 1/3/5/10-shot（干净版）：
#   train = 抽出的 K-shot 图   val = val 中剩余的图
# 为什么用 val 抽：base 权重（runs_clean/distill）是在官方 train 上训的，
#   从未见过 val，因此这个 few-shot 验证是干净的（不泄漏）。
import json
import os
import random

BASE = 'data/fabric_coco_official'
OUT_ROOT = 'data/kshot_val'
KS = [1, 3, 5, 10]
SEED = 42

NAMES = {}
g = json.load(open(BASE + '/annotations/instances_val.json'))
for c in g['categories']:
    NAMES[c['id']] = c['name']
img2ann = {}
for a in g['annotations']:
    img2ann.setdefault(a['image_id'], []).append(a)

cls2imgs = {}
for iid, anns in img2ann.items():
    for a in anns:
        cls2imgs.setdefault(a['category_id'], set()).add(iid)

print("官方 val：%d 图 / %d 框" % (len(g['images']), len(g['annotations'])))
print("各类含该类图数：%s" % {NAMES[c]: len(cls2imgs[c]) for c in sorted(cls2imgs)})


def write_split(ids, out_dir, need_label=True):
    os.makedirs(os.path.join(out_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'labels'), exist_ok=True)
    n_box = 0
    for im in g['images']:
        if im['id'] not in ids:
            continue
        fn = os.path.basename(im['file_name'])
        src = os.path.join(BASE, 'val', fn)
        if not os.path.exists(src):
            continue
        dst = os.path.join(out_dir, 'images', fn)
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(src), dst)
        W, H = im['width'], im['height']
        lines = []
        if need_label:
            for a in img2ann.get(im['id'], []):
                x, y, w, h = a['bbox']
                lines.append("%d %.6f %.6f %.6f %.6f" %
                             (a['category_id'], (x + w / 2) / W, (y + h / 2) / H,
                              w / W, h / H))
                n_box += 1
        with open(os.path.join(out_dir, 'labels',
                               os.path.splitext(fn)[0] + '.txt'), 'w') as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
    return len(os.listdir(os.path.join(out_dir, 'images'))), n_box


def write_yaml(root, out):
    names = "\n".join("  %d: %s" % (i, NAMES[i]) for i in sorted(NAMES))
    with open(out, 'w') as f:
        f.write("path: %s\ntrain: train/images\nval: val/images\nnc: %d\nnames:\n%s\n"
                % (root, len(NAMES), names))


os.makedirs(OUT_ROOT, exist_ok=True)
all_ids = {im['id'] for im in g['images']}

print()
print("%-9s %9s %7s %9s %7s" % ("K", "训练图", "训练框", "验证图", "缺失类"))
for K in KS:
    rng = random.Random(SEED)
    sel = set()
    short = []
    for c in sorted(cls2imgs):
        pool = sorted(cls2imgs[c])
        rng.shuffle(pool)
        take = pool[:K]
        if len(take) < K:
            short.append(NAMES[c])
        sel.update(take)
    d = os.path.join(OUT_ROOT, '%dshot' % K)
    n_img, n_box = write_split(sel, os.path.join(d, 'train'))
    n_val, _ = write_split(all_ids - sel, os.path.join(d, 'val'), need_label=True)
    write_yaml(os.path.abspath(d), os.path.join(d, 'data.yaml'))
    covered = {a['category_id'] for iid in sel for a in img2ann.get(iid, [])}
    miss = len(NAMES) - len(covered)
    print("%-9s %9d %7d %9d %7d %s" % ("%d-shot" % K, n_img, n_box, n_val, miss,
                                       ("(不足K张的类: %s)" % ",".join(short)) if short else ""))
print()
print("输出：%s/<K>shot/{images,labels}/{train,val} + data.yaml" % OUT_ROOT)
print("KSHOT_VAL_DONE")

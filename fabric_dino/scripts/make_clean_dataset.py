# 搭建干净训练数据集（无泄漏）：只用官方划分的 train/val
#
# 背景：data/ 那份"增强数据"是把完整 1807 张扩充后随机切的，
#       它的 train 里有 194/273 张与官方 test 同名 → 训练会泄漏测试图。
#       所以 YOLO 的所有历史指标（0.467 / 0.615）都不可信，必须用官方划分重训。
#
# 产出：
#   /data/anonym1/yf/fabric/data_clean/images/train -> 官方 1264 张（软链）
#   /data/anonym1/yf/fabric/data_clean/labels/train -> GT 标签（先由本脚本复制）
#   /data/anonym1/yf/fabric/data_clean/images/val   -> 官方 270 张（软链）
#   /data/anonym1/yf/fabric/data_clean/labels/val   -> GT 标签
# 伪标签稍后由 make_pseudo_labels.py 覆盖进 labels/train 的副本目录。
import json
import os
import shutil
import sys

BASE = '/data/anonym1/yf/fabric'
COCO = os.path.join(BASE, 'fabric_dino/data/fabric_coco_official')
OFF_IMG = os.path.join(BASE, 'data_official/images')
OFF_LAB = os.path.join(BASE, 'data_official/labels')
OUT = os.path.join(BASE, 'data_clean')

# 干净的伪标签输出目录（脚本会写 GT+伪框）
PSEUDO_OUT = os.path.join(BASE, 'data_pseudo_clean/train_labels')


def link_split(split):
    js = json.load(open(os.path.join(COCO, 'annotations', 'instances_%s.json' % split)))
    names = [os.path.basename(im['file_name']) for im in js['images']]
    for d in ['%s/images/%s' % (OUT, split), '%s/labels_gt/%s' % (OUT, split)]:
        os.makedirs(d, exist_ok=True)
    n_img = n_lab = 0
    for nm in names:
        base = os.path.splitext(nm)[0]
        src_img = os.path.join(OFF_IMG, nm)
        dst_img = os.path.join(OUT, 'images', split, nm)
        if not os.path.lexists(dst_img) and os.path.exists(src_img):
            os.symlink(src_img, dst_img)
            n_img += 1
        src_lab = os.path.join(OFF_LAB, base + '.txt')
        dst_lab = os.path.join(OUT, 'labels_gt', split, base + '.txt')
        if os.path.exists(src_lab) and not os.path.exists(dst_lab):
            shutil.copy(src_lab, dst_lab)
            n_lab += 1
    print('%-5s 图 %d 标签 %d' % (split, len(names), n_lab))
    return names


print('--- 官方划分（无泄漏）---')
link_split('train')
link_split('val')
link_split('test')

# -------------------------------------------------------------
# DINO-R50-4scale — v16 = v5 数据集(v4-train + 增强抽样475) + R50
#
# v5 = v4-train(2015) + bd200(dataset_8classes) + zj150(dataset_8classes)
#     + bmss86(enhancement) + zy39(附加数据集) = 2490图。
#   val/test 沿用 v4 不动(431/434), v15 val 指标可比, test 仍封存。
#   增强图全部对应 v4-train 原图(无泄漏), md5 判重。
#
# 与 v15 的唯一差异：data_root 指向 fabric_coco_v5。
#   训练计划沿用 v14/v15(24ep, milestones[20])，内存防护继承。
#
# 用法（在 fabric_dino/ 下）:
#   PYTHONPATH=D:/dino/fabric_dino python _train_safe.py \
#     mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v16.py \
#     --work-dir work_dirs/dino_fabric_v16
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v15.py']

data_root = 'D:/dino/fabric_dino/data/fabric_coco_v5'

train_dataloader = dict(
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_train.json',
                 data_prefix=dict(img='train/')))
val_dataloader = dict(
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_val.json',
                 data_prefix=dict(img='val/')))
test_dataloader = dict(
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_test.json',
                 data_prefix=dict(img='test/')))

val_evaluator = dict(ann_file=data_root + '/annotations/instances_val.json')
test_evaluator = dict(ann_file=data_root + '/annotations/instances_test.json')

default_scope = 'mmdet'

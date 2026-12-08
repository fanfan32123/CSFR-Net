# -------------------------------------------------------------
# DINO-R50-4scale — v15 = v4 数据集(加抽样数据重划) + R50
#
# v4 = v3数据池(2240) + 附加抽样640图(180heidian/100zmty/100zy/100pd/160HD),
#   重新分层划分 train2015/val431/test434。md5判重防泄漏,三份交集=0。
#   备份=fabric_coco_v3 不动,效果不佳可回滚。
#
# 与 v14 的唯一差异：data_root 指向 fabric_coco_v4。
#   训练计划沿用 v5/v14(24ep, milestones[20])，内存防护继承 v14。
#
# ⚠️ v4 是全新划分，v15 指标与 v14(v3) 不直接可比；test(434)留最终一次性评估。
#
# 用法（在 fabric_dino/ 下）:
#   PYTHONPATH=D:/dino/fabric_dino python _train_safe.py \
#     mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v15.py \
#     --work-dir work_dirs/dino_fabric_v15
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v14.py']

data_root = 'D:/dino/fabric_dino/data/fabric_coco_v4'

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

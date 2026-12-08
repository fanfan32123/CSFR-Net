# -------------------------------------------------------------
# DINO-R50-4scale — v18 = v7 数据集 + v16 训练方法（用户指定）
#
# v7 = v6 train(3685) + all/9 jt(175) + all/11 bmss(113) = 3973图/6740框。
#   jt 86→240, bmss 292→463（补全 all 缺的最后两类）。
#   val/test 沿用 v6 不动(270/271) → v18 与 v17 同 val 直接可比。
#   与 v6 三份 md5 判重（jt 重复5/bmss 内部重复7 已剔除），三份交集=0。
#
# 训练方法 = v16 验证过的最稳配置（用户明确"v17显然不行，用v16方法"）：
#   24ep + MultiStepLR(milestones=[20])，无 EMA。
#   v17 的 36ep+cosine+EMA 证伪：ep19 峰值 0.587 后持续回落至 0.551，
#   低 LR 精修期被增强图噪声干扰（同 v16 结论）。回到 24ep 短平快。
#   保留 save_best(coco/bbox_mAP_50)（无害，省手动找 epoch）。
#
# 用法（在 fabric_dino/ 下）:
#   PYTHONPATH=D:/dino/fabric_dino python _train_safe.py \
#     mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v18.py \
#     --work-dir work_dirs/dino_fabric_v18
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v16.py']

# 相对路径：以项目根目录 fabric_dino/ 为基准（_train_safe.py 会锚定 cwd 到此目录）
# 换机器无需修改；若数据集名不同，改这一行即可
data_root = 'data/fabric_coco_v7'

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

# ---- v16 训练计划：24ep + MultiStepLR ----
max_epochs = 24
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[max_epochs - 4], gamma=0.1)
]

# ---- 保留 save_best（无 EMA）----
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1,
                    save_best='coco/bbox_mAP_50', rule='greater',
                    max_keep_ckpts=3, save_last=True))

default_scope = 'mmdet'

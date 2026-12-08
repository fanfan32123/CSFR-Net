# ------------------------------------------------------------------
# v31 = v25 + 把官方 val 的 70% 并入训练集（数据量 +15%）
#
# 动机：
#   官方只给了 1264 张 train，而 val 有 270 张、带完整人工标注。
#   此前所有实验都只用了 train（1264 张），val 仅作监控。
#   把 val 的 70%（189 张）并入训练，训练集 1264 → 1453 图
#   （2585 → 3004 框，+15%）。剩下 30%（81 图 / 214 框）留作干净验证集。
#
# 与 v30 的区别：
#   v30 改的是"框的粒度"（ClassBoxScale 增强）
#   v31 改的是"数据量"（扩充 +15%）
#
# 对照：v25（1264 图训练）@1024 test macro = 0.6355
# ------------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v25_coco1280.py']

load_from = 'work_dirs/dino_fabric_v25_coco1280/epoch_23.pth'

data_root = 'data/fabric_coco_official'

train_dataloader = dict(
    dataset=dict(
        ann_file='annotations/instances_train_v31.json',
        data_prefix=dict(img='train_plusval/'),
    ),
)

val_dataloader = dict(
    dataset=dict(
        ann_file='annotations/instances_val_v31.json',
        data_prefix=dict(img='train_plusval/'),
    ),
)
val_evaluator = dict(ann_file=data_root + '/annotations/instances_val_v31.json')

max_epochs = 12
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=12, by_epoch=True,
         milestones=[8], gamma=0.1),
]

# ⚠️ mmdet 3.x 的轮数由 train_cfg 控制，顶层 max_epochs 只是未被引用的变量
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=12, val_interval=1)

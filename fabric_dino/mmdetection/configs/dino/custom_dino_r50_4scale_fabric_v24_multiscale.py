# -------------------------------------------------------------
# v24_multiscale = v23_highres + 放宽尺度抖动（1024~1600）
#
# 动机（v23 vs v20 逐类对比，test）：
#   v23(1280) 小目标全涨：bd .093→.209、heidian .357→.424、lj .453→.528、
#                          cy .689→.783、HD .624→.681
#   但大目标略降：zmty .430→.344、jiaodai .974→.921、bj .817→.779、zyc .895→.858
#   → 单一尺度无法兼顾，用更宽的尺度抖动让模型对大/小目标都鲁棒，
#     测试时再配合多尺度 TTA 融合。
#
# 尺度范围 1024~1600（原图 2048，缩放比 0.5~0.78）。
# 从 v23 的 best（ep10）继续微调，12 epoch。
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v23_highres.py']

TRAIN_PIPE = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomChoiceResize',
         scales=[(1024, 1333), (1280, 1333), (1472, 1333), (1600, 1333)],
         keep_ratio=True),
    dict(type='PackDetInputs'),
]

TEST_PIPE = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(1280, 1333), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]

train_dataloader = dict(batch_size=1, num_workers=4, dataset=dict(pipeline=TRAIN_PIPE))
val_dataloader = dict(batch_size=1, num_workers=4, dataset=dict(pipeline=TEST_PIPE))
test_dataloader = dict(batch_size=1, num_workers=4, dataset=dict(pipeline=TEST_PIPE))

max_epochs = 12
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[8], gamma=0.1)
]

# 注意：mmengine 的 best_coco_* 文件会被新 best 覆盖删除，必须引用固定名 epoch_N.pth
load_from = 'work_dirs/dino_fabric_v23_highres/epoch_12.pth'

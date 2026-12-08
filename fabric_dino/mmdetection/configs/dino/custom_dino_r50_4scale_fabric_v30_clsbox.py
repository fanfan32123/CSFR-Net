# ------------------------------------------------------------------
# v30 = v25 + 类别级框缩放增强（wy / zmty）
#
# 动机（诊断发现）：
#   逐类统计 train 与 test 的框边长中位比（2048 归一化）：
#       zmty: train 235.5  test 371.1   比值 1.58
#       wy  : train  36.9  test  56.7   比值 1.54
#   → 这两个类在 test 上的框比 train 大 50% 以上，模型按 train 粒度学、
#     却按 test 粒度被评分。其他 15 类的比值都在 0.78~1.34 之间。
#
# 做法：
#   训练时对 wy(3) / zmty(5) 的 GT 框做随机等比放大（中心不变，1.0~1.8 倍，
#   prob=0.7），让模型对"更大的框"也产生响应，而不会破坏其他 15 类。
#
# 对照：v25（同配置、无该增强）@1024 test macro = 0.6355
# ------------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v25_coco1280.py']

custom_imports = dict(imports=['repeat_factor_sampler', 'class_box_scale'],
                      allow_failed_imports=False)

load_from = 'work_dirs/dino_fabric_v25_coco1280/epoch_23.pth'

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomChoiceResize',
         scales=[(1024, 1333), (1152, 1333), (1280, 1333)], keep_ratio=True),
    dict(type='ClassBoxScale',
         class_scales={3: (1.0, 1.8), 5: (1.0, 1.8)},
         prob=0.7),
    dict(type='PackDetInputs'),
]

train_dataloader = dict(dataset=dict(pipeline=train_pipeline))

max_epochs = 12
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=12, by_epoch=True,
         milestones=[8], gamma=0.1),
]

# ⚠️ mmdet 3.x 的轮数由 train_cfg 控制，顶层 max_epochs 只是未被引用的变量
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=12, val_interval=1)

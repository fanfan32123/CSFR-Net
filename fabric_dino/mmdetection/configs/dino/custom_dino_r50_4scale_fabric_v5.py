# -------------------------------------------------------------
# DINO-R50-4scale — v5 = baseline + 提高输入分辨率（框架层 Pilot ①）
#
# 目标：把 P@0.5 精确率从 ~0.65 拉向 0.95。
# 动机：原训练短边 512~640，2048 原图上 bd/heidian 等小缺陷缩到 ~5~10px
#       基本消失（mAP 仅 0.05），且低分辨率下织物纹理噪声易被误检为缺陷，
#       拉低精确率。提高分辨率既救小目标召回，也让模型更易区分真缺陷与纹理。
#
# 与 baseline 的唯一差异：train/test 的 resize 尺度整体上移（短边 ~640 → ~768）。
# 其余完全沿用 baseline（repeat_thr=0.01, with_cp, batch=1, max_epochs=24），
# 以便干净隔离“分辨率”这一变量。无 copy-paste / 无 mask（用户已否定数据增强方向）。
#
# 用法（在 fabric_dino/ 下）:
#   PYTHONPATH=D:/dino/fabric_dino python mmdetection/tools/train.py \
#     mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v5.py \
#     --work-dir work_dirs/dino_fabric_v5
# -------------------------------------------------------------
_base_ = ['dino-4scale_r50_8xb2-12e_coco.py']

# ---- 17 类检测头 ----
model = dict(
    bbox_head=dict(num_classes=17),
    backbone=dict(with_cp=True),   # 梯度检查点，8GB 显存必备
)

# ---- 数据集 ----
dataset_type = 'CocoDataset'
data_root = 'D:/dino/fabric_dino/data/fabric_coco'
classes = (
    'lj', 'bd', 'heidian', 'wy', 'zyc', 'zmty', 'cq', 'zj', 'bj',
    'jt', 'yy', 'bmss', 'zy', 'pd', 'HD', 'cy', 'jiaodai',
)

# 8GB 显存：v5 把短边上移 ~640 → ~768（平均），长边仍 cap 1333。
# 相对 baseline 的 (512,576,640)，这里 (704,768,832)，保持 64 步进、整体 +192。
# 空间像素约 ×1.44（vs 基线均值），显存预计 ~3.5~3.8GB，with_cp 下安全。
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoiceResize',
        scales=[(704, 1333), (768, 1333), (832, 1333)],
        keep_ratio=True,
    ),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(800, 1333), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]

# ---- 训练集（少样本过采样，与 baseline 一致）----
train_dataloader = dict(
    batch_size=1,            # 8GB 显存上限
    num_workers=4,
    persistent_workers=True,
    sampler=dict(
        type='ClassAwareSampler',
        num_sample_class=-1,
        skip_type='PrefixDataset',
        repeat_thr=0.01,
    ),
    dataset=dict(
        metainfo=dict(classes=classes),
        data_root=data_root,
        ann_file='annotations/instances_train.json',
        data_prefix=dict(img='train/'),
        pipeline=train_pipeline,
    ),
)

# ---- 验证 / 测试集 ----
val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        metainfo=dict(classes=classes),
        data_root=data_root,
        ann_file='annotations/instances_val.json',
        data_prefix=dict(img='val/'),
        pipeline=test_pipeline,
    ),
)
test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        metainfo=dict(classes=classes),
        data_root=data_root,
        ann_file='annotations/instances_val.json',
        data_prefix=dict(img='val/'),
        pipeline=test_pipeline,
    ),
)

# ---- 评估器 ----
val_evaluator = dict(type='CocoMetric', ann_file=data_root + '/annotations/instances_val.json')
test_evaluator = dict(type='CocoMetric', ann_file=data_root + '/annotations/instances_val.json')

# ---- 预训练权重（COCO DINO，与 baseline 同源，隔离分辨率变量）----
load_from = 'checkpoints/dino_r50_4scale_12e_coco.pth'

# ---- 训练计划（与 baseline 一致，便于对比）----
max_epochs = 24
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[max_epochs - 4], gamma=0.1)
]

# batch=1 时锁定 LR，避免 auto_scale_lr 把 LR 放大 16 倍
auto_scale_lr = dict(base_batch_size=1)

default_scope = 'mmdet'

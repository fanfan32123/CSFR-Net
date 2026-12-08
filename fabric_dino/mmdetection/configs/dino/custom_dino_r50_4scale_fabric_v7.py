# -------------------------------------------------------------
# DINO-R50-4scale — v7 = v5(高分辨率768) + 续训 + cosine 退火（框架层 Pilot ④）
#
# 目标：回答"增加训练轮数 + 改 cosine 调度，P@0.5 还能否提高"。
# 动机：v5 用 MultiStepLR(milestones=[20])，LR 在 ep20 被硬砍 0.1× 后曲线趋于平台
#       （最佳 ep23/24）。怀疑 LR 过早崩溃导致欠训练。改为 cosine 退火跨整个训练，
#       让 LR 平滑下降且不硬砍，并拉长到 36ep，看是否继续涨点。
#
# 与 v5 的唯一差异：训练计划（max_epochs 24->36，调度 MultiStepLR -> CosineAnnealingLR）。
# 其余完全沿用 v5（分辨率768 / repeat_thr=0.01 / with_cp / batch=1 / COCO 预训练）。
#
# 设计选择：从 COCO 预训练【重新训练】36ep（非 resume v5）。
#   理由：mmengine resume 会加载原调度器状态，v5 是 MultiStepLR，切换到 CosineAnnealingLR
#   会导致调度器 state_dict 不匹配；且重新训练是与 v5(24ep MultiStepLR) 等初始条件的干净 A/B。
#   代价：~6.6h 后台，可接受。
#   若重训确认 cosine 有效、想进一步省时，后续可再对最佳权重做 resume 续训。
#
# 用法（在 fabric_dino/ 下）:
#   PYTHONPATH=D:/dino/fabric_dino python mmdetection/tools/train.py \
#     mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v7.py \
#     --work-dir work_dirs/dino_fabric_v7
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

# 与 v5 完全一致的高分辨率 pipeline（短边 ~768）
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

# ---- 训练集（少样本过采样，与 baseline/v5 一致）----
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

# ---- 预训练权重（COCO DINO，与 v5 同源，隔离调度变量）----
load_from = 'checkpoints/dino_r50_4scale_12e_coco.pth'

# ---- 训练计划：max_epochs 24->36，调度 MultiStepLR -> CosineAnnealingLR ----
max_epochs = 36
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    # 标准 cosine：LR 从 base_lr 平滑降到 eta_min，跨整个 36ep，不硬砍。
    # base_lr 来自 base 的 AdamW lr=1e-4（backbone lr_mult=0.1 -> 1e-5）。
    dict(
        type='CosineAnnealingLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        T_max=max_epochs,
        eta_min=1e-6,
    )
]

# batch=1 时锁定 LR，避免 auto_scale_lr 把 LR 放大 16 倍
auto_scale_lr = dict(base_batch_size=1)

default_scope = 'mmdet'

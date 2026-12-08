# -------------------------------------------------------------
# DINO-R50 — v9 = v5(高分辨率768) + P2 高分辨率特征层（5-scale）
#
# 动机：当前最优 v5(768)+msrot TTA 的 P@0.5=0.6702，瓶颈在 bd/heidian 等
#       小目标召回（短边768下它们缩到 ~5~10px，4-scale 最低层是 P3=stride8，
#       小目标特征被严重下采样）。加 P2(stride4) 让 neck 多输出一层 2x 更高
#       分辨率特征，直接喂给 deformable encoder/decoder，专治小目标。
#
# 与 v5 的唯一差异：neck/backbone/transformer 由 4-scale 升级为 5-scale（加 P2）。
#   - backbone.out_indices (1,2,3) -> (0,1,2,3)：多输出 layer1(stride4)=P2
#     （frozen_stages=1 保持不变，layer1 冻结但输出作为 P2）
#   - neck.in_channels [512,1024,2048] -> [256,512,1024,2048]，num_outs 4->5
#     （P2,P3,P4,P5,P6，strides 4/8/16/32/64）
#   - model.num_feature_levels 4->5
#   - encoder.self_attn_cfg.num_levels 4->5
#   - decoder.cross_attn_cfg.num_levels 4->5
# 其余完全沿用 v5（分辨率768/with_cp/ClassAwareSampler/24ep MultiStepLR/COCO预训练），
# 以便干净隔离“P2”这一变量。
#
# 注意：load_from 是 4-scale COCO 预训练，neck/level相关权重会因 shape 不匹配被
#       跳过（strict=False），backbone + positional_encoding 正常加载；neck 与
#       deformable 注意力层级相关层重新初始化，可接受。
#
# 用法（在 fabric_dino/ 下）:
#   PYTHONPATH=D:/dino/fabric_dino python mmdetection/tools/train.py \
#     mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v9.py \
#     --work-dir work_dirs/dino_fabric_v9
# -------------------------------------------------------------
_base_ = ['dino-4scale_r50_8xb2-12e_coco.py']

num_levels = 5

# ---- 17 类检测头（仅改类别数，其余沿用 base）----
model = dict(
    num_feature_levels=num_levels,
    bbox_head=dict(num_classes=17),
    backbone=dict(
        with_cp=True,                  # 梯度检查点，8GB 显存必备
        out_indices=(0, 1, 2, 3),      # 加 P2：多输出 layer1(stride4)
    ),
    # 5-scale neck：in_channels 含 layer1 的 256，num_outs=5 -> P2..P6
    neck=dict(
        in_channels=[256, 512, 1024, 2048],
        num_outs=num_levels,
    ),
    # deformable 注意力层级同步为 5
    encoder=dict(layer_cfg=dict(self_attn_cfg=dict(num_levels=num_levels))),
    decoder=dict(layer_cfg=dict(cross_attn_cfg=dict(num_levels=num_levels))),
)

# ---- 数据集 ----
dataset_type = 'CocoDataset'
data_root = 'D:/dino/fabric_dino/data/fabric_coco'
classes = (
    'lj', 'bd', 'heidian', 'wy', 'zyc', 'zmty', 'cq', 'zj', 'bj',
    'jt', 'yy', 'bmss', 'zy', 'pd', 'HD', 'cy', 'jiaodai',
)

# 分辨率下调：P2(stride4) 让 encoder 特征点约翻4倍，768 下峰值 7.98GB 逼近 8GB 上限不安全。
# 降到短边 ~640（576/640/704）仍保留 stride4 小目标特征，且显存安全（探针≈5.5~6.7GB）。
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoiceResize',
        scales=[(576, 1333), (640, 1333), (704, 1333)],
        keep_ratio=True,
    ),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(704, 1333), keep_ratio=True),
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

# ---- 预训练权重（COCO DINO 4-scale，neck/level 相关层会因 shape 不匹配跳过）----
load_from = 'checkpoints/dino_r50_4scale_12e_coco.pth'

# ---- 训练计划（与 v5 一致，便于对比）----
max_epochs = 24
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[max_epochs - 4], gamma=0.1)
]

# batch=1 时锁定 LR，避免 auto_scale_lr 把 LR 放大 16 倍
auto_scale_lr = dict(base_batch_size=1)

default_scope = 'mmdet'

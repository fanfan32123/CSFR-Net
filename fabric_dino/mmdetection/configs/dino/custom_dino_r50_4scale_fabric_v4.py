# -------------------------------------------------------------
# v4 = baseline(scale=640, repeat_thr=0.01) + Copy-Paste(MASK) 增强
# mask 由 SAM(vit_b) 以 bbox 为 prompt 生成（见 _gen_masks.py），
# 粘贴时只贴合物体像素（mask=True），比 v3 的 bbox 矩形块更真实。
# 评估侧沿用 flip-TTA（与 baseline+TTA / v3 行公平对比）。
# -------------------------------------------------------------
_base_ = ['dino-4scale_r50_8xb2-12e_coco.py']

# 注册自定义 transform（模块在 fabric_dino/ 根目录，cwd 可导入）
custom_imports = dict(imports=['copy_paste_mask'], allow_failed_imports=False)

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

# 8GB 显存：短边 <=640
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoiceResize',
        scales=[(512, 1333), (576, 1333), (640, 1333)],
        keep_ratio=True,
    ),
    # ---- Copy-Paste(MASK) 增强（偏向 bd/heidian 与小目标）----
    dict(
        type='CopyPasteMask',
        ann_file=data_root + '/annotations/instances_train.json',
        mask_file=data_root + '/annotations/masks_train_rle.json',
        data_root=data_root,
        img_subdir='train/',
        classes=classes,
        max_crops=4000,
        paste_prob=0.5,
        min_paste=1,
        max_paste=4,
        scale_range=(0.7, 1.3),
        ioa_thr=0.3,
        bias_classes=('bd', 'heidian'),
        bias_class_mult=6.0,
        bias_small_mult=2.0,
        small_area_thr=0.0025,
        jitter_brightness=0.15,
        max_crop_side=192,
        max_paste_side_ratio=0.4,
        feather=0.0,
    ),
    dict(type='PackDetInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(640, 1333), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]

# ---- 训练集（含少样本过采样）----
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

# ---- 预训练权重（COCO DINO）----
load_from = 'checkpoints/dino_r50_4scale_12e_coco.pth'

# ---- 训练计划（小数据集微调）----
max_epochs = 24
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[max_epochs - 4], gamma=0.1)
]

# batch=1 时锁定 LR，避免 auto_scale_lr 把 LR 放大 16 倍
auto_scale_lr = dict(base_batch_size=1)

default_scope = 'mmdet'

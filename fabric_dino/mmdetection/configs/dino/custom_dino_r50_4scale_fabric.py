# -------------------------------------------------------------
# DINO-R50-4scale fine-tuned on the 17-class fabric-defect dataset
# 已按 8GB 显存调优 + 少样本类别过采样（ClassAwareSampler）
#
# 用法（在 fabric_dino/ 下）:
#   把本文件放到 mmdetection/configs/dino/ 后执行：
#   python mmdetection/tools/train.py mmdetection/configs/dino/custom_dino_r50_4scale_fabric.py --work-dir work_dirs/dino_fabric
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

# 8GB 显存：短边 <=640，去掉原 DINO 的 400x4200 大分支
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoiceResize',
        scales=[(512, 1333), (576, 1333), (640, 1333)],
        keep_ratio=True,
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
    # ClassAwareSampler 按类别频率计算 repeat factor，稀有类被重复采样。
    # repeat_thr 越小只对“极稀有”类过采样；越大过采样范围越广。
    # 0.01：yy(约占0.7%)会被重复，bmss(10%)不受影响。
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
# 若 checkpoints/dino_r50_4scale_12e_coco.pth 存在则加载（backbone+neck+encoder+decoder 初始化，
# 分类层因 17≠80 会自动忽略并随机初始化）；不存在则置 None，由 backbone 的
# init_cfg=torchvision://resnet50 初始化（需联网下载 ResNet50 权重）。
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

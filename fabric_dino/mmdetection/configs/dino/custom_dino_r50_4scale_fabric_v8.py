# -------------------------------------------------------------
# DINO-R50-4scale — v8 = v5(高分辨率768) + 进一步提高输入分辨率
#
# 目标：把 P@0.5 从 v5 的 0.665(flip-TTA) / 0.670(msrot) 拉向 0.95。
# 动机：瓶颈是小目标(bd/heidian)。v5 把短边从 ~640 提到 ~768 已显著涨点；
#       继续上移短边，让小缺陷在原图上占更多像素，直接救召回、也利于区分真缺陷与纹理。
#
# 与 v5 的唯一差异：train/test 的 resize 尺度整体上移（短边 ~768 → ~960）。
# 其余完全沿用 v5（repeat_thr=0.01, with_cp, batch=1, 24ep, MultiStep[20], COCO预训练），
# 以便干净隔离“分辨率”这一变量。无 copy-paste / 无 mask（用户已否定数据增强方向）。
#
# ⚠️ 8GB 显存风险：短边 768→~960 像素数约 ×1.56（正方形图），transformer encoder
#   的 multi-scale deformable attention 成本 ∝ 像素数。with_cp 已开缓解 backbone，
#   但先跑 _probe_vram_v8.py 探针确认峰值 < 7GB 再全量训练。若 OOM 则下调到 (832,896,960)。
#
# 用法（在 fabric_dino/ 下）:
#   PYTHONPATH=D:/dino/fabric_dino python mmdetection/tools/train.py \
#     mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v8.py \
#     --work-dir work_dirs/dino_fabric_v8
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

# 8GB 显存：v8 把短边从 v5 的 (704,768,832) 上移到 (896,960,1024)，整体 +192、均值 ~960。
# 长边仍 cap 1333（2048 正方形图在短边 1024 时仍是 1024×1024 < 1333，无需放宽长边）。
# 像素数约 ×1.56（vs v5 均值），显存预计 5.5~7.5GB，with_cp 下需探针确认。
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoiceResize',
        scales=[(896, 1333), (960, 1333), (1024, 1333)],
        keep_ratio=True,
    ),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(1024, 1333), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]

# ---- 训练集（少样本过采样，与 v5 一致）----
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

# ---- 预训练权重（COCO DINO，与 v5 同源，隔离分辨率变量）----
load_from = 'checkpoints/dino_r50_4scale_12e_coco.pth'

# ---- 训练计划（与 v5 一致，便于对比；v7 已证 cosine 无增益，故保留 MultiStep）----
max_epochs = 24
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[max_epochs - 4], gamma=0.1)
]

# batch=1 时锁定 LR，避免 auto_scale_lr 把 LR 放大 16 倍
auto_scale_lr = dict(base_batch_size=1)

default_scope = 'mmdet'

# -------------------------------------------------------------
# DINO-R50-4scale — v6 = v5(高分辨率) + 损失升级（框架层 Pilot ③）
#
# 目标：把 P@0.5 精确率从 ~0.665(v5) 拉向 0.95。
# 用户优先级：先做损失升级，等最佳精度出来再考虑增加训练轮数。
#
# 两处损失改动（相对 v5，均纯配置、无需改代码）：
#   1) 分类 loss_cls: FocalLoss -> QualityFocalLoss(QFL)
#      DINO head 原生支持 QFL（detr_head.py:295 / dino_head.py:253 均有
#      isinstance(self.loss_cls, QualityFocalLoss) 分支）：对正样本自动计算
#      匹配预测框与 GT 的 IoU 作为软标签，使分类分数与定位质量对齐 ->
#      在固定 score_thr 下更少误检 -> 直接抬 P@0.5。
#   2) 回归 loss_iou: GIoU -> CIoU
#      本机 mmdet 无 WIoU（用户原提议），CIoU 是现成且更优的 GIoU 替代，
#      对小目标/重叠框定位更友好。
#
# 其余完全沿用 v5（高分辨率短边768 / repeat_thr=0.01 / with_cp / batch=1 / 24ep /
# COCO 预训练 / MultiStepLR milestones=[20]）。
#
# 用法（在 fabric_dino/ 下）:
#   PYTHONPATH=D:/dino/fabric_dino python mmdetection/tools/train.py \
#     mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v6.py \
#     --work-dir work_dirs/dino_fabric_v6
# -------------------------------------------------------------
_base_ = ['dino-4scale_r50_8xb2-12e_coco.py']

# ---- 17 类检测头 + 损失升级 ----
model = dict(
    bbox_head=dict(
        num_classes=17,
        # 分类：FocalLoss -> QualityFocalLoss（IoU 感知软标签，原生支持）
        # 用 _delete_=True 整体替换 base 的 FocalLoss，避免 gamma/alpha 残留在 QFL 上
        loss_cls=dict(
            _delete_=True,
            type='QualityFocalLoss',
            use_sigmoid=True,
            beta=2.0,
            loss_weight=1.0),
        # 回归 IoU：GIoU -> CIoU（WIoU 本机 mmdet 不可用，CIoU 替代）
        loss_iou=dict(_delete_=True, type='CIoULoss', loss_weight=2.0),
        # loss_bbox(L1,5.0) 沿用 base，不覆盖
    ),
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

# ---- 预训练权重（与 v5 同源 COCO DINO，隔离损失变量）----
load_from = 'checkpoints/dino_r50_4scale_12e_coco.pth'

# ---- 训练计划（与 v5 一致，便于对比）----
max_epochs = 24
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[max_epochs - 4], gamma=0.1)
]

# batch=1 时锁定 LR
auto_scale_lr = dict(base_batch_size=1)

default_scope = 'mmdet'

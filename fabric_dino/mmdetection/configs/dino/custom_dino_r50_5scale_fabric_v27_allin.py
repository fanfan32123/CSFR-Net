# -------------------------------------------------------------
# v27 = 全叠加（训练侧）：5scale backbone + Copy-Paste 增强 + @1024 最优尺度
#
# 三个叠加项：
#   1) 更强 backbone  → 4scale(最细 stride-8) 改为 5scale(加 stride-4 层)
#      依据：bd 11.4px 在 @1024 输入下约 5.7px，落在 stride-8 层上只剩 0.7 格；
#            stride-4 层能给它 1.4 个采样点。
#      权重：checkpoints/dino_r50_4scale_12e_coco_5scale.pth（团队已有的扩展权重）
#   2) 小目标增强     → data/fabric_coco_paste
#      1264 图/2585 框 → 2212 图/4447 框（+72%），粘贴了 1862 个小目标实例。
#      只用 Copy-Paste 不用 Mosaic：Mosaic 会把目标再缩小 2 倍，方向相反。
#   3) 最优尺度       → 训练/测试都用 1024 附近
#      依据：实测 v25 的测试尺度曲线 896:0.599 / 1024:0.635 / 1280:0.614 / 2048:0.492
#
# 注意：5scale 与 4scale 的 level_embed 层数不同，不能从 v25(4scale) 微调，
#       必须从 5scale COCO 权重完整训练。
#
# 时间预估：2212 图 / bs2 = 1106 it/ep × 16ep ≈ 1.8万 it × ~0.6s ≈ 3 小时
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v23_highres.py']

model = dict(
    num_feature_levels=5,
    backbone=dict(out_indices=(0, 1, 2, 3)),
    neck=dict(in_channels=[256, 512, 1024, 2048], num_outs=5),
    encoder=dict(
        layer_cfg=dict(
            self_attn_cfg=dict(embed_dims=256, num_levels=5, dropout=0.0))),
    decoder=dict(
        layer_cfg=dict(
            cross_attn_cfg=dict(embed_dims=256, num_levels=5, dropout=0.0))),
)

data_root = 'data/fabric_coco_paste'

TRAIN_PIPE = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomChoiceResize',
         scales=[(960, 1280), (1024, 1280), (1088, 1280)],
         keep_ratio=True),
    dict(type='PackDetInputs'),
]

TEST_PIPE = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(1024, 1280), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]

train_dataloader = dict(
    batch_size=2, num_workers=4, persistent_workers=True,
    dataset=dict(data_root=data_root, pipeline=TRAIN_PIPE))
val_dataloader = dict(
    batch_size=1, num_workers=4,
    dataset=dict(data_root=data_root, pipeline=TEST_PIPE))
test_dataloader = dict(
    batch_size=1, num_workers=4,
    dataset=dict(data_root=data_root, pipeline=TEST_PIPE))

val_evaluator = dict(ann_file=data_root + '/annotations/instances_val.json')
test_evaluator = dict(ann_file=data_root + '/annotations/instances_test.json')

# AMP：5scale 的 encoder token 数约为 4scale 的 1.7 倍，fp32+bs2 吃到 27.5G，
# 逼近 32G 上限（实测已 OOM 一次）。混合精度把显存压到 ~17G 并提速。
optim_wrapper = dict(type='AmpOptimWrapper', loss_scale='dynamic')

max_epochs = 16
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[11], gamma=0.1)
]

load_from = 'checkpoints/dino_r50_4scale_12e_coco_5scale.pth'

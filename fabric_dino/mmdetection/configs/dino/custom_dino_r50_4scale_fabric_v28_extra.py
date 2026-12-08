# -------------------------------------------------------------
# v28 = v25 + 自标注 bd 增量数据（官方 train 已合并 163 张 / 251 框）
#
# 动机：bd 是 macro 的最大短板（AP50 0.093~0.209），根因之一是样本量
#   —— 官方 train 里 bd 只有 58 张图 / 255 框。
#   用户提供了自标注的「白点」数据集，剔除与官方 train/val/test 重叠的图后
#   净增 163 张 / 251 框，使 bd 训练框数翻倍到 506。
#
# 数据：data/fabric_coco_official/annotations/instances_train.json
#   （原版已备份为 instances_train_orig.json；新增图片已复制进 train/ 目录）
#   注意：新增图只标了 bd，其他类的缺陷未标 —— 这会给其他类引入少量背景噪声。
#
# 从 v25（当前最强单模型 0.635）微调，尺度沿用 @1024 最优配置。
# 12 epoch，milestones[8]，其余超参与 v25 一致，保证可控对比。
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v23_highres.py']

# v23_highres 的 test 尺度是 1280，改回实测最优的 1024
TEST_PIPE = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(1024, 1280), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]
val_dataloader = dict(batch_size=1, num_workers=4, dataset=dict(pipeline=TEST_PIPE))
test_dataloader = dict(batch_size=1, num_workers=4, dataset=dict(pipeline=TEST_PIPE))

max_epochs = 12
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[8], gamma=0.1)
]

load_from = 'work_dirs/dino_fabric_v25_coco1280/epoch_23.pth'

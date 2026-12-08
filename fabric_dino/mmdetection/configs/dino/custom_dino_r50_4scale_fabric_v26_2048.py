# -------------------------------------------------------------
# v26_2048 = 原图分辨率训练（1600 / 1792 / 2048）
#
# 动机：这是最后一个没试过的大杠杆。
#   原图 2048²，各方案下 bd(11.4px) 进入网络的尺寸：
#     v20 @832  → 4.6px   mAP50 0.590
#     v23 @1280 → 7.1px   mAP50 0.607
#     v25 @1024 → 5.7px   mAP50 0.635（测试最优尺度反而最小）
#     v26 @2048 → 11.4px  ← 原图像素，理论上小目标信息最完整
#
# 从 v25（当前最强单模型，COCO 冷启动 24ep @1280）继续微调。
# 尺度抖动 1600/1792/2048，避免只适应单一尺度。
#
# 显存预估：@1280 用 10.2G，2048² 面积是 1280² 的 2.56 倍 → 约 26G
#   （backbone with_cp=True 已开）。32G 卡可跑，但有 OOM 风险，
#   若 OOM 则降为 1536/1664/1792。
#
# 时间预估：@1280 是 0.24 s/it、12ep≈1h；2048 约 2.56 倍 → ~2.6h
#
# 用法（fabric_dino/ 下）：
#   CUDA_VISIBLE_DEVICES=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONPATH=$PWD \
#   python _train_safe.py mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v26_2048.py \
#     --work-dir work_dirs/dino_fabric_v26_2048
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v23_highres.py']

TRAIN_PIPE = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomChoiceResize',
         scales=[(1600, 2048), (1792, 2048), (2048, 2048)],
         keep_ratio=True),
    dict(type='PackDetInputs'),
]

TEST_PIPE = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(2048, 2048), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]

train_dataloader = dict(batch_size=1, num_workers=4, dataset=dict(pipeline=TRAIN_PIPE))
val_dataloader = dict(batch_size=1, num_workers=4, dataset=dict(pipeline=TEST_PIPE))
test_dataloader = dict(batch_size=1, num_workers=4, dataset=dict(pipeline=TEST_PIPE))

max_epochs = 12
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[8], gamma=0.1)
]

# 用固定名 epoch_N.pth，避免 best_coco_* 被新 best 覆盖删除
load_from = 'work_dirs/dino_fabric_v25_coco1280/epoch_23.pth'

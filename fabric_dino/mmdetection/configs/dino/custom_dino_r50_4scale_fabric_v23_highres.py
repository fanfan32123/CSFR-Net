# -------------------------------------------------------------
# v23_highres = v20_official + 高分辨率训练
#
# 动机（来自逐类诊断，test 集）：
#   DINO v20 的 macro mAP50 = 0.590，7 个类 < 0.5，其中
#     bd      11.4px  AP50 0.093  定位召回仅 0.351  ← 真的看不见
#     wy      56.7px  AP50 0.144
#     heidian 12.0px  AP50 0.357  定位召回 0.700 但置信度上不去
#   原图 2048²，v20 训练尺度 704/768/832（缩放比 0.41），
#   bd 进入网络只剩 4.6px —— 像素级信息不足。
#
# 本配置：训练尺度提到 1024/1152/1280（缩放比 0.625）
#   bd 4.6px -> 7.1px（1.54 倍），heidian 4.9px -> 7.5px
#   测试尺度同步提到 1280，保证训练/推理同分布。
#
# 从 v20 的 ep21 权重继续微调（尺度域适应），不从头训。
# 12 epoch 微调，其余超参与 v20 完全一致，保证可控对比。
#
# 用法（fabric_dino/ 下）：
#   CUDA_VISIBLE_DEVICES=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONPATH=$PWD \
#   python _train_safe.py mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v23_highres.py \
#     --work-dir work_dirs/dino_fabric_v23_highres
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v20_official.py']

TRAIN_PIPE = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomChoiceResize',
         scales=[(1024, 1333), (1152, 1333), (1280, 1333)],
         keep_ratio=True),
    dict(type='PackDetInputs'),
]

TEST_PIPE = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(1280, 1333), keep_ratio=True),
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

load_from = 'work_dirs/dino_fabric_v20_official/best_coco_bbox_mAP_50_epoch_21.pth'

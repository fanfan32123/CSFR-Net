# -------------------------------------------------------------
# v21_tile_official = 官方原始数据集 + 切块训练
#
# 动机：v20（官方整图）mAP_s 已经 0.130，但 bd/wy 仍是黑洞（0.070 / 0.132）。
#   v19 在（较差的）增强数据上证明过：切块能把 mAP_s 翻倍（0.052 → 0.101），
#   代价是整体 mAP 略降。现在换到更好的官方数据上再试一次，
#   看能否把 mAP_s 从 0.130 再往上推，同时靠官方数据把 v19 的整体掉点补回来。
#
# 数据：scripts/make_tile_dataset.py 1200 800 data/fabric_coco_official data/fabric_coco_v21_tile
#   train 1264 -> 5056 块 / val 270 -> 1080 / test 273 -> 1092
#   1200×1200 块、位置固定在 0 与 H-T（重叠 352px），缩到 800 存 JPG。
#   缺陷像素 4.0px -> 6.7px（1.7×）。
#
# 训练量对齐 v20：v20 是 1264 it/epoch × 24ep = 30336 it（bs=1）
#   这里 bs=2 → 2528 it/epoch × 12ep = 30336 it，iter 数一致。
#
# 初始化：从 v20 官方数据最佳权重（ep21）继续微调，而不是从 COCO 重训。
#
# 用法（fabric_dino/ 下）：
#   CUDA_VISIBLE_DEVICES=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONPATH=$PWD \
#   python _train_safe.py mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v21_tile_official.py \
#     --work-dir work_dirs/dino_fabric_v21_tile_official
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v20_official.py']

data_root = 'data/fabric_coco_v21_tile'

train_dataloader = dict(
    batch_size=2,
    num_workers=8,
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_train.json',
                 data_prefix=dict(img='train/')))
val_dataloader = dict(
    batch_size=2,
    num_workers=8,
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_val.json',
                 data_prefix=dict(img='val/')))
test_dataloader = dict(
    batch_size=2,
    num_workers=8,
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_test.json',
                 data_prefix=dict(img='test/')))

val_evaluator = dict(ann_file=data_root + '/annotations/instances_val.json')
test_evaluator = dict(ann_file=data_root + '/annotations/instances_test.json')

load_from = 'work_dirs/dino_fabric_v20_official/best_coco_bbox_mAP_50_epoch_21.pth'

max_epochs = 12
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[max_epochs - 4], gamma=0.1)
]

auto_scale_lr = dict(base_batch_size=2)

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1,
                    save_best='coco/bbox_mAP_50', rule='greater',
                    max_keep_ckpts=3, save_last=True))

default_scope = 'mmdet'

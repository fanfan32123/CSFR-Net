# -------------------------------------------------------------
# v19_tile = v18 训练方法 + 切块训练数据（B 方案）
#
# 为什么切块：
#   原方案是整张 2024 图缩到 800（系数 0.395），10px 的 bd/heidian 在输入上
#   只剩 4px，模型根本学不到。改成切 1200×1200 的块再缩到 800（系数 0.667），
#   同一个缺陷变成 6.7px，约 1.7 倍像素。
#   已证伪的两条捷径（不要重复踩）：
#     - 只把 test 分辨率提到 1280：mAP50 0.582 -> 0.477（域外尺度，越清晰越差）
#     - test 时切片但训练不切：检出率 0.565 -> 0.197（缺陷被放大成 ~12px，同样域外）
#   所以训练必须用同一套切块流程，分布才一致。
#
# 数据：scripts/make_tile_dataset.py 生成 data/fabric_coco_v19_tile
#   train 2510 -> 10040 块 / val 271 -> 1084 / test 272 -> 1088
#
# 训练量对齐 v18：v18 是 2510 it/epoch × 24ep = 60240 it（bs=1）
#   这里 bs=2 → 5020 it/epoch × 12ep = 60240 it，iter 数相同，单轮耗时相近。
#
# 用法（fabric_dino/ 下）：
#   CUDA_VISIBLE_DEVICES=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONPATH=$PWD \
#   python _train_safe.py mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v19_tile.py \
#     --work-dir work_dirs/dino_fabric_v19_tile
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v18_server.py']

data_root = 'data/fabric_coco_v19_tile'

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

# 从 v18 最佳权重继续微调（已有布料特征，收敛快于从 COCO 重训）
load_from = 'work_dirs/dino_fabric_v18_server/best_coco_bbox_mAP_50_epoch_21.pth'

max_epochs = 12
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[max_epochs - 4], gamma=0.1)
]

# bs=2 时按 base_batch_size=2 折算，保持与 v18 相同的每样本 LR
auto_scale_lr = dict(base_batch_size=2)

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1,
                    save_best='coco/bbox_mAP_50', rule='greater',
                    max_keep_ckpts=3, save_last=True))

default_scope = 'mmdet'

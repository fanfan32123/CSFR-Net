# -------------------------------------------------------------
# v20_official = v18 训练方法 + 官方原始数据集（data_official，1807 张）
#
# 数据：scripts/split_official.py 生成 data/fabric_coco_official
#   train 1264 图 / 2585 框 · val 270 / 633 · test 273 / 569
#   分层策略：按每张图的"最稀有类别"分组后 70/15/15 划分，三份不相交，17 类无缺失。
#   图片用软链指向原 bmp（不复制，约 21G）。category_id 为 0-based。
#
# 与 v18 的差别：v18 训的是 data/（2510 张，含增强扩充），这里是官方原始 1807 张，
# 作为干净的 baseline —— 用来回答"扩充数据到底带来多少增益"。
# 因此从 COCO 预训练权重训起（不用 v18 权重，避免把增强数据带进来）。
#
# 用法（fabric_dino/ 下）：
#   CUDA_VISIBLE_DEVICES=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONPATH=$PWD \
#   python _train_safe.py mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v20_official.py \
#     --work-dir work_dirs/dino_fabric_v20_official
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v18_server.py']

data_root = 'data/fabric_coco_official'

train_dataloader = dict(
    batch_size=1,
    num_workers=4,
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_train.json',
                 data_prefix=dict(img='train/')))
val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_val.json',
                 data_prefix=dict(img='val/')))
test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_test.json',
                 data_prefix=dict(img='test/')))

val_evaluator = dict(ann_file=data_root + '/annotations/instances_val.json')
test_evaluator = dict(ann_file=data_root + '/annotations/instances_test.json')

# 官方数据 baseline：从 COCO 预训练权重训起（继承 v18_server 的设置）
load_from = 'checkpoints/dino_r50_4scale_12e_coco.pth'

max_epochs = 24
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[max_epochs - 4], gamma=0.1)
]

auto_scale_lr = dict(base_batch_size=1)

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1,
                    save_best='coco/bbox_mAP_50', rule='greater',
                    max_keep_ckpts=3, save_last=True))

default_scope = 'mmdet'

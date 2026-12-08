# -------------------------------------------------------------
# v22_fewshot = 小样本学习实验（赛题评分第 3 项，15 分）
#
# 口径与项目历史（server_package/train_evaluate.py::build_few_shot_subset）一致：
#   K-shot = 每类随机抽 K 张图，取并集，保留图上全部标注。
#
# 两套初始化，都必须报（否则评委有理由质疑）：
#   FS_INIT=coco（学术口径）: 从 COCO 预训练权重、只喂 K-shot 数据训练
#                            → 真实衡量"小样本学习能力"
#   FS_INIT=v20 （赛题口径）: 从 v20 官方数据最佳权重继续微调
#                            → 对应赛题"在仅使用新样本的基础上快速迭代老模型且
#                              保障检测效果"的持续学习能力
#
# 环境变量：
#   FS_K=1|3|5|10      K-shot 档位
#   FS_EPOCHS=N        按约 300 iter 折算（历史版 MAX_ITER=300）
#   FS_INIT=coco|v20   初始化方式
#
# 用法：
#   FS_K=1 FS_EPOCHS=18 FS_INIT=coco CUDA_VISIBLE_DEVICES=1 \
#   TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONPATH=$PWD python _train_safe.py \
#   mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v22_fewshot.py \
#   --work-dir work_dirs/fs_coco_1shot
#
# val/test 沿用官方整份（继承 v20），只把训练集换成 K-shot 子集。
# -------------------------------------------------------------
import os

_base_ = ['custom_dino_r50_4scale_fabric_v20_official.py']

K = int(os.environ.get('FS_K', '1'))
EPOCHS = int(os.environ.get('FS_EPOCHS', '18'))
INIT = os.environ.get('FS_INIT', 'v20')

data_root = 'data/fabric_coco_fs%d' % K

train_dataloader = dict(
    batch_size=1,
    num_workers=2,
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_train.json',
                 data_prefix=dict(img='train/')))

load_from = ('checkpoints/dino_r50_4scale_12e_coco.pth' if INIT == 'coco'
             else 'work_dirs/dino_fabric_v20_official/best_coco_bbox_mAP_50_epoch_21.pth')

max_epochs = EPOCHS
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=max_epochs)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[max(1, int(EPOCHS * 0.8))], gamma=0.1)
]

auto_scale_lr = dict(base_batch_size=1)

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=1, save_last=False))

default_scope = 'mmdet'

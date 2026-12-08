# -------------------------------------------------------------
# v25 = 从 COCO 预训练权重从头训、@1280 尺度、24 epoch
#
# 目的：为集成提供"独立性"最强的第二个模型。
#   现有 v20(832, 微调链) 与 v23(1280, 从 v20 微调) 是同一条微调链上的，
#   相关性高，集成增益有限（实测 +2.5）。本模型从 COCO 冷启动，
#   与两者都不共享微调路径，集成多样性最高。
#
# 与 v23 的唯一区别：load_from 用 COCO 权重、24 epoch（milestones[20]）。
# 其余（尺度 1024/1152/1280、test 1280、bs=1、lr 1e-4）完全一致。
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v23_highres.py']

max_epochs = 24
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[20], gamma=0.1)
]

load_from = 'checkpoints/dino_r50_4scale_12e_coco.pth'

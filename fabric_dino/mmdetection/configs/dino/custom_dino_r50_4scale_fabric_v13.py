# -------------------------------------------------------------
# DINO-R50-4scale — v13 = v2 扩充数据集 + 24ep 完整训练
#
# 动机：v12（同数据但 12ep）val 曲线到最后一轮仍在上升（0.612->0.629 未收敛），
#   12ep 对 8 倍数据明显不足。v13 把 epoch 提到 24（milestones 同步 [8]->[20]），
#   让模型把新数据学透。其余完全沿用 v12（含 dataloader 内存防护）。
#
# 与 v12 的唯一差异：max_epochs 12->24，milestones [8]->[20]。
# 预计时长 ~43h（24ep × 12292图 × ~0.46s + 每epoch验证）。
#
# 用法（在 fabric_dino/ 下）:
#   PYTHONPATH=D:/dino/fabric_dino python _train_safe.py \
#     mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v13.py \
#     --work-dir work_dirs/dino_fabric_v13
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v12.py']

max_epochs = 24
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[max_epochs - 4], gamma=0.1),   # milestones=[20]
]

default_scope = 'mmdet'

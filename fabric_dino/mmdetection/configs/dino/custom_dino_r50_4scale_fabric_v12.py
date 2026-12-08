# -------------------------------------------------------------
# DINO-R50-4scale — v12 = v2 扩充数据集快速验证（R50 底座）
#
# 背景：数据集扩充 v1->v2（train 1535图/3176框 -> 12292图/16382框），
#   新增按17类精确率反比补弱类（HD/zy/zmty/heidian/pd/lj）。
#   本配置 = 当前最优 v5 底座 + 新数据，干净隔离"数据扩充"这一变量。
#
# 与 v5 的差异（仅 3 处，其余完全沿用）：
#   1) 数据量 8 倍 -> epoch 24->12（总 iter 仍为原来 4 倍，够学且省时）。
#      milestones [20]->[8] 同步适配。
#   2) dataloader 内存防护：num_workers 4->2, persistent_workers True->False。
#      （本机 RAM 仅 16.9GB，v9/v11 均因此 MemoryError 崩溃，必须防）。
#   3) work_dir 独立（命令行 --work-dir 指定 dino_fabric_v12）。
#
# 数据路径不变：仍指向 fabric_coco/instances_train.json（该文件已就地扩为12292图）。
# 保持 batch=1（与 v5 一致，变量最少；R50 仅占 3GB 显存，但为稳妥不加大 batch）。
#
# 用法（在 fabric_dino/ 下）:
#   PYTHONPATH=D:/dino/fabric_dino python _train_safe.py \
#     mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v12.py \
#     --work-dir work_dirs/dino_fabric_v12
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v5.py']

# ---- 1) 训练计划：数据 8 倍，epoch 24 -> 12 ----
max_epochs = 12
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[max_epochs - 4], gamma=0.1),   # milestones=[8]
]

# ---- 2) dataloader 内存防护（16.9GB RAM 必做）----
train_dataloader = dict(num_workers=2, persistent_workers=False)
val_dataloader = dict(num_workers=2, persistent_workers=False)
test_dataloader = dict(num_workers=2, persistent_workers=False)

# batch=1 时锁定 LR（沿用 v5，不放大）
auto_scale_lr = dict(base_batch_size=1)

default_scope = 'mmdet'

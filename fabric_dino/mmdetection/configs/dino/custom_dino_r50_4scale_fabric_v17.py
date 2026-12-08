# -------------------------------------------------------------
# DINO-R50-4scale — v17 = v6 数据集(数据打标/数据集 + all) + R50
#
# v6 = D:\数据打标\数据集 (1807张, md5去重1804) 70/15/15 分层划分(seed=42)
#    + D:\数据打标\all (2493张, md5去重2436, 与数据集0重叠已验证) 全入 train。
#   all 的 class_id 已是项目索引(0-16, 缺jt/bmss), BOM 用 utf-8-sig 处理。
#   all 的 deblur 抽查质量正常(与 dataset_8classes 噪点爆炸那批不同), 保留。
#   test 全新封存, 仅最终一次性评估。
#
# 训练策略（相对 v14-v16 的三处升级，用户授权"配置想好"）：
#   1) 24ep → 36ep：v15/v16 曲线末期 mAP50 仍上行，未吃饱
#   2) MultiStepLR → CosineAnnealingLR：平滑衰减，末期精修
#   3) +EMAHook(0.0002)：batch=1 梯度噪声大，EMA 平滑白捡精度
#   + save_best(coco/bbox_mAP_50)：自动留最优 ckpt
# 其余沿用 v16（batch1, workers2, persistent=False, 768多尺度, ClassAwareSampler）。
#
# 用法（在 fabric_dino/ 下）:
#   PYTHONPATH=D:/dino/fabric_dino python _train_safe.py \
#     mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v17.py \
#     --work-dir work_dirs/dino_fabric_v17
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v16.py']

data_root = 'D:/dino/fabric_dino/data/fabric_coco_v6'

train_dataloader = dict(
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_train.json',
                 data_prefix=dict(img='train/')))
val_dataloader = dict(
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_val.json',
                 data_prefix=dict(img='val/')))
test_dataloader = dict(
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_test.json',
                 data_prefix=dict(img='test/')))

val_evaluator = dict(ann_file=data_root + '/annotations/instances_val.json')
test_evaluator = dict(ann_file=data_root + '/annotations/instances_test.json')

# ---- 训练计划：36ep + cosine ----
max_epochs = 36
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type='CosineAnnealingLR', begin=0, end=max_epochs, by_epoch=True,
         eta_min_ratio=0.05)
]

# ---- EMA ----
custom_hooks = [
    dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0002,
         update_buffers=True, priority=49)
]

# ---- 自动保存 best（按 val mAP50）+ 保留最后一轮 ----
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1,
                    save_best='coco/bbox_mAP_50', rule='greater',
                    max_keep_ckpts=3, save_last=True))

default_scope = 'mmdet'

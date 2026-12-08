# -------------------------------------------------------------
# DINO-R50-4scale — v14 = 三份划分新数据(fabric_coco_v3) + R50
#
# 背景：此前一直只有 train/val 两份，val 被反复调参(选epoch/TTA/WBF/阈值)
#   又当test报成绩，方法不严谨。v14 用重新分层划分的三份数据：
#     train 1567 / val 337 / test 336 (70/15/15, 类别分层, seed=42)
#   - train 用于训练, val 用于调参/选模型, test 仅在最终一次性评估。
#
# 数据：D:\dino\数据源\原始数据集 (数据集1807 + 合并数据集433, 零重叠)
#   与旧 fabric_coco(v1/v2) 完全独立的全新 benchmark，指标不可跨版本比较。
#
# 与 v5 的差异：仅改 data_root/dataloader/evaluator 指向 v3 三份，
#   并加 dataloader 内存防护(num_workers=2, persistent=False)。
#   训练计划沿用 v5(24ep, milestones[20])。
#
# 用法（在 fabric_dino/ 下）:
#   PYTHONPATH=D:/dino/fabric_dino python _train_safe.py \
#     mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v14.py \
#     --work-dir work_dirs/dino_fabric_v14
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v5.py']

data_root = 'D:/dino/fabric_dino/data/fabric_coco_v3'

# ---- 数据指向 v3 三份 + 内存防护 ----
train_dataloader = dict(
    num_workers=2, persistent_workers=False,
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_train.json',
                 data_prefix=dict(img='train/')))
val_dataloader = dict(
    num_workers=2, persistent_workers=False,
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_val.json',
                 data_prefix=dict(img='val/')))
test_dataloader = dict(
    num_workers=2, persistent_workers=False,
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_test.json',
                 data_prefix=dict(img='test/')))

val_evaluator = dict(ann_file=data_root + '/annotations/instances_val.json')
test_evaluator = dict(ann_file=data_root + '/annotations/instances_test.json')

default_scope = 'mmdet'

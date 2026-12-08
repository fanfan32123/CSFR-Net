# -------------------------------------------------------------
# DINO-R50-4scale 改进实验 v2 —— 提高输入分辨率 + 弱类重过采样
# _base_ = v1(baseline)，仅改动以下三项，其余完全一致，保证公平对比：
#   1) 训练短边尺度上限 640 -> 800（多尺度训练，(640/720/800)x1333）
#   2) 测试短边尺度 640 -> 800（与训练一致）
#   3) ClassAwareSampler.repeat_thr 0.01 -> 0.05（扩大稀有类过采样范围）
# 目标：救小目标 AP 与 bd/heidian 召回（二者是 baseline 最大短板）。
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric.py']

# ---- 训练 pipeline：短边上限提到 800，保留多尺度抖动 ----
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoiceResize',
        scales=[(640, 1333), (720, 1333), (800, 1333)],
        keep_ratio=True,
    ),
    dict(type='PackDetInputs'),
]

# ---- 测试 pipeline：短边同步提到 800 ----
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(800, 1333), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]

# ---- 弱类重过采样：repeat_thr 0.01 -> 0.05（深合并，保留其余 sampler 字段）----
train_dataloader = dict(sampler=dict(repeat_thr=0.05))

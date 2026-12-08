# -------------------------------------------------------------
# DINO-R50-5scale — v11 = v5(最优底座) + 4scale→5scale（加 stride-4 小目标层）
#
# 动机：小目标 AP 仅 0.202，是 P@0.5 的最大洼地。4scale 特征最细只到
#   stride-8，bd/heidian 等 5~10px 缺陷在其上只剩 1px。加 stride-4 层
#   （DINO 官方 5scale 同款做法）让小缺陷有可用的特征采样点。
#
# 变量隔离：相对 v5 只动特征层数 4→5。训练计划(24ep/MultiStepLR/lr)不动
#   （v7 已证 36ep+cosine 过拟合退步）；分辨率不动（v8 已证 1024 无益）。
#
# 附带工程改动（不影响精度口径，仅稳定性）：
#   1) AMP 混合精度——5scale 的 encoder token 数 ~2.7 倍，fp32 必超 8GB；
#   2) num_workers 4→2 + persistent_workers=False——v9 曾因此 OOM 崩溃。
#
# 预训练权重：checkpoints/dino_r50_4scale_12e_coco_5scale.pth
#   由 _expand_5scale_ckpt.py 从 4scale COCO 权重手术而来：
#   level_embed 4→5 行前插复制；neck.convs 顺移保持通道对齐；
#   新 stride-4 侧向卷积随机初始化（训练中学习）。
#
# 用法（在 fabric_dino/ 下，MSVC-free）:
#   PYTHONPATH=D:/dino/fabric_dino python _train_safe.py \
#     mmdetection/configs/dino/custom_dino_r50_5scale_fabric_v11.py \
#     --work-dir work_dirs/dino_fabric_v11
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v5.py']

model = dict(
    num_feature_levels=5,
    backbone=dict(out_indices=(0, 1, 2, 3)),  # 加 stride-4 输出
    neck=dict(in_channels=[256, 512, 1024, 2048], num_outs=5),
    encoder=dict(
        layer_cfg=dict(
            self_attn_cfg=dict(embed_dims=256, num_levels=5, dropout=0.0))),
    decoder=dict(
        layer_cfg=dict(
            cross_attn_cfg=dict(embed_dims=256, num_levels=5, dropout=0.0))),
)

load_from = 'checkpoints/dino_r50_4scale_12e_coco_5scale.pth'

# AMP：8GB 显存容纳 5scale 的必要手段
optim_wrapper = dict(type='AmpOptimWrapper', loss_scale='dynamic')

# dataloader 防 OOM（v9 教训：4workers+persistent 解码 2024px 大图爆内存）
train_dataloader = dict(num_workers=2, persistent_workers=False)
val_dataloader = dict(num_workers=2, persistent_workers=False)
test_dataloader = dict(num_workers=2, persistent_workers=False)

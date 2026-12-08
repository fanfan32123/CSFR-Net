# -------------------------------------------------------------
# DINO-Swin-Tiny-4scale — 织物缺陷检测（头号 backbone 增益杠杆）
#
# 动机：v5(R50) 是当前最优基线（msrot TTA P@0.5=0.6702）。
#   已证伪：加轮数(cosine)、提分辨率(768→1024) 均无效/负向；
#   已验证正向：分辨率 640→768、多尺度+旋转 TTA。
#   R50+768 已近容量上限，单纯在 R50 上挖已无空间 → 换更强 backbone。
#
# 为什么是 Swin-T：
#   1) Swin-T 参数规模与 R50 同档（~28M），但分层窗口注意力表征更强，
#      是 DINO 官方支持的 backbone（IDEA 原版即含 DINO_swin_t）。
#   2) ★关键：Swin 的 4 个 stage 天然输出 stride 4/8/16/32（即 P2–P5），
#      比 R50-DINO 的 P3–P6（stride 8/16/32/64）整体高一个分辨率层级，
#      等于"白送"了我们之前给 ResNet 强行加 P2（v9）却因显存被迫降到 640 的
#      高分辨率特征层——专治 bd/heidian 等小目标消失问题。
#   3) 本机 mmdetection 自带 dino-5scale_swin-l 配置，Swin 接 DINO 已验证可行。
#
# 实验纯度：直接 _base_ 自 v5，仅替换 backbone/neck/encoder/decoder 的
#   feature-level 相关字段，训练配方（24ep、ClassAwareSampler、分辨率
#   704/768/832、TTA）完全沿用 v5，便于干净隔离"主干网络"这一变量。
#
# 两个 Swin 命门（来自官方 dino-5scale_swin-l 配置）：
#   - fp16 = dict(loss_scale=512.)：Swin 在 fp16 下必须设，否则数值溢出。
#   - convert_weights=True + init_cfg Pretrained：加载官方 ImageNet 权重。
#
# 显存：Swin-T fp16 激活内存 ≈ R50 fp32（v5@768≈7.7GB），应可装下 8GB。
#   ⚠️ 本配置写于 v9 训练占用 GPU 期间，无法现场测 VRAM。
#      启动前（v9 结束后）务必先跑一次 VRAM 探针；若 OOM 把
#      train_pipeline 的 scales 整体降一档（如 640/704/768）。
#
# 用法（v9 跑完后，在 fabric_dino/ 下）:
#   PYTHONPATH=D:/dino/fabric_dino python mmdetection/tools/train.py \
#     mmdetection/configs/dino/custom_dino_swin_t_fabric.py \
#     --work-dir work_dirs/dino_fabric_swin_t
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v5.py']

# Swin 在 fp16 下必须设 loss_scale，否则溢出（官方 swin-dino 配置同款）
fp16 = dict(loss_scale=512.)

# Swin-Tiny ImageNet-1k 官方权重（已下载到本地 checkpoints/）
pretrained = 'checkpoints/swin_tiny_patch4_window7_224.pth'

num_levels = 4  # 4-scale：Swin stage → stride 4/8/16/32（P2–P5）

model = dict(
    num_feature_levels=num_levels,
    # 完全替换 R50 backbone（_delete_ 清掉 v5 继承的 R50 设定）
    backbone=dict(
        _delete_=True,
        type='SwinTransformer',
        pretrain_img_size=224,
        embed_dims=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.2,
        patch_norm=True,
        out_indices=(0, 1, 2, 3),   # 4 个 stage → P2/P3/P4/P5
        with_cp=True,              # 梯度检查点，8GB 必备
        convert_weights=True,      # 官方权重布局转换
        init_cfg=dict(type='Pretrained', checkpoint=pretrained)),
    # Swin-T 各 stage 通道：96/192/384/768
    neck=dict(in_channels=[96, 192, 384, 768], num_outs=num_levels),
    encoder=dict(layer_cfg=dict(self_attn_cfg=dict(num_levels=num_levels))),
    decoder=dict(layer_cfg=dict(cross_attn_cfg=dict(num_levels=num_levels))),
)

# 不加载 R50-DINO 的 COCO 预训练（backbone 不兼容）；
# Swin 权重由上面 backbone.init_cfg 加载，其余层随机初始化。
load_from = None

default_scope = 'mmdet'

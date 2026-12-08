# -------------------------------------------------------------
# v18_server = v18 方法 + 本服务器(dino-5090 env / mmdet 3.3.0)适配
# 差异仅两处：
#   1. ClassAwareSampler(repeat_thr) 在 mmdet3.3 已移除参数
#      → 换 repeat_factor_sampler.py 的 RepeatFactorSampler（语义一致）
#   2. data_root 指向 data/fabric_coco_v7（软链到 /data/.../data 的
#      fabric_coco 标注 + dataset_split 图片）
# 训练方法与 v18/v16 完全一致：24ep + MultiStepLR[20]，bs=1，LR 1e-4 链
# -------------------------------------------------------------
_base_ = ['custom_dino_r50_4scale_fabric_v18.py']

custom_imports = dict(imports=['repeat_factor_sampler'], allow_failed_imports=False)

train_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='RepeatFactorSampler', repeat_thr=0.01, shuffle=True),
)
default_scope = 'mmdet'

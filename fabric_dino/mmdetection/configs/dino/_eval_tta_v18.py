# TTA eval config for v17 (v6 数据集 R50). 在 val 集上调优（不碰 test）。
# 单尺度+flip per run，环境变量 TTA_SCALE / TTA_FLIP 驱动。
# Usage:
#   TTA_SCALE=(768,1333) TTA_FLIP=1 python _test_safe.py <this> <ckpt> --tta \
#     --cfg-options test_evaluator.format_only=True test_evaluator.outfile_prefix=...
_base_ = './custom_dino_r50_4scale_fabric_v18.py'

import os

_scale = eval(os.environ.get('TTA_SCALE', '(768, 1333)'))  # noqa: S307 - local use
_flip = os.environ.get('TTA_FLIP', '0') == '1'

data_root = 'data/fabric_coco_v7'   # 相对路径，以 fabric_dino/ 为基准

tta_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='TestTimeAug',
        transforms=[
            [dict(type='Resize', scale=_scale, keep_ratio=True)],
            [dict(type='RandomFlip', prob=1.0 if _flip else 0.0)],
            [dict(type='LoadAnnotations', with_bbox=True)],
            [dict(
                type='PackDetInputs',
                meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                           'scale_factor', 'flip', 'flip_direction'))],
        ]),
]

tta_model = dict(
    type='DetTTAModel',
    tta_cfg=dict(nms=dict(type='nms', iou_threshold=0.65), max_per_img=300))

# 覆盖 test 指向 v4 的 val（调优只在 val 上进行，test 封存）
test_dataloader = dict(
    num_workers=2, persistent_workers=False,
    dataset=dict(data_root=data_root,
                 ann_file='annotations/instances_val.json',
                 data_prefix=dict(img='val/')))
test_evaluator = dict(ann_file=data_root + '/annotations/instances_val.json')

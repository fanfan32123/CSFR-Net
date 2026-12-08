# TTA eval config for v5 (res_hires DINO). Single scale+flip per run,
# driven by env vars TTA_SCALE / TTA_FLIP so one file serves all 6 passes.
# Usage:
#   TTA_SCALE=(768,1333) TTA_FLIP=1 python _test_safe.py <this> <ckpt> --tta \
#     --cfg-options test_evaluator.format_only=True test_evaluator.outfile_prefix=...
_base_ = './custom_dino_r50_4scale_fabric_v5.py'

import os

_scale = eval(os.environ.get('TTA_SCALE', '(768, 1333)'))  # noqa: S307 - local use
_flip = os.environ.get('TTA_FLIP', '0') == '1'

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

# Single-aug passes: NMS cfg irrelevant but required by DetTTAModel.
tta_model = dict(
    type='DetTTAModel',
    tta_cfg=dict(nms=dict(type='nms', iou_threshold=0.65), max_per_img=300))

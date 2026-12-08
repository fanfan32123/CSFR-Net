# v18 8-pass TTA 调度：4尺度 × 2flip，串行跑，输出 work_dirs/tta_v18_s{S}_f{F}/raw.bbox.json
# ckpt = ep23 (best mAP50=0.6340, best mAP=0.4140)
import os
import subprocess
import sys
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))

PY = r'C:\Users\27497\.workbuddy\binaries\python\envs\default\Scripts\python.exe'
CKPT = 'work_dirs/dino_fabric_v18/best_coco_bbox_mAP_50_epoch_22.pth'
CFG = 'mmdetection/configs/dino/_eval_tta_v18.py'
SCALES = [704, 768, 800, 832]
FLIPS = [0, 1]

assert os.path.exists(CKPT), f'ckpt not found: {CKPT}'
assert os.path.exists(CFG), f'cfg not found: {CFG}'

env_base = os.environ.copy()
env_base['PYTHONPATH'] = 'D:/dino/fabric_dino'

t0 = time.time()
for s in SCALES:
    for f in FLIPS:
        tag = f'tta_v18_s{s}_f{f}'
        out_prefix = f'work_dirs/{tag}/raw'
        env = env_base.copy()
        env['TTA_SCALE'] = f'({s}, 1333)'
        env['TTA_FLIP'] = str(f)
        cmd = [
            PY, '_test_safe.py', CFG, CKPT, '--tta',
            '--cfg-options',
            'test_evaluator.format_only=True',
            f'test_evaluator.outfile_prefix={out_prefix}',
            f'work_dir=work_dirs/{tag}',
        ]
        print(f'\n===== {tag} start =====', flush=True)
        r = subprocess.run(cmd, env=env)
        if r.returncode != 0:
            print(f'!!! {tag} FAILED rc={r.returncode}', flush=True)
            sys.exit(r.returncode)
        print(f'===== {tag} done ({time.time()-t0:.0f}s elapsed) =====', flush=True)

print(f'\nALL 8 PASS DONE in {time.time()-t0:.0f}s')

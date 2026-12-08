"""YOLO26 部署模型训练入口（单变体快速版）。

与 train_clean_seed.py 的区别：不带 SEED，产物名就是 <VARIANT>，用于快速起一个变体。
路径解析规则与 train_clean_seed.py 完全一致，见其文档字符串。
"""
import os

import torch

# ⚠️ /dev/shm 紧张时 PyTorch 默认共享策略会反复分配失败并严重降速，
#    改为 file_system 策略绕开（详见 train_clean_seed.py 注释）。
torch.multiprocessing.set_sharing_strategy('file_system')

from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE)

variant = os.environ['VARIANT']          # baseline | distill | fusecls | ...
gpu = os.environ['GPUID']

base = os.environ.get('FABRIC_BASE', os.path.dirname(PKG_ROOT))
data = os.environ.get(
    'DATA_YAML',
    os.path.join(PKG_ROOT, 'dataset_configs', 'data_clean_%s.yaml' % variant))
pretrain = os.environ.get('PRETRAIN', os.path.join(base, 'yolo26m.pt'))

print('VARIANT=%s  GPUID=%s' % (variant, gpu))
print('data.yaml = %s' % data)

m = YOLO(pretrain)                       # 用 COCO 预训练起步，不带任何泄漏权重
m.train(data=data,
        imgsz=1280, epochs=50, batch=8, lr0=0.001, patience=20,
        workers=2, cache=False, device=int(gpu),
        project=os.path.join(base, 'runs_clean'), name=variant, exist_ok=True)

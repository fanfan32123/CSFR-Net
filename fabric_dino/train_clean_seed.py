"""YOLO26 部署模型训练入口（种子 / 变体可配）。

用法：
    cd fabric_dino
    VARIANT=baseline GPUID=0 SEED=1 python train_clean_seed.py

环境变量：
    VARIANT     必填。baseline | scalewy | noiseaug | distill | ...
                决定用哪份 data.yaml：dataset_configs/data_clean_<VARIANT>.yaml
    GPUID       必填。CUDA_VISIBLE_DEVICES 里的物理卡号
    SEED        可选，默认 1。用于双种子重复实验，产物名为 <VARIANT>_s<SEED>
    FABRIC_BASE 可选。数据与权重的根目录，默认 '../'（代码包根目录的上一级）
    DATA_YAML   可选。直接指定 data.yaml，默认取包内 dataset_configs/
    PRETRAIN    可选。COCO 预训练权重，默认 <FABRIC_BASE>/yolo26m.pt
"""
import os

import torch

# ⚠️ 本服务器 /dev/shm 容量紧张（多人共用，实测残留文件 17MB+），
#    PyTorch 默认的 'file_descriptor' 共享策略会因分配失败抛出
#      RuntimeError: unable to allocate shared memory(shm) ...
#    并导致训练严重降速（实测 110 分钟只跑完 20 轮）。
#    改为 file_system 策略即完全绕开 /dev/shm。
torch.multiprocessing.set_sharing_strategy('file_system')

from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE)                 # 代码包根目录

variant = os.environ['VARIANT']
gpu = os.environ['GPUID']
seed = int(os.environ.get('SEED', '1'))

base = os.environ.get('FABRIC_BASE', os.path.dirname(PKG_ROOT))
data = os.environ.get(
    'DATA_YAML',
    os.path.join(PKG_ROOT, 'dataset_configs', 'data_clean_%s.yaml' % variant))
pretrain = os.environ.get('PRETRAIN', os.path.join(base, 'yolo26m.pt'))
name = '%s_s%d' % (variant, seed)

print('VARIANT=%s  GPUID=%s  SEED=%d' % (variant, gpu, seed))
print('data.yaml = %s' % data)
print('pretrain  = %s' % pretrain)

m = YOLO(pretrain)                               # COCO 预训练起步，不带任何泄漏权重
m.train(data=data,
        imgsz=1280, epochs=50, batch=8, lr0=0.001, patience=20,
        workers=2, cache=False, device=int(gpu), seed=seed,
        project=os.path.join(base, 'runs_clean'), name=name, exist_ok=True)

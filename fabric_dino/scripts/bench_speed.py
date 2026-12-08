# 推理速度实测（赛题评分第 4 项：≥30 fps @ RTX 3080 @ 1024×1024，20 分）
#
# 端到端计时 = 预处理（缩放/归一化/pad）+ 前向 + 后处理（解码 + NMS），
# 与真实部署口径一致，而不是只算 forward。
#
# 两种模式：
#   raw    : 直接喂 1024×1024 图像，走模型自带 test_pipeline（会缩到 800 长边内）
#   force  : 强制网络输入就是 1024×1024（赛题字面口径，通常更慢，取它做保守估计）
#
# 用法（fabric_dino/ 下）：
#   CUDA_VISIBLE_DEVICES=2 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONPATH=$PWD \
#   python scripts/bench_speed.py <config> <ckpt> [mode] [iters]
import sys
import time

import numpy as np
import torch
from mmengine.config import Config
from mmdet.apis import init_detector, inference_detector
import mmcv
import os

CFG = sys.argv[1]
CKPT = sys.argv[2]
MODE = sys.argv[3] if len(sys.argv) > 3 else 'force'
ITERS = int(sys.argv[4]) if len(sys.argv) > 4 else 200
WARMUP = 30

cfg = Config.fromfile(CFG)
if MODE == 'force':
    for key in ['test_pipeline', 'val_pipeline']:
        pipe = cfg.get(key, None)
        if pipe:
            for t in pipe:
                if t['type'] == 'Resize':
                    t['scale'] = (1024, 1024)
                    t['keep_ratio'] = False
for dl in ['test_dataloader', 'val_dataloader']:
    d = cfg.get(dl, None)
    if d and 'dataset' in d and 'pipeline' in d['dataset']:
        for t in d['dataset']['pipeline']:
            if t.get('type') == 'Resize':
                t['scale'] = (1024, 1024)
                t['keep_ratio'] = False

model = init_detector(cfg, CKPT, device='cuda:0')

# 用真实测试图，缩放到 1024×1024 作为输入
img_dir = 'data/fabric_coco_official/test'
files = sorted(os.listdir(img_dir))[:5]
imgs = [mmcv.imresize(mmcv.imread(os.path.join(img_dir, f)), (1024, 1024)) for f in files]
print('基准图像 %d 张，输入尺寸 1024×1024，模式=%s' % (len(imgs), MODE))


def bench(fp16=False):
    for i in range(WARMUP):
        with torch.autocast('cuda', enabled=fp16):
            _ = inference_detector(model, imgs[i % len(imgs)])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for i in range(ITERS):
        t0 = time.perf_counter()
        with torch.autocast('cuda', enabled=fp16):
            _ = inference_detector(model, imgs[i % len(imgs)])
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts = np.array(ts)
    mem = torch.cuda.max_memory_allocated() / 1024 ** 2
    print('  %-4s 均值 %7.2f ms  中位 %7.2f ms  p95 %7.2f ms  → %6.2f fps   峰值显存 %.0f MB'
          % ('fp16' if fp16 else 'fp32', ts.mean(), np.median(ts), np.percentile(ts, 95),
             1000.0 / ts.mean(), mem))
    return 1000.0 / ts.mean()


print()
f32 = bench(False)
f16 = bench(True)
print()
print('加速比 fp16/fp32 = %.2f×' % (f16 / f32))

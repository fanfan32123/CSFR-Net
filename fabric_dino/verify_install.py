import torch, sys
print("torch", torch.__version__, "| cuda toolkit", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
import mmcv, mmengine, mmdet
print("mmcv", mmcv.__version__, "| mmdet", mmdet.__version__, "| mmengine", mmengine.__version__)
# exercise a real compiled CUDA op on GPU
from mmcv.ops import nms
if torch.cuda.is_available():
    boxes = torch.tensor([[0,0,10,10],[0,0,9,9],[100,100,200,200]], dtype=torch.float, device="cuda")
    scores = torch.tensor([0.9,0.8,0.7], device="cuda")
    keep, num = nms(boxes, scores, 0.5)
    print("nms keep indices:", keep.tolist(), "num:", int(num))
    print(">>> CUDA OP RAN ON GPU OK")
print("ALL IMPORTS OK")

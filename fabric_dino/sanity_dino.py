import torch, traceback
import mmdet
import mmdet.models               # registers all detectors/data preprocessors
import mmdet.datasets
from mmengine import Config, init_default_scope
from mmdet.registry import MODELS
init_default_scope('mmdet')
cfg = Config.fromfile(r"D:/dino/fabric_dino/mmdetection/configs/dino/custom_dino_r50_4scale_fabric.py")
print("config loaded; model type:", cfg.model.get("type"))
try:
    model = MODELS.build(cfg.model)
    model.cuda()
    model.train()
    print("MODELS.build + .cuda() OK")
    x = torch.randn(1,3,640,640,device="cuda")
    out = model.forward_dummy(x)
    if isinstance(out,(list,tuple)):
        shapes=[tuple(o.shape) for o in out]
    else:
        shapes=tuple(out.shape)
    print(">>> DINO FORWARD_DUMMY OK on GPU; output shapes:", shapes)
except Exception as e:
    print("FORWARD ERROR:", repr(e))
    traceback.print_exc()

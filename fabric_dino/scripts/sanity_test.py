# -*- coding: utf-8 -*-
"""冒烟测试：在 GPU 上加载 DINO + 处理器，跑一次带标签前向 + 一次推理后处理。"""
import os, sys
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection
from pycocotools.coco import COCO

MODEL_ID = "IDEA-Research/dino-r50-4scale"
ROOT = r"D:\dino\fabric_dino\data\fabric_coco"
CLASSES = [l.strip() for l in open(r"D:\dino\fabric_dino\classes.txt", encoding="utf-8") if l.strip()]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, flush=True)

processor = AutoImageProcessor.from_pretrained(MODEL_ID)
processor.size = {"shortest_edge": 512, "longest_edge": 800}
print("processor size:", processor.size, flush=True)

model = AutoModelForObjectDetection.from_pretrained(
    MODEL_ID, num_labels=len(CLASSES),
    id2label={i: c for i, c in enumerate(CLASSES)},
    label2id={c: i for i, c in enumerate(CLASSES)},
    ignore_mismatched_sizes=True,
)
model.to(device).eval()
print("model loaded. params:", sum(p.numel() for p in model.parameters())/1e6, "M", flush=True)

coco = COCO(os.path.join(ROOT, "instances_train.json"))
ids = coco.getImgIds()[:2]
images, targets = [], []
for iid in ids:
    info = coco.loadImgs(iid)[0]
    images.append(Image.open(os.path.join(ROOT, "images", info["file_name"])).convert("RGB"))
    anns = coco.loadAnns(coco.getAnnIds(imgIds=iid))
    targets.append({"image_id": iid, "annotations": [
        {"bbox": a["bbox"], "category_id": 0, "iscrowd": 0} for a in anns if a["bbox"][2] > 0 and a["bbox"][3] > 0]})

enc = processor(images=images, annotations=targets, return_tensors="pt")
print("batch keys:", list(enc.keys()), flush=True)
print("labels[0] keys:", list(enc["labels"][0].keys()), flush=True)
print("boxes shape:", enc["labels"][0]["boxes"].shape, "class_labels:", enc["labels"][0]["class_labels"].shape, flush=True)

pv = enc["pixel_values"].to(device)
pm = enc["pixel_mask"].to(device) if "pixel_mask" in enc else None
labels = [{k: (v.to(device) if hasattr(v, "to") else v) for k, v in d.items()} for d in enc["labels"]]

with torch.autocast(device_type="cuda", dtype=torch.float16):
    out = model(pixel_values=pv, pixel_mask=pm, labels=labels)
print("TRAIN FORWARD OK  loss =", float(out.loss), flush=True)
print("loss_dict keys:", {k: round(float(v),4) for k, v in out.loss_dict.items()}, flush=True)

# 推理后处理
with torch.no_grad():
    out2 = model(pixel_values=pv, pixel_mask=pm)
    post = processor.post_process_object_detection(out2, threshold=0.5, target_sizes=[im.size[::-1] for im in images])
print("INFERENCE POST OK, img0 preds:", len(post[0]["boxes"]), flush=True)
print("MEM GB:", round(torch.cuda.memory_allocated()/1024**3, 2), flush=True)
print("SANITY PASSED", flush=True)

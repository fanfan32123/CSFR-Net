#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Convert the fabric-defect dataset (VOC xml + bmp) to COCO format with a
train/val/test three-way split, for training DINO *from scratch* on 数据集/ only.

This is a 3-split extension of the proven scripts/convert_voc_to_coco.py
(same VOC->COCO logic, same class ordering), with an added held-out test set.

Inputs (under --root, default D:/dino/数据集):
  Annotations/*.xml   PASCAL VOC with <object><name> + <bndbox>
  images/*.bmp       original 2048x2048 images
  labels/*.txt       YOLO txt (NOT used for boxes; just a cross-check source)

Outputs (under --out, default D:/dino/fabric_dino/data/fabric_scratch):
  <out>/annotations/instances_train.json
  <out>/annotations/instances_val.json
  <out>/annotations/instances_test.json
  <out>/train/*.jpg
  <out>/val/*.jpg
  <out>/test/*.jpg

Category ids are 1..17 (COCO convention), matching classes.txt order.
MMDetection maps category_id -> 0-based label automatically.
"""
import argparse
import json
import os
import random
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image


def load_classes(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def voc_boxes(xml_path, class_to_id):
    """Return list of (category_id(1-based), x, y, w, h, area, iscrowd)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    objs = []
    for o in root.findall(".//object"):
        name = o.findtext("name")
        if name not in class_to_id:
            raise ValueError(f"unknown class name '{name}' in {xml_path}")
        cid = class_to_id[name]  # 0-based
        bnd = o.find("bndbox")
        xmin = float(bnd.findtext("xmin"))
        ymin = float(bnd.findtext("ymin"))
        xmax = float(bnd.findtext("xmax"))
        ymax = float(bnd.findtext("ymax"))
        w = xmax - xmin
        h = ymax - ymin
        if w <= 0 or h <= 0:
            continue
        area = w * h
        objs.append((cid + 1, xmin, ymin, w, h, area, 0))
    return objs


def build_subset(bases, root, out_img_dir, classes, to_jpg,
                 img_id_start, ann_id_start):
    class_to_id = {c: i for i, c in enumerate(classes)}
    images = []
    annotations = []
    ann_id = ann_id_start
    img_id = img_id_start
    for base in bases:
        xml_path = os.path.join(root, "Annotations", base + ".xml")
        img_src = os.path.join(root, "images", base + ".bmp")
        if not os.path.exists(xml_path) or not os.path.exists(img_src):
            print(f"[warn] skip {base}: missing xml or bmp")
            continue
        with Image.open(img_src) as im:
            width, height = im.size
            if to_jpg:
                out_name = base + ".jpg"
                out_path = os.path.join(out_img_dir, out_name)
                if im.mode != "RGB":
                    im = im.convert("RGB")
                im.save(out_path, "JPEG", quality=95)
            else:
                out_name = base + ".bmp"
                out_path = os.path.join(out_img_dir, out_name)
                im.save(out_path)
        boxes = voc_boxes(xml_path, class_to_id)
        images.append({
            "id": img_id,
            "file_name": out_name,
            "width": width,
            "height": height,
        })
        for (cid, x, y, w, h, area, iscrowd) in boxes:
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cid,
                "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                "area": round(area, 2),
                "iscrowd": iscrowd,
            })
            ann_id += 1
        img_id += 1
    return images, annotations, img_id, ann_id


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=r"D:\dino\数据集")
    parser.add_argument("--out",
                        default=str(here.parent / "data" / "fabric_scratch"))
    parser.add_argument("--classes", default=str(here.parent / "classes.txt"))
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15,
                        help="fraction of the WHOLE set used as val; "
                             "test gets the remainder (1 - train - val)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--to-jpg", action="store_true", default=True)
    parser.add_argument("--keep-bmp", action="store_true",
                        help="do not convert to jpg (keep .bmp)")
    args = parser.parse_args()
    to_jpg = args.to_jpg and not args.keep_bmp

    classes = load_classes(args.classes)
    assert len(classes) == 17, f"expected 17 classes, got {len(classes)}"
    print(f"loaded {len(classes)} classes from {args.classes}")

    train_ratio = args.train_ratio
    val_ratio = args.val_ratio
    test_ratio = round(1.0 - train_ratio - val_ratio, 6)
    assert test_ratio > 0, "train+val ratios leave no room for test set"
    print(f"split ratios -> train {train_ratio:.2f} / val {val_ratio:.2f} "
          f"/ test {test_ratio:.2f}")

    # gather all bases
    ann_dir = os.path.join(args.root, "Annotations")
    bases = sorted(f[:-4] for f in os.listdir(ann_dir) if f.endswith(".xml"))
    random.seed(args.seed)
    random.shuffle(bases)

    n_total = len(bases)
    n_train = int(round(n_total * train_ratio))
    n_val = int(round(n_total * val_ratio))
    n_test = n_total - n_train - n_val
    train_bases = bases[:n_train]
    val_bases = bases[n_train:n_train + n_val]
    test_bases = bases[n_train + n_val:]
    print(f"total {n_total} images -> train {len(train_bases)}, "
          f"val {len(val_bases)}, test {len(test_bases)}")

    out = Path(args.out)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    (out / "train").mkdir(parents=True, exist_ok=True)
    (out / "val").mkdir(parents=True, exist_ok=True)
    (out / "test").mkdir(parents=True, exist_ok=True)

    categories = [{"id": i + 1, "name": classes[i], "supercategory": "defect"}
                  for i in range(len(classes))]

    t_imgs, t_anns, next_img, next_ann = build_subset(
        train_bases, args.root, str(out / "train"), classes, to_jpg,
        img_id_start=1, ann_id_start=1)
    v_imgs, v_anns, next_img, next_ann = build_subset(
        val_bases, args.root, str(out / "val"), classes, to_jpg,
        img_id_start=next_img, ann_id_start=next_ann)
    te_imgs, te_anns, _, _ = build_subset(
        test_bases, args.root, str(out / "test"), classes, to_jpg,
        img_id_start=next_img, ann_id_start=next_ann)

    def dump(imgs, anns, split):
        return {
            "images": imgs, "annotations": anns, "categories": categories,
            "info": {"description": "Fabric defect detection (COCO)",
                     "split": split,
                     "ratios": {"train": train_ratio, "val": val_ratio,
                                "test": test_ratio}, "seed": args.seed},
        }

    with open(out / "annotations" / "instances_train.json", "w", encoding="utf-8") as f:
        json.dump(dump(t_imgs, t_anns, "train"), f, ensure_ascii=False, indent=2)
    with open(out / "annotations" / "instances_val.json", "w", encoding="utf-8") as f:
        json.dump(dump(v_imgs, v_anns, "val"), f, ensure_ascii=False, indent=2)
    with open(out / "annotations" / "instances_test.json", "w", encoding="utf-8") as f:
        json.dump(dump(te_imgs, te_anns, "test"), f, ensure_ascii=False, indent=2)

    print(f"train: {len(t_imgs)} images, {len(t_anns)} boxes")
    print(f"val:   {len(v_imgs)} images, {len(v_anns)} boxes")
    print(f"test:  {len(te_imgs)} images, {len(te_anns)} boxes")
    print(f"COCO dataset written to {out}")


if __name__ == "__main__":
    main()

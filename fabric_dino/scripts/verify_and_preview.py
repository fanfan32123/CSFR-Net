#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Validate the generated COCO json and render a couple of GT-box previews."""
import json
import os
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ANN_DIR = ROOT / "data" / "fabric_coco" / "annotations"


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    train = load(ANN_DIR / "instances_train.json")
    val = load(ANN_DIR / "instances_val.json")

    cats = {c["id"]: c["name"] for c in train["categories"]}
    print("categories:", len(cats), sorted(cats.items()))
    assert len(cats) == 17

    for split, d in (("train", train), ("val", val)):
        n_img = len(d["images"])
        n_ann = len(d["annotations"])
        # bbox validity
        bad = 0
        cls = Counter()
        for a in d["annotations"]:
            x, y, w, h = a["bbox"]
            cls[a["category_id"]] += 1
            if w <= 0 or h <= 0 or x < 0 or y < 0:
                bad += 1
            im = next(i for i in d["images"] if i["id"] == a["image_id"])
            if x + w > im["width"] + 1 or y + h > im["height"] + 1:
                bad += 1
        print(f"[{split}] images={n_img} boxes={n_ann} invalid_boxes={bad}")
        print(f"   class distribution (id:name:count):")
        for cid in sorted(cls):
            print(f"     {cid}:{cats[cid]}:{cls[cid]}")
    print("COCO structure OK.")

    # ---- render GT previews for a few train images ----
    out = ROOT / "outputs" / "preview_gt"
    out.mkdir(parents=True, exist_ok=True)
    by_img = {}
    for a in train["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    imgs = train["images"]
    random.seed(7)
    picks = random.sample(imgs, min(3, len(imgs)))
    font = ImageFont.load_default()
    for im in picks:
        fp = ROOT / "data" / "fabric_coco" / "train" / im["file_name"]
        if not fp.exists():
            continue
        img = Image.open(fp).convert("RGB")
        draw = ImageDraw.Draw(img)
        for a in by_img.get(im["id"], []):
            x, y, w, h = a["bbox"]
            draw.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=3)
            draw.text((x, max(0, y - 12)), cats[a["category_id"]],
                      fill=(255, 0, 0), font=font)
        dst = out / im["file_name"].replace(".jpg", ".png")
        img.save(dst)
        print("preview ->", dst)
    print("previews saved to", out)


if __name__ == "__main__":
    main()

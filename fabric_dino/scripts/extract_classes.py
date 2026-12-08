#!/usr/bin/env python
"""Recover the 17-class mapping from the fabric-defect dataset.

Approach:
  - Enumerate distinct <name> abbreviations from Annotations/*.xml
  - Enumerate distinct class ids from labels/*.txt (YOLO format)
  - Align id -> abbreviation by per-image pairing (xml objects listed in the
    same order as YOLO txt lines, which is the usual generation order).
  - Cross-validate consistency across all images.
"""
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

ROOT = r"D:\dino\数据集"
ANN = os.path.join(ROOT, "Annotations")
LAB = os.path.join(ROOT, "labels")
IMG = os.path.join(ROOT, "images")


def list_xml():
    return sorted(f for f in os.listdir(ANN) if f.endswith(".xml"))


def xml_names(path):
    tree = ET.parse(path)
    return [o.findtext("name") for o in tree.findall(".//object")]


def yolo_ids(path):
    ids = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if parts:
                ids.append(int(parts[0]))
    return ids


def main():
    xml_files = list_xml()
    name_counter = Counter()
    id_counter = Counter()
    # tentative id -> name mapping (collect all pairings)
    id_to_names = defaultdict(Counter)
    images_with_objects = 0
    mismatched = []

    for xf in xml_files:
        base = xf[:-4]
        names = xml_names(os.path.join(ANN, xf))
        lpath = os.path.join(LAB, base + ".txt")
        if not os.path.exists(lpath):
            print(f"[warn] missing label for {base}")
            continue
        ids = yolo_ids(lpath)
        for n in names:
            name_counter[n] += 1
        for i in ids:
            id_counter[i] += 1
        if names or ids:
            images_with_objects += 1
        if len(names) != len(ids):
            mismatched.append((base, len(names), len(ids)))
            # still try to align by min length
        for nm, iid in zip(names, ids):
            id_to_names[iid][nm] += 1

    print(f"total images: {len(xml_files)}")
    print(f"images with >=1 object: {images_with_objects}")
    print(f"distinct xml <name>: {len(name_counter)}")
    print(f"distinct yolo ids: {sorted(id_counter)}  (max id={max(id_counter)})")
    print("\n--- xml <name> counts ---")
    for k, v in name_counter.most_common():
        print(f"{k}\t{v}")
    print("\n--- yolo id counts ---")
    for k in sorted(id_counter):
        print(f"{k}\t{id_counter[k]}")

    # Build id->name by majority; verify consistency
    print("\n--- id -> (best name, confidence) ---")
    mapping = {}
    inconsistent = []
    for iid in sorted(id_to_names):
        best = id_to_names[iid].most_common(1)[0]
        total = sum(id_to_names[iid].values())
        mapping[iid] = best[0]
        if best[1] != total:
            inconsistent.append((iid, dict(id_to_names[iid])))
        print(f"id {iid}: {best[0]}  ({best[1]}/{total})")

    if inconsistent:
        print("\n[WARN] inconsistent id->name pairings (multiple names for same id):")
        for iid, d in inconsistent:
            print(f"  id {iid}: {d}")
    if mismatched:
        print(f"\n[WARN] {len(mismatched)} images have #names != #ids "
              f"(e.g. {mismatched[:5]})")

    # write classes.txt (index = yolo id)
    out_path = os.path.join(os.path.dirname(__file__), "..", "classes.txt")
    out_path = os.path.abspath(out_path)
    n = max(mapping) + 1
    with open(out_path, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(f"{mapping.get(i, f'class_{i}')}\n")
    print(f"\nwrote {out_path} with {n} classes")
    print("classes (index = yolo id):", [mapping.get(i, f'class_{i}') for i in range(n)])


if __name__ == "__main__":
    main()

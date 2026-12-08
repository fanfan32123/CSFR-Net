"""对多份预测 pkl 计算逐类 AP50 对比表（复用 route_cv 的 ap50_per_class）。

用法（fabric_dino/ 下）：
    export PYTHONPATH=$PWD
    python scripts/per_class_multi.py <gt.json> <pkl1> [pkl2 ...]

输出：每类的 AP50 × N 列 + macro + 各列相对第一列的增益。
"""
import json
import sys

import numpy as np

sys.path.insert(0, "scripts")
from route_cv import load_dets, ap50_per_class

gt_path = sys.argv[1]
pkls = sys.argv[2:]
gt = json.load(open(gt_path))
cat_ids = sorted(c["id"] for c in gt["categories"])
names = {c["id"]: c["name"] for c in gt["categories"]}
cnt = {c: 0 for c in cat_ids}
for a in gt["annotations"]:
    cnt[a["category_id"]] += 1

cols = []
for p in pkls:
    d = load_dets(p)
    cols.append(ap50_per_class(gt, d, sorted(d), cat_ids))

hdr = ["%-9s" % "cls", "%4s" % "GT"] + ["%12s" % p.split("/")[-1][:12] for p in pkls]
print(" ".join(hdr))
print("-" * (14 + 13 * len(pkls)))
for c in cat_ids:
    row = ["%-9s" % names[c], "%4d" % cnt[c]] + ["%12.4f" % col[c] for col in cols]
    print(" ".join(row))
print("-" * (14 + 13 * len(pkls)))
print(" ".join(["%-9s" % "macro", "%4d" % sum(cnt.values())] +
               ["%12.4f" % np.mean([col[c] for c in cat_ids]) for col in cols]))
print()
print("增益(相对第一列):")
for i, p in enumerate(pkls[1:], 1):
    d = np.mean([cols[i][c] - cols[0][c] for c in cat_ids])
    print("  %-22s %+.4f" % (p.split("/")[-1], d))

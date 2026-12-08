#!/bin/bash
# 6.X.6 Step4：等训练结束后，对 baseline / 旧distill / fuse30 / fuse40 做同口径对比评测
cd /data/anonym1/yf/fabric/fabric_dino
PYT=/data/anonym1/anaconda3/envs/yolo26_env/bin/python
G=data/fabric_coco_official/annotations/instances_test.json
IMG=data/fabric_coco_official/test

echo "等待训练结束 ..."
while pgrep -f "train_clean_one.py" > /dev/null 2>&1; do sleep 30; done
sleep 20
echo "训练结束 $(date +%T)"
echo

for V in baseline distill fuse30 fuse40; do
  W=/data/anonym1/yf/fabric/runs_clean/$V/weights/best.pt
  if [ ! -f "$W" ]; then echo "[$V] 无权重，跳过：$W"; continue; fi
  echo "========== $V =========="
  CUDA_VISIBLE_DEVICES=3 $PYT -u scripts/eval_yolo26.py "$W" "$G" "$IMG" \
    work_dirs/ev_$V.pkl 1024 2>&1 | grep -E "导出|Traceback|Error" | tail -2
  $PYT -u scripts/sweep_competition_metrics.py work_dirs/ev_$V.pkl "$G" 2>&1 \
    | grep -E "最佳F1|最高检出率|过检|误检|thr" | head -12
  echo
done
echo "===== 逐类检出率对比（框级 IoU0.5）====="
$PYT -u - <<'PY'
import pickle, sys
import numpy as np
sys.path.insert(0, 'scripts')
from pycocotools.coco import COCO
import wbf_lib as L
G = 'data/fabric_coco_official/annotations/instances_test.json'
g = COCO(G)
names = {int(c['id']): c['name'] for c in g.loadCats(g.getCatIds())}
imgs = sorted(g.getImgIds())
GT = {}
for a in g.loadAnns(g.getAnnIds(imgIds=imgs)):
    x, y, w, h = a['bbox']
    GT.setdefault(int(a['image_id']), []).append((int(a['category_id']),
                                                 np.array([x, y, x + w, y + h], float)))

def recall(pkl, thr=0.25):
    preds = L.load(pkl)
    hit = {c: 0 for c in names}
    tot = {c: 0 for c in names}
    for iid in imgs:
        gts = GT.get(iid, [])
        for c, b in gts:
            tot[c] += 1
        if iid not in preds:
            continue
        pb, ps, pl = preds[iid]
        for c in set(x[0] for x in gts):
            gb = np.array([x[1] for x in gts if x[0] == c])
            used = np.zeros(len(gb), bool)
            sel = (pl == c) & (ps >= thr)
            for k in np.argsort(-ps[sel]):
                b = pb[sel][k]
                iou = L.iou_1toN(b, gb)
                iou[used] = -1
                j = int(np.argmax(iou))
                if iou[j] >= 0.5:
                    used[j] = True
                    hit[c] += 1
    return hit, tot

base = None
for V in ['baseline', 'distill', 'fuse30', 'fuse40']:
    p = 'work_dirs/ev_%s.pkl' % V
    try:
        h, t = recall(p)
    except Exception as e:
        print(V, 'ERR', e); continue
    if base is None:
        base = (h, t)
    print('%-9s 总检出 %4d/%-4d = %.3f' % (V, sum(h.values()), sum(t.values()),
                                          sum(h.values()) / max(sum(t.values()), 1)))
print()
print('%-10s %6s %10s %10s %10s %10s' % ('类别', 'GT数', 'baseline', 'distill', 'fuse30', 'fuse40'))
for c in sorted(names):
    row = []
    for V in ['baseline', 'distill', 'fuse30', 'fuse40']:
        try:
            h, t = recall('work_dirs/ev_%s.pkl' % V)
            row.append('%.3f(%d/%d)' % (h[c] / max(t[c], 1), h[c], t[c]))
        except Exception:
            row.append('  -  ')
    print('%-10s %6d %10s %10s %10s %10s' % (names[c], base[1][c], row[0], row[1], row[2], row[3]))
PY
echo "DISTILL_EVAL_DONE"

# -------------------------------------------------------------
# 五指标评估：P / R / F1 / mAP@0.5 / mAP@0.5:0.95
#
# 关键口径（与宝宝对齐）：
#   * P（精确率）最重要，目标 >= 0.95
#   * P/R/F1 在严格 @IoU=0.5:0.95 口径下计算（10 个 IoU 点 0.5..0.95 的均值）
#   * mAP@0.5 与 mAP@0.5:0.95 用 pycocotools 标准计算
#   * 在 best-F1 工作点出【逐类明细表】，外加整体关键工作点
#
# 重要：DINO 的 test_cfg 在本项目里只有 max_per_img=300（无 score_thr / 无 nms），
# 因此 test.py --out 导出的 pred_instances 是全部 300 个 query（含背景 query），
# 未过滤未去重。这里在评估前对每 (img,cat) 做 NMS 去重（iou=NMS_IOU），
# 以反映真实部署后处理，避免重复预测把 P 压到 0。
#
# 输入：
#   argv[1] = test 集预测 raw.bbox.json（由 convert_pkl_to_coco.py 从 test.py --out 的 pkl 转换）
#   argv[2] = GT 标注 json（默认 instances_test.json）
#   argv[3] = P 目标（默认 0.95）
#
# 用法（fabric_dino/ 下）：
#   PYTHONPATH=D:/dino/fabric_dino python scripts/eval_five_metrics.py \
#       work_dirs/dino_fabric_ft/raw.bbox.json \
#       data/fabric_scratch/annotations/instances_test.json 0.95
# -------------------------------------------------------------
import json
import sys
from collections import defaultdict

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

P_TARGET = float(sys.argv[3]) if len(sys.argv) > 3 else 0.95
PRED = sys.argv[1]
GT = sys.argv[2] if len(sys.argv) > 2 else \
    r'D:\dino\fabric_dino\data\fabric_scratch\annotations\instances_test.json'
IOU_LIST = np.linspace(0.5, 0.95, 10)   # 严格口径：10 个 IoU 点
NMS_IOU = 0.7                           # DINO 标准 NMS 去重 IoU

coco_gt = COCO(GT)
with open(PRED, encoding='utf-8') as f:
    preds = json.load(f)
name_of = {c['id']: c['name'] for c in coco_gt.loadCats(coco_gt.getCatIds())}
cat_ids = sorted(name_of.keys())
n_gt = len(coco_gt.anns)
n_gt_by_cid = {cid: sum(1 for a in coco_gt.anns.values()
                        if a['category_id'] == cid and not a.get('iscrowd', 0))
               for cid in cat_ids}

# GT 索引：(img_id, cat_id) -> list of [x,y,w,h]
gt_by = {}
for a in coco_gt.anns.values():
    if a.get('iscrowd', 0):
        continue
    gt_by.setdefault((a['image_id'], a['category_id']), []).append(a['bbox'])


def iou_xywh(b, g):
    dx, dy, dw, dh = b
    gx, gy, gw, gh = g
    ix = max(0.0, min(dx + dw, gx + gw) - max(dx, gx))
    iy = max(0.0, min(dy + dh, gy + gh) - max(dy, gy))
    inter = ix * iy
    union = dw * dh + gw * gh - inter
    return inter / union if union > 0 else 0.0


def nms_xywh(boxes, scores, iou_thr):
    """向量化 greedy NMS，boxes: Nx4 xywh。返回保留索引。"""
    if len(boxes) == 0:
        return []
    boxes = np.asarray(boxes, dtype=float)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores)
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        bi = boxes[i]
        bx1, by1, bx2, by2 = bi[0], bi[1], bi[0] + bi[2], bi[1] + bi[3]
        rx1 = boxes[rest, 0]
        ry1 = boxes[rest, 1]
        rx2 = boxes[rest, 0] + boxes[rest, 2]
        ry2 = boxes[rest, 1] + boxes[rest, 3]
        ix = np.maximum(0.0, np.minimum(bx2, rx2) - np.maximum(bx1, rx1))
        iy = np.maximum(0.0, np.minimum(by2, ry2) - np.maximum(by1, ry1))
        inter = ix * iy
        union = bi[2] * bi[3] + boxes[rest, 2] * boxes[rest, 3] - inter
        ious = inter / np.maximum(union, 1e-9)
        order = rest[ious < iou_thr]
    return keep


# ---- NMS 去重（每 img,cat）----
pred_by = defaultdict(list)
for p in preds:
    pred_by[(p['image_id'], p['category_id'])].append((p['bbox'], p['score']))
raw_n = sum(len(v) for v in pred_by.values())
preds_nms = []
for (img, cat), lst in pred_by.items():
    boxes = [b for b, _ in lst]
    scores = [s for _, s in lst]
    keep = nms_xywh(boxes, scores, NMS_IOU)
    for i in keep:
        preds_nms.append(dict(image_id=img, category_id=cat,
                              bbox=boxes[i], score=float(scores[i])))
preds = preds_nms
print(f'NMS 去重: {raw_n} -> {len(preds)} 框 (iou={NMS_IOU})')

# ---- 全序列按 score 降序累计 TP/FP（每个 IoU 独立 greedy）----
order = sorted(range(len(preds)), key=lambda i: -preds[i]['score'])
scores = np.array([preds[i]['score'] for i in order])
cls_arr = np.array([preds[i]['category_id'] for i in order])
N = len(preds)
K = len(IOU_LIST)
tp_cum = np.zeros((K, N), dtype=np.int64)
fp_cum = np.zeros((K, N), dtype=np.int64)
for ki, iou_thr in enumerate(IOU_LIST):
    used = {}
    for jj, idx in enumerate(order):
        d = preds[idx]
        key = (d['image_id'], d['category_id'])
        best_iou, best_g = 0.0, -1
        for gi, gb in enumerate(gt_by.get(key, [])):
            v = iou_xywh(d['bbox'], gb)
            if v > best_iou:
                best_iou, best_g = v, gi
        if best_iou >= iou_thr and best_g >= 0:
            flags = used.setdefault(key, [False] * len(gt_by.get(key, [])))
            if not flags[best_g]:
                flags[best_g] = True
                tp_cum[ki, jj] = 1
            else:
                fp_cum[ki, jj] = 1
        else:
            fp_cum[ki, jj] = 1

cumtp = np.cumsum(tp_cum, axis=1).astype(float)
cumfp = np.cumsum(fp_cum, axis=1).astype(float)
P = cumtp / (cumtp + cumfp + 1e-12)          # [K, N]
R = cumtp / n_gt
P_strict = P.mean(axis=0)                      # @0.5:0.95 严格口径（10 点均值）
R_strict = R.mean(axis=0)
F1_strict = 2 * P_strict * R_strict / (P_strict + R_strict + 1e-12)


# ---- 在采样阈值上用 COCOeval 计算 mAP@0.5 / mAP@0.5:0.95（整体）----
uniq = np.unique(scores)[::-1]
sample_thr = uniq if len(uniq) <= 30 else uniq[np.linspace(0, len(uniq) - 1, 30).astype(int)]
rows = []
for t in sample_thr:
    keep = scores >= t
    if keep.sum() == 0:
        continue
    filtered = [preds[order[j]] for j in range(N) if keep[j]]
    try:
        dt = coco_gt.loadRes(filtered)
        ev = COCOeval(coco_gt, dt, 'bbox')
        ev.evaluate()
        ev.accumulate()
        p = ev.eval['precision']                # [T,R,K,A,M]
        mAP5095 = float(np.mean(p[p > -1]))
        mAP50 = float(np.mean(p[0][p[0] > -1]))
    except Exception as e:
        print(f'  [warn] COCOeval @thr={t:.3f} failed: {e}')
        mAP50 = mAP5095 = float('nan')
    j = max(0, min(int((scores >= t).sum()) - 1, N - 1))
    rows.append(dict(thr=float(t), P=float(P_strict[j]), R=float(R_strict[j]),
                     F1=float(F1_strict[j]), mAP50=mAP50, mAP5095=mAP5095))
rows.sort(key=lambda r: r['thr'])

best_f1 = max(rows, key=lambda r: r['F1'])
best_m = max(rows, key=lambda r: r['mAP5095'])
maxP = max(rows, key=lambda r: r['P'])


def pr_at(thr):
    """整体严格口径 P/R/F1 @IoU=0.5:0.95 在阈值 thr 处。"""
    j = max(0, min(int((scores >= thr).sum()) - 1, N - 1))
    return P_strict[j], R_strict[j], F1_strict[j]


print(f'\n=== 整体关键工作点 (P 目标={P_TARGET}, 严格@0.5:0.95, NMS iou={NMS_IOU}) ===')
print(f'test 图={len(coco_gt.imgs)}  GT框={n_gt}  预测框(NMS后)={N}')
wp = next((r for r in rows if r['P'] >= P_TARGET), None)
if wp:
    print(f'[达标 P>=0.95 ] thr={wp["thr"]:.3f}  P={wp["P"]:.3f}  R={wp["R"]:.3f}  '
          f'F1={wp["F1"]:.3f}  mAP50={wp["mAP50"]:.3f}  mAP5095={wp["mAP5095"]:.3f}')
else:
    print(f'[未达标] 全阈值最高 P={maxP["P"]:.3f} @thr={maxP["thr"]:.3f} '
          f'(R={maxP["R"]:.3f} F1={maxP["F1"]:.3f} mAP5095={maxP["mAP5095"]:.3f})')
print(f'[best F1     ] thr={best_f1["thr"]:.3f}  P={best_f1["P"]:.3f}  R={best_f1["R"]:.3f}  '
      f'F1={best_f1["F1"]:.3f}  mAP50={best_f1["mAP50"]:.3f}  mAP5095={best_f1["mAP5095"]:.3f}')
print(f'[best mAP    ] thr={best_m["thr"]:.3f}  P={best_m["P"]:.3f}  R={best_m["R"]:.3f}  '
      f'F1={best_m["F1"]:.3f}  mAP50={best_m["mAP50"]:.3f}  mAP5095={best_m["mAP5095"]:.3f}')


# ---- 逐类明细表（在 best-F1 工作点）----
t_focus = best_f1['thr']
print(f'\n=== 逐类明细 (thr={t_focus:.3f}, best-F1 工作点, P/R/F1 @IoU=0.5:0.95 严格口径) ===')
print(f'{"类":10s} {"GT":>4s} {"Pred":>5s} {"TP":>4s} {"P":>7s} {"R":>7s} {"F1":>7s} '
      f'{"mAP50":>8s} {"mAP5095":>9s}')
perclass = {}
for cid in cat_ids:
    nm = name_of[cid]
    m = (cls_arr == cid)
    n_cls = int(m.sum())
    if n_cls > 0:
        class_scores = scores[m]
        js = max(0, min(int((class_scores >= t_focus).sum()) - 1, n_cls - 1))
        tp_c = np.cumsum(tp_cum[:, m], axis=1)
        fp_c = np.cumsum(fp_cum[:, m], axis=1)
        Pc = tp_c[:, js] / (tp_c[:, js] + fp_c[:, js] + 1e-12)
        Rc = tp_c[:, js] / max(n_gt_by_cid[cid], 1)
        tp50 = int(tp_c[0, js])                      # TP 计数取 @IoU=0.5（与「之前」一致）
    else:
        Pc = np.zeros(K); Rc = np.zeros(K); tp50 = 0
    Pcs = float(Pc.mean()); Rcs = float(Rc.mean())
    F1c = 2 * Pcs * Rcs / (Pcs + Rcs + 1e-12)
    # 逐类 mAP 用 COCOeval（只喂该类预测）
    subset_c = [preds[order[j]] for j in range(N)
                if scores[j] >= t_focus and cls_arr[j] == cid]
    if subset_c:
        try:
            dt = coco_gt.loadRes(subset_c)
            ev = COCOeval(coco_gt, dt, 'bbox')
            ev.params.catIds = [cid]                 # 只评这一类，否则会把无预测类拉进均值
            ev.evaluate()
            ev.accumulate()
            p = ev.eval['precision']                 # 此时 K=1
            mAP5095_c = float(np.mean(p[p > -1]))
            mAP50_c = float(np.mean(p[0][p[0] > -1]))
        except Exception:
            mAP50_c = mAP5095_c = float('nan')
    else:
        mAP50_c = mAP5095_c = 0.0
    perclass[nm] = (Pcs, Rcs, F1c, mAP50_c, mAP5095_c)
    flag = '  <== P<0.95' if Pcs < P_TARGET else ''
    print(f'{nm:10s} {n_gt_by_cid[cid]:4d} {n_cls:5d} {tp50:4d} {Pcs:7.3f} {Rcs:7.3f} '
          f'{F1c:7.3f} {mAP50_c:8.3f} {mAP5095_c:9.3f}{flag}')

macroP = np.mean([perclass[c][0] for c in name_of.values()])
macroR = np.mean([perclass[c][1] for c in name_of.values()])
macroF1 = np.mean([perclass[c][2] for c in name_of.values()])
macro50 = np.mean([perclass[c][3] for c in name_of.values()])
macro5095 = np.mean([perclass[c][4] for c in name_of.values()])
print('-' * 66)
print(f'{"宏平均":10s} {n_gt:4d} {N:5d} {"":>4s} {macroP:7.3f} {macroR:7.3f} '
      f'{macroF1:7.3f} {macro50:8.3f} {macro5095:9.3f}')

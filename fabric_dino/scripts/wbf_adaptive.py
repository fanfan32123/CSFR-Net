# -*- coding: utf-8 -*-
"""类别/尺度自适应 WBF 融合 + 类别自适应框校准。

对接《算法改进方案》：
  6.X.3 建立类别和目标尺度自适应的模型融合策略
  6.X.7 采用类别自适应的预测框校准

接口与 scripts/wbf_eval.py 完全兼容：
    python scripts/wbf_adaptive.py <GT.json> <m1/raw.pkl> <m2/raw.pkl> ...
在默认参数下（不设任何新变量）结果应与 wbf_eval.py 一致，便于 A/B 对照。

新增环境变量
------------
W_MODEL       模型整体可靠性 w_m："1.0,0.9,..."（长度=模型数）或 JSON 文件；默认全 1
CLASS_W       类别可靠性 w_c："bd:1.2,wy:0.8" 或 JSON 文件；默认 1
CLASS_IOU     类别专属 WBF 覆盖阈值："bd:0.45" 或 JSON；默认 WBF_IOU
NMS_IOU       模型内同类 NMS 阈值：数字 / 映射 / JSON；默认 0.55（与 wbf_eval.py 一致）
CLASS_SCALE   类别框缩放 alpha_c："bd:0.95" 或 JSON；默认 1
SCALE_WHERE   alpha_c 生效位置：pre(单模型阶段，默认) | mid(WBF 前) | post(融合后)
CLASS_SHIFT   类别中心偏移（cx,cy 像素）："bd:1.5,0" 或 JSON；默认 0
SIZE_W        尺度可靠性 w_s："s:1.0,m:1.0,l:1.0"；默认 1
SIZE_BRK      尺度分界（框短边像素）："48,128"
CONF_SRC      输出分数来源：raw(默认) | weighted
PRE_SCALE     逐模型统一预缩放：数字或逗号分隔列表；默认 1
PER_CLASS_OUT 把逐类 AP50 写成 JSON 的路径
WBF_IOU / WBF_CONF / BOX_SCALE / IMAGE_SUBSET / DUMP_PKL  语义同 wbf_eval.py
"""
import hashlib
import json
import os
import sys

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wbf_lib as L  # noqa: E402

GT = sys.argv[1]
PKLS = sys.argv[2:]

IOU_THR = float(os.environ.get('WBF_IOU', '0.55'))
CONF_TYPE = os.environ.get('WBF_CONF', 'avg')
CONF_SRC = os.environ.get('CONF_SRC', 'raw')
BOX_SCALE = float(os.environ.get('BOX_SCALE', '1.0'))
SUBSET = os.environ.get('IMAGE_SUBSET', 'all')
DUMP_PKL = os.environ.get('DUMP_PKL', '')
PER_CLASS_OUT = os.environ.get('PER_CLASS_OUT', '')
SCALE_WHERE = os.environ.get('SCALE_WHERE', 'pre')
SIZE_BRK = [float(x) for x in os.environ.get('SIZE_BRK', '48,128').split(',')]
SKIP_SINGLES = bool(os.environ.get('SKIP_SINGLES', ''))
W_MODEL_ENV = os.environ.get('W_MODEL', '')


def parse_named(spec):
    """'bd:0.95,wy:0.9' 或 JSON 文件 -> {name: float}"""
    if not spec:
        return {}
    s = str(spec).strip()
    if s.endswith('.json'):
        with open(s, 'r', encoding='utf-8') as f:
            return {str(k): float(v) for k, v in json.load(f).items()}
    if s.startswith('{'):
        return {str(k): float(v) for k, v in json.loads(s).items()}
    out = {}
    for part in s.split(','):
        part = part.strip()
        if not part or ':' not in part:
            continue
        k, v = part.split(':', 1)
        out[k.strip()] = float(v)
    return out


def parse_list(spec, n):
    if not spec:
        return np.ones(n)
    s = str(spec).strip()
    if ',' in s:
        v = [float(x) for x in s.split(',')]
        if len(v) != n:
            raise ValueError('PRE_SCALE 长度 %d != 模型数 %d' % (len(v), n))
        return np.array(v)
    return np.full(n, float(s))


CLASS_W = parse_named(os.environ.get('CLASS_W', ''))
CLASS_IOU = parse_named(os.environ.get('CLASS_IOU', ''))
CLASS_SCALE = parse_named(os.environ.get('CLASS_SCALE', ''))
CLASS_SHIFT = parse_named(os.environ.get('CLASS_SHIFT', ''))
SIZE_W = parse_named(os.environ.get('SIZE_W', ''))

_NMS_SPEC = os.environ.get('NMS_IOU', '')
_IS_MAP = bool(_NMS_SPEC) and (':' in _NMS_SPEC or _NMS_SPEC.endswith('.json') or _NMS_SPEC.startswith('{'))
NMS_IOU_MAP = parse_named(_NMS_SPEC) if _IS_MAP else {}
NMS_IOU_FIX = 0.55 if (not _NMS_SPEC or _IS_MAP) else float(_NMS_SPEC)


def keep_img(iid):
    if SUBSET == 'all':
        return True
    h = int(hashlib.md5(str(iid).encode()).hexdigest(), 16) % 2
    return (h == 0) if SUBSET == 'a' else (h == 1)


cocoGt = COCO(GT)
_cats = sorted(cocoGt.loadCats(cocoGt.getCatIds()), key=lambda c: c['id'])
NAMES = [c['name'] for c in _cats]
CID2NAME = {int(c['id']): c['name'] for c in _cats}


def class_iou(name):
    return float(CLASS_IOU.get(name, IOU_THR))


def nms_iou_for(name):
    if name in NMS_IOU_MAP:
        return float(NMS_IOU_MAP[name])
    return float(NMS_IOU_FIX)


def apply_class_scale(b, l):
    if not CLASS_SCALE:
        return b
    out = np.asarray(b, dtype=np.float64).copy()
    for c in np.unique(l):
        name = CID2NAME.get(int(c), str(c))
        a = CLASS_SCALE.get(name, 1.0)
        sh = CLASS_SHIFT.get(name, 0.0)
        if a == 1.0 and sh == 0.0:
            continue
        m = l == c
        nb = L.scale_boxes(out[m], a)
        out[m] = L.shift_center(nb, sh, sh)
    return out


_LOAD_CACHE = {}


def load_cached(p):
    """pkl 只反序列化一次（原 wbf_eval.py 每调用一次 fuse 就重载一遍，占了大头开销）"""
    if p not in _LOAD_CACHE:
        _LOAD_CACHE[p] = L.load(p)
    return _LOAD_CACHE[p]


def fuse(pkl_list, w_model=None):
    """返回标准 COCO detection 列表"""
    per = [load_cached(p) for p in pkl_list]
    n_models = len(per)
    if w_model is None:
        w_model = np.ones(n_models)
    pre_scale = parse_list(os.environ.get('PRE_SCALE', '1.0'), n_models)

    ids = [i for i in sorted(set().union(*[set(d.keys()) for d in per])) if keep_img(i)]
    out = []
    for iid in ids:
        Bs, Ss, Ls, Ms = [], [], [], []
        for mi, d in enumerate(per):
            if iid not in d:
                continue
            b, s, l = d[iid]
            if len(b) == 0:
                continue
            b = np.asarray(b, dtype=np.float64)
            # (1) 单模型阶段的类别自适应校准
            if SCALE_WHERE == 'pre':
                b = apply_class_scale(b, l)
            # (2) 逐模型统一预缩放（与 wbf_eval.py 一致）
            if pre_scale[mi] != 1.0:
                b = L.scale_boxes(b, float(pre_scale[mi]))
            # (3) 模型内同类 NMS
            for c in np.unique(l):
                m = l == c
                name = CID2NAME.get(int(c), str(c))
                cb, cs = L.nms_class_all(b[m], s[m], nms_iou_for(name))
                if len(cb):
                    Bs.append(cb)
                    Ss.append(cs)
                    Ls.append(np.full(len(cb), c))
                    Ms.append(np.full(len(cb), mi))
        if not Bs:
            continue
        B = np.concatenate(Bs)
        S = np.concatenate(Ss)
        Lb = np.concatenate(Ls)
        M = np.concatenate(Ms)
        fb, fs, fl = [], [], []
        for c in np.unique(Lb):
            m = Lb == c
            cb, cs, cm = B[m], S[m], M[m]
            name = CID2NAME.get(int(c), str(c))
            if SCALE_WHERE == 'mid':
                cb = apply_class_scale(cb, np.full(len(cb), c))
            # w_{m,c,s} = w_m * w_c * w_s，再乘原始分数作为融合权重
            w = cs * w_model[cm] * CLASS_W.get(name, 1.0) * L.size_weight(cb, SIZE_W, SIZE_BRK)
            ob, osc = L.wbf_weighted(cb, cs, w, n_models, class_iou(name),
                                     CONF_TYPE, CONF_SRC)
            if len(ob) == 0:
                continue
            if SCALE_WHERE == 'post':
                ob = apply_class_scale(ob, np.full(len(ob), c))
            fb.append(ob)
            fs.append(osc)
            fl.append(np.full(len(ob), c))
        if not fb:
            continue
        fb = np.concatenate(fb)
        fs = np.concatenate(fs)
        fl = np.concatenate(fl)
        for (x1, y1, x2, y2), sc, lb in zip(fb, fs, fl):
            if BOX_SCALE != 1.0:   # 兼容 wbf_eval.py 的全局融合后缩放
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                x1, x2 = cx - (cx - x1) * BOX_SCALE, cx + (x2 - cx) * BOX_SCALE
                y1, y2 = cy - (cy - y1) * BOX_SCALE, cy + (y2 - cy) * BOX_SCALE
            out.append(dict(image_id=int(iid), category_id=int(lb),
                            bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                            score=float(sc)))
    return out


def evaluate(dt, tag):
    if not dt:
        return None, 0.0
    cocoDt = cocoGt.loadRes(dt)
    e = COCOeval(cocoGt, cocoDt, 'bbox')
    e.evaluate()
    e.accumulate()
    e.summarize()
    ap50 = {}
    cids = sorted(cocoGt.getCatIds())
    for k, c in enumerate(cids):
        pr = e.eval['precision'][0, :, k, 0, 2]
        ap50[int(c)] = float(np.mean(pr[pr > -1])) if (pr > -1).any() else 0.0
    macro = float(np.mean(list(ap50.values())))
    print("[%s] mAP(50-95)=%.4f  macro mAP50=%.4f" % (tag, e.stats[0], macro), flush=True)
    return ap50, macro


def describe():
    print("自适应 WBF 配置：")
    print("  WBF_IOU=%.2f  CONF=%s/%s  NMS_IOU=%s  subset=%s  where=%s"
          % (IOU_THR, CONF_TYPE, CONF_SRC,
             ("map" if NMS_IOU_MAP else "%.2f" % NMS_IOU_FIX), SUBSET, SCALE_WHERE))
    for nm, d in (('W_MODEL', None), ('CLASS_W', CLASS_W), ('CLASS_IOU', CLASS_IOU),
                  ('CLASS_SCALE', CLASS_SCALE), ('CLASS_SHIFT', CLASS_SHIFT), ('SIZE_W', SIZE_W)):
        if d:
            print("  %-11s %s" % (nm, json.dumps(d, ensure_ascii=False)))


if __name__ == '__main__':
    rel = [os.path.basename(os.path.dirname(p)) for p in PKLS]
    w_model = parse_list(W_MODEL_ENV, len(PKLS)) if W_MODEL_ENV else None
    wv = w_model if w_model is not None else np.ones(len(PKLS))
    print("融合 %d 份（自适应 WBF）：" % len(PKLS))
    for r, x in zip(rel, wv):
        print("   - %-22s w_m=%.3f" % (r, x))
    describe()
    print()

    singles = {}
    if not SKIP_SINGLES:
        for p, r in zip(PKLS, rel):
            _, m = evaluate(fuse([p]), r)
            singles[r] = m

    ap, macro = evaluate(fuse(PKLS, w_model), "自适应WBF")
    print()
    print("=" * 62)
    if singles:
        print("单模型:  " + "  ".join("%s=%.4f" % (k, v) for k, v in singles.items()))
        print("自适应WBF: %.4f    (最高单模型 %.4f, +%.4f)"
              % (macro, max(singles.values()), macro - max(singles.values())))
    else:
        print("自适应WBF: %.4f" % macro)
    if ap:
        print()
        print("逐类 mAP50:")
        for k in sorted(ap):
            print("  %-10s %.4f" % (CID2NAME.get(k, k), ap[k]))
    if PER_CLASS_OUT and ap:
        with open(PER_CLASS_OUT, 'w', encoding='utf-8') as f:
            json.dump({CID2NAME.get(k, str(k)): ap[k] for k in ap}, f,
                      ensure_ascii=False, indent=2)
        print("逐类结果已写出：%s" % PER_CLASS_OUT)
    if DUMP_PKL:
        n_img, n_box = L.dump_preds(fuse(PKLS, w_model), DUMP_PKL)
        print("融合结果已导出：%s（%d 张图 / %d 框）" % (DUMP_PKL, n_img, n_box))
    print("WBF_DONE")

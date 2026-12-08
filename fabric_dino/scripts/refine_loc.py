# -*- coding: utf-8 -*-
"""6.X.1 小目标局部精修：两阶段「粗检测 + 局部重定位」。

问题
----
bd 类测试集标注框短边中位数 11.4px、heidian 11px。整图检测器即使以 1024 输入，
这些目标也只有约 5~7px，低于 stride=8 特征层的有效表达尺度，
因此模型往往「类别判对了，框却不够准」——loc_error_analysis.py 显示
bd(XS 档) 的中心误差 σ≈0.24·√A ≈ 2.5px，而 IoU0.5 只容忍约 1.9px。

本脚本的做法
------------
第一阶段沿用现有全图检测 / WBF 融合结果作为候选框；
第二阶段只用原图高分辨率局部信息做**二次回归**：
    输入  以候选框为中心、边长 = max(w,h)*roi_k 的 2048 原图裁剪，resize 到 size²
    输出  (dx, dy, log dw, log dh)   —— 不含分类，只做定位
关键差异：网络看到的是 2048 原图里 11px 的真实目标（放大到约 38px），
而整图检测器只看到 1024 下被降采样过的 5.5px。

子命令
------
  prep   把训练集小目标 GT 裁成 patch 缓存（避免训练时反复读 12MB 大图）
  train  训练重定位网络
  apply  在检测结果上应用精修，输出新 pkl
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pycocotools.coco import COCO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wbf_lib as L  # noqa: E402


# --------------------------------------------------------------------------
def read_img(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.uint8)


def crop_roi(img, cx, cy, side):
    """以 (cx,cy) 为中心裁 side×side（越界用边缘填充）"""
    side = int(round(side))
    h, w = img.shape[:2]
    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    x1, y1 = x0 + side, y0 + side
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x1 - w), max(0, y1 - h)
    x0c, y0c = max(0, x0), max(0, y0)
    x1c, y1c = min(w, x1), min(h, y1)
    roi = img[y0c:y1c, x0c:x1c]
    if pl or pt or pr or pb:
        roi = np.pad(roi, ((pt, pb), (pl, pr), (0, 0)), mode='edge')
    if roi.shape[0] != side or roi.shape[1] != side:
        roi = np.pad(roi, ((0, max(0, side - roi.shape[0])),
                           (0, max(0, side - roi.shape[1])), (0, 0)), mode='edge')
    return roi


def to_tensor(roi, size):
    im = Image.fromarray(roi).resize((size, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))


class Refine(nn.Module):
    """轻量重定位网络：输出 (dx, dy, log dw, log dh)"""

    def __init__(self, ch=32):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.f = nn.Sequential(blk(3, ch), blk(ch, ch * 2), blk(ch * 2, ch * 2),
                               blk(ch * 2, ch * 4), nn.AdaptiveAvgPool2d(3))
        self.h = nn.Sequential(nn.Flatten(), nn.Linear(ch * 4 * 9, 128),
                               nn.ReLU(inplace=True), nn.Linear(128, 4))

    def forward(self, x):
        return self.h(self.f(x))


# --------------------------------------------------------------------------
def cmd_prep(a):
    coco = COCO(a.ann)
    id2file = {i['id']: i['file_name'] for i in coco.loadImgs(coco.getImgIds())}
    P, B = [], []
    n_img = 0
    for iid in sorted(id2file):
        gts = [x for x in coco.loadAnns(coco.getAnnIds(imgIds=[iid]))
               if not x.get('iscrowd', 0) and max(x['bbox'][2], x['bbox'][3]) <= a.max_hv]
        if not gts:
            continue
        img = read_img(os.path.join(a.imgdir, id2file[iid]))
        n_img += 1
        for x in gts:
            bx, by, bw, bh = x['bbox']
            P.append(crop_roi(img, bx + bw / 2.0, by + bh / 2.0, a.patch))
            B.append([bw, bh])
    P = np.asarray(P, dtype=np.uint8)
    B = np.asarray(B, dtype=np.float32)
    np.save(a.cache + '.npy', P)
    np.save(a.cache + '_boxes.npy', B)
    print("prep 完成：%d 张图 / %d 个小目标 patch（max(w,h)<=%.0fpx，patch=%d）"
          % (n_img, len(B), a.max_hv, a.patch))
    print("  缓存：%s.npy  %.1f MB" % (a.cache, P.nbytes / 1e6))
    if len(B):
        print("  短边分布：中位数 %.1f px，p10=%.1f p90=%.1f"
              % (np.median(np.minimum(B[:, 0], B[:, 1])),
                 np.percentile(np.minimum(B[:, 0], B[:, 1]), 10),
                 np.percentile(np.minimum(B[:, 0], B[:, 1]), 90)))


def cmd_train(a):
    P = np.load(a.cache + '.npy', mmap_mode='r')
    B = np.load(a.cache + '_boxes.npy')
    print("训练样本 %d 个（每个 %d 次扰动采样）" % (len(B), a.reps))
    rng = np.random.default_rng(a.seed)
    net = Refine(a.ch).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    R = a.patch / 2.0

    steps = 0
    for ep in range(a.epochs):
        idx = rng.permutation(len(B))
        tot, nb = 0.0, 0
        for s0 in range(0, len(idx), a.batch):
            chunk = idx[s0:s0 + a.batch]
            xs, ys = [], []
            for i in chunk:
                for _ in range(a.reps):
                    gw, gh = float(B[i, 0]), float(B[i, 1])
                    gcx, gcy = R, R                      # GT 恒在 patch 中心
                    sc = max(gw, gh)
                    dcx = rng.uniform(-a.jit_c, a.jit_c) * sc
                    dcy = rng.uniform(-a.jit_c, a.jit_c) * sc
                    sw = float(np.exp(rng.normal(0, a.jit_s)))
                    sh = float(np.exp(rng.normal(0, a.jit_s)))
                    pw, ph = gw * sw, gh * sh
                    pcx, pcy = gcx + dcx, gcy + dcy
                    side = max(pw, ph) * a.roi_k
                    roi = crop_roi(np.asarray(P[i]), pcx, pcy, side)
                    xs.append(to_tensor(roi, a.size))
                    ys.append([(gcx - pcx) / side, (gcy - pcy) / side,
                               float(np.log(gw / max(pw, 1e-3))),
                               float(np.log(gh / max(ph, 1e-3)))])
            x = torch.stack(xs).cuda()
            y = torch.tensor(ys, dtype=torch.float32).cuda()
            pred = net(x)
            w = torch.tensor([a.wc, a.wc, a.ws, a.ws], dtype=torch.float32).cuda()
            loss = (torch.nn.functional.smooth_l1_loss(pred, y, reduction='none') * w).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
            steps += 1
        sched.step()
        print("  epoch %2d/%d  loss=%.5f  lr=%.2e" % (ep + 1, a.epochs, tot / max(nb, 1),
                                                      sched.get_last_lr()[0]), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(net.state_dict(), a.out)
    print("模型已保存：%s" % a.out)


def cmd_train2(a):
    """真实尺度版训练：直接读原图，不限制目标尺寸，扰动范围覆盖真实检测误差。

    与 cmd_train 的区别：cmd_train 只在小目标（<=48px）patch 上、窄扰动下训练，
    学到的是「小框附近微调」，一旦输入框比 GT 大很多就失效。
    本模式覆盖 max(w,h) <= max_hv 的全部目标，并用宽扰动模拟
    「检测器把目标框大了 2~3 倍」这类真实失败模式。
    """
    coco = COCO(a.ann)
    id2file = {i['id']: i['file_name'] for i in coco.loadImgs(coco.getImgIds())}
    items = {}
    for iid in sorted(id2file):
        sel = [x for x in coco.loadAnns(coco.getAnnIds(imgIds=[iid]))
               if not x.get('iscrowd', 0) and max(x['bbox'][2], x['bbox'][3]) <= a.max_hv]
        if sel:
            items[iid] = [(float(x['bbox'][0]), float(x['bbox'][1]),
                           float(x['bbox'][2]), float(x['bbox'][3])) for x in sel]
    n_box = sum(len(v) for v in items.values())
    print("train2: %d 张图 / %d 个框（max(w,h)<=%.0fpx），每框 %d 次采样"
          % (len(items), n_box, a.max_hv, a.reps), flush=True)

    net = Refine(a.ch).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    rng = np.random.default_rng(a.seed)
    ids = list(items)

    for ep in range(a.epochs):
        rng.shuffle(ids)
        path = 0
        bx, by = [], []
        tot, nb = 0.0, 0
        for iid in ids:
            img = read_img(os.path.join(a.imgdir, id2file[iid]))
            for (bx0, by0, bw, bh) in items[iid]:
                gcx, gcy = bx0 + bw / 2.0, by0 + bh / 2.0
                for _ in range(a.reps):
                    sc = max(bw, bh)
                    dcx = rng.uniform(-a.jit_c, a.jit_c) * sc
                    dcy = rng.uniform(-a.jit_c, a.jit_c) * sc
                    sw = float(np.exp(rng.normal(0, a.jit_s)))
                    sh = float(np.exp(rng.normal(0, a.jit_s)))
                    pw_, ph_ = bw * sw, bh * sh
                    pcx, pcy = gcx + dcx, gcy + dcy
                    side = max(pw_, ph_) * a.roi_k
                    if side < 8 or side > 1200:
                        continue
                    roi = crop_roi(img, pcx, pcy, side)
                    bx.append(to_tensor(roi, a.size))
                    by.append([(gcx - pcx) / side, (gcy - pcy) / side,
                               float(np.log(bw / max(pw_, 1e-3))),
                               float(np.log(bh / max(ph_, 1e-3)))])
                    if len(bx) >= a.batch:
                        tot += _step(net, opt, bx, by, a)
                        nb += 1
                        bx, by = [], []
            path += 1
        if bx:
            tot += _step(net, opt, bx, by, a)
            nb += 1
        sched.step()
        print("  epoch %2d/%d  loss=%.5f  lr=%.2e  (%d 步)"
              % (ep + 1, a.epochs, tot / max(nb, 1), sched.get_last_lr()[0], nb), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(net.state_dict(), a.out)
    print("模型已保存：%s" % a.out)


def _step(net, opt, bx, by, a):
    x = torch.stack(bx).cuda()
    y = torch.tensor(by, dtype=torch.float32).cuda()
    pred = net(x)
    w = torch.tensor([a.wc, a.wc, a.ws, a.ws], dtype=torch.float32).cuda()
    loss = (torch.nn.functional.smooth_l1_loss(pred, y, reduction='none') * w).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    return float(loss)


def cmd_apply(a):
    from collections import Counter
    net = Refine(a.ch)
    net.load_state_dict(torch.load(a.model, map_location='cpu'))
    net.eval().cuda()
    coco = COCO(a.gt)
    id2file = {i['id']: i['file_name'] for i in coco.loadImgs(coco.getImgIds())}
    cid2name = {int(c['id']): c['name'] for c in coco.loadCats(coco.getCatIds())}
    name2cid = {v: k for k, v in cid2name.items()}
    # --classes 传的是类别名，这里换成 id 再做比较
    keep_cls = ({name2cid[x] for x in a.classes if x in name2cid} if a.classes else None)
    preds = L.load(a.pkl)
    n_fix, n_tot = 0, 0
    cnt = Counter()
    tot_cls = Counter()
    out = []
    for iid in sorted(preds):
        b, s, l = preds[iid]
        img = None
        boxes = []
        for k in range(len(b)):
            x1, y1, x2, y2 = [float(v) for v in b[k]]
            w, h = x2 - x1, y2 - y1
            mx = max(w, h)
            do = (a.min_hv <= mx <= a.max_hv)
            if keep_cls is not None:
                do = do and (int(l[k]) in keep_cls)
            n_tot += 1
            nm = cid2name.get(int(l[k]), str(int(l[k])))
            tot_cls[nm] += 1
            if not do:
                boxes.append([x1, y1, x2, y2])
                continue
            cnt[nm] += 1
            if img is None:
                img = read_img(os.path.join(a.imgdir, id2file[iid]))
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            side = mx * a.roi_k
            roi = crop_roi(img, cx, cy, side)
            t = to_tensor(roi, a.size).unsqueeze(0).cuda()
            with torch.no_grad():
                d = net(t)[0].cpu().numpy()
            ncx = cx + float(d[0]) * side
            ncy = cy + float(d[1]) * side
            nw = w * float(np.exp(np.clip(d[2], -a.max_log, a.max_log)))
            nh = h * float(np.exp(np.clip(d[3], -a.max_log, a.max_log)))
            ncx = (1 - a.alpha) * cx + a.alpha * ncx
            ncy = (1 - a.alpha) * cy + a.alpha * ncy
            nw = (1 - a.alpha) * w + a.alpha * nw
            nh = (1 - a.alpha) * h + a.alpha * nh
            nw = float(np.clip(nw, w * 0.5, w * 2.0))
            nh = float(np.clip(nh, h * 0.5, h * 2.0))
            boxes.append([ncx - nw / 2, ncy - nh / 2, ncx + nw / 2, ncy + nh / 2])
            n_fix += 1
        boxes = np.asarray(boxes, dtype=np.float64) if boxes else np.zeros((0, 4))
        for k in range(len(boxes)):
            out.append(dict(image_id=int(iid), category_id=int(l[k]),
                            bbox=[float(boxes[k, 0]), float(boxes[k, 1]),
                                  float(boxes[k, 2] - boxes[k, 0]),
                                  float(boxes[k, 3] - boxes[k, 1])],
                            score=float(s[k])))
    L.dump_preds(out, a.out)
    print("精修完成：%d/%d 个框被调整（alpha=%.2f, 尺寸区间 [%.0f, %.0f]px）"
          % (n_fix, n_tot, a.alpha, a.min_hv, a.max_hv))
    print("  各类预测框总数 / 被精修数：")
    for nm in sorted(tot_cls, key=lambda x: -tot_cls[x]):
        print("    %-10s %6d / %6d" % (nm, tot_cls[nm], cnt[nm]))
    print("输出：%s" % a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('prep')
    p.add_argument('--ann', required=True)
    p.add_argument('--imgdir', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--max-hv', type=float, default=48.0)
    p.add_argument('--patch', type=int, default=224)
    p.set_defaults(fn=cmd_prep)

    p = sub.add_parser('train')
    p.add_argument('--cache', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--patch', type=int, default=224)
    p.add_argument('--size', type=int, default=96)
    p.add_argument('--roi-k', type=float, default=2.5)
    p.add_argument('--ch', type=int, default=32)
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--reps', type=int, default=3)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--jit-c', type=float, default=0.30)
    p.add_argument('--jit-s', type=float, default=0.30)
    p.add_argument('--wc', type=float, default=4.0)
    p.add_argument('--ws', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=0)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser('train2')
    p.add_argument('--ann', required=True)
    p.add_argument('--imgdir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--max-hv', type=float, default=128.0)
    p.add_argument('--size', type=int, default=96)
    p.add_argument('--roi-k', type=float, default=2.5)
    p.add_argument('--ch', type=int, default=32)
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--reps', type=int, default=2)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--jit-c', type=float, default=0.55)
    p.add_argument('--jit-s', type=float, default=0.75)
    p.add_argument('--wc', type=float, default=4.0)
    p.add_argument('--ws', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=0)
    p.set_defaults(fn=cmd_train2)

    p = sub.add_parser('apply')
    p.add_argument('--gt', required=True)
    p.add_argument('--pkl', required=True)
    p.add_argument('--imgdir', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--classes', nargs='*', default=None)
    p.add_argument('--min-hv', type=float, default=2.0)
    p.add_argument('--max-hv', type=float, default=48.0)
    p.add_argument('--roi-k', type=float, default=2.5)
    p.add_argument('--size', type=int, default=96)
    p.add_argument('--ch', type=int, default=32)
    p.add_argument('--alpha', type=float, default=1.0)
    p.add_argument('--max-log', type=float, default=0.7)
    p.set_defaults(fn=cmd_apply)

    args = ap.parse_args()
    args.fn(args)


if __name__ == '__main__':
    main()

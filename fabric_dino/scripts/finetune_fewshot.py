#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
few-shot 快速微调入口（赛题第 3 项：1/3/5/10-shot 平均检出率）

思路：不动架构，只用少量新样本对已训好的模型做低学习率微调。
      这是「在仅使用新样本的基础上快速迭代老模型」的最直接实现。

用法：
    python finetune_fewshot.py \
        --base /path/to/best.pt \
        --data /path/to/1shot/data.yaml \
        --epochs 80 --out runs_fs/1shot

现场若给的是别的格式，只要整理成 YOLO 目录结构 + data.yaml 即可（见下）：

    <dataset>/
      images/train/*.jpg      labels/train/*.txt
      images/val/*.jpg        labels/val/*.txt
      data.yaml   # path / train / val / nc / names

label 每行：class_id cx cy w h（归一化到 0~1）
"""
import argparse
import os
import sys


def main():
    ap = argparse.ArgumentParser(description="few-shot 快速微调")
    ap.add_argument('--base', required=True, help='基础权重（老模型）')
    ap.add_argument('--data', required=True, help='K-shot 数据集 data.yaml')
    ap.add_argument('--out', required=True, help='输出目录')
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--imgsz', type=int, default=1024)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr0', type=float, default=0.001, help='初始学习率（few-shot 要低）')
    ap.add_argument('--freeze', type=int, default=0, help='冻结前 N 层（样本极少时建议 10）')
    ap.add_argument('--device', default='0')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as e:
        print("缺少依赖：%s\n请先 pip install ultralytics" % e)
        sys.exit(1)

    if not os.path.exists(args.data):
        print("找不到数据配置：%s" % args.data)
        sys.exit(1)

    print("=" * 60)
    print("few-shot 微调")
    print("  基础权重 : %s" % args.base)
    print("  K-shot 数据: %s" % args.data)
    print("  轮数/尺寸 : %d epochs @ %d" % (args.epochs, args.imgsz))
    print("  学习率    : %g   冻结层: %d" % (args.lr0, args.freeze))
    print("=" * 60)

    model = YOLO(args.base)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        lrf=0.01,
        freeze=args.freeze,
        device=args.device,
        seed=args.seed,
        project=os.path.dirname(os.path.abspath(args.out)),
        name=os.path.basename(os.path.abspath(args.out)),
        exist_ok=True,
        # few-shot 必须关掉强几何/拼接增强，否则十几张图会被过度变形
        mosaic=0.0,
        close_mosaic=0,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.3,
        workers=4,
        val=True,
        plots=False,
        verbose=True,
    )

    best = os.path.join(args.out, 'weights', 'best.pt')
    print()
    print("微调完成。最优权重：%s" % best)
    if os.path.exists(best):
        m = YOLO(best)
        r = m.val(data=args.data, imgsz=args.imgsz, device=args.device, verbose=False)
        print("  验证集 mAP50    = %.4f" % r.box.map50)
        print("  验证集 mAP50-95 = %.4f" % r.box.map)
    else:
        print("警告：未找到 best.pt，请检查输出目录")


if __name__ == '__main__':
    main()

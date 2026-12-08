#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Parse-only validation of a DINO config (no mmcv/mmdet import needed).

Verifies: config parses, _base_ merges, and the 8GB / oversampling fields
are correctly set. Run it with the config placed inside an mmdet configs
tree so _base_ paths resolve.
"""
import os
import sys

from mmengine import Config


def main():
    cfg_path = sys.argv[1]
    cfg = Config.fromfile(cfg_path)
    print("[OK] config parsed + _base_ merged:", os.path.basename(cfg_path))
    print("  num_classes        =", cfg.model.bbox_head.num_classes)
    print("  num_queries        =", cfg.model.get('num_queries'))
    print("  backbone.with_cp   =", cfg.model.backbone.get('with_cp'))
    print("  train batch_size   =", cfg.train_dataloader.batch_size)
    print("  sampler.type       =", cfg.train_dataloader.sampler.type)
    print("  sampler.repeat_thr =", cfg.train_dataloader.sampler.repeat_thr)
    print("  auto_scale_lr      =", cfg.auto_scale_lr)
    print("  max_epochs         =", cfg.train_cfg.max_epochs)
    print("  data_root          =", cfg.data_root)
    print("  train ann_file     =", cfg.train_dataloader.dataset.ann_file)
    print("  val ann_file       =", cfg.val_dataloader.dataset.ann_file)
    print("  load_from          =", cfg.get('load_from'))

    assert cfg.model.bbox_head.num_classes == 17
    assert cfg.train_dataloader.batch_size == 1
    assert cfg.train_dataloader.sampler.type == 'ClassAwareSampler'
    print("ALL PARSE CHECKS PASSED")


if __name__ == "__main__":
    main()

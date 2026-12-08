#!/bin/bash
cd /data/anonym1/yf/fabric/fabric_dino
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=/data/anonym1/yf/fabric/fabric_dino
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
CFG=mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v26_2048.py
CK=work_dirs/dino_fabric_v26_2048/best_coco_bbox_mAP_50_epoch_9.pth

run_one () {
  S=$1
  G=$2
  mkdir -p work_dirs/test_v26_s$S
  echo "### v26 @$S on GPU$G  $(date +%T)"
  CUDA_VISIBLE_DEVICES=$G $PY -u _test_safe.py $CFG $CK \
    --work-dir work_dirs/test_v26_s$S --out work_dirs/test_v26_s$S/raw.pkl \
    --cfg-options test_dataloader.dataset.pipeline.1.scale="($S,$S)" 2>&1 \
    | grep -E "copypaste" | sed 's/^.*INFO - //'
}

run_one 2048 3
run_one 1792 3
run_one 1536 3
echo V26DONE

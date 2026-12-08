#!/bin/bash
# 6.X.5 尺度增广训练（VARIANT=scalewy）
cd /data/anonym1/yf/fabric/fabric_dino || exit 1
export VARIANT=scalewy
export GPUID=3
setsid nohup /data/anonym1/anaconda3/envs/yolo26_env/bin/python -u train_clean_one.py \
  > work_dirs/train_scalewy.log 2>&1 < /dev/null &
echo "launched scalewy training, pid $!"

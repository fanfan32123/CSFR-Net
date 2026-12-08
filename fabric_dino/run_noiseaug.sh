#!/bin/bash
# 噪声增强实验：同一份数据、两个随机种子，用于与 baseline 的双种子结果对比
cd /data/anonym1/yf/fabric/fabric_dino || exit 1
PYT=/data/anonym1/anaconda3/envs/yolo26_env/bin/python

run() {
  local seed=$1 gpu=$2
  VARIANT=noiseaug GPUID=$gpu SEED=$seed setsid nohup $PYT -u train_clean_seed.py \
    > "work_dirs/train_noiseaug_s${seed}.log" 2>&1 < /dev/null &
  echo "launched noiseaug seed=${seed} on GPU${gpu}, pid $!"
}

run 0 4
sleep 5
run 1 5
echo "两路噪声增强训练已启动"

#!/bin/bash
# 复现验证：同一份数据、换随机种子重跑，量化单次训练的噪声水平
# 用途：判断 scalewy 的 +3.5 点 F1 是真信号还是训练方差
cd /data/anonym1/yf/fabric/fabric_dino || exit 1
PYT=/data/anonym1/anaconda3/envs/yolo26_env/bin/python

run() {
  local variant=$1 seed=$2 gpu=$3
  VARIANT=$variant GPUID=$gpu SEED=$seed setsid nohup $PYT -u train_clean_seed.py \
    > "work_dirs/train_${variant}_s${seed}.log" 2>&1 < /dev/null &
  echo "launched ${variant} seed=${seed} on GPU${gpu}, pid $!"
}

run baseline 1 4
sleep 5
run scalewy  1 5
echo "两路复现训练已启动"

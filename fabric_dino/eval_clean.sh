#!/bin/bash
# 干净实验：等两个训练结束后，在官方 test 上做同口径评估并打印对比表
cd /data/anonym1/yf/fabric/fabric_dino
BASE=/data/anonym1/yf/fabric

# 等两个训练进程结束
while pgrep -f "train_clean_one.py" > /dev/null 2>&1; do sleep 60; done
echo "两个训练均结束 $(date '+%H:%M')" >> work_dirs/clean_chain.log

PY_DINO=/data/anonym1/anaconda3/envs/dino-5090/bin/python
PY_YOLO=/data/anonym1/anaconda3/envs/yolo26_env/bin/python
GT=data/fabric_coco_official/annotations/instances_test.json

for V in baseline distill; do
  W=$BASE/runs_clean/$V/weights/best.pt
  [ -f "$W" ] || { echo "$V 没有 best.pt" >> work_dirs/clean_chain.log; continue; }
  CUDA_VISIBLE_DEVICES=1 $PY_YOLO -u scripts/eval_yolo26.py \
    "$W" "$GT" data/fabric_coco_official/test \
    work_dirs/clean_${V}_test.pkl 1024 >> work_dirs/eval_clean_${V}.log 2>&1
  echo "=== $V 赛题指标 ===" >> work_dirs/clean_chain.log
  $PY_DINO -u scripts/sweep_competition_metrics.py \
    work_dirs/clean_${V}_test.pkl "$GT" 2>&1 | grep -E "最佳F1:|最高检出率" >> work_dirs/clean_chain.log
done
echo "评估完成" >> work_dirs/clean_chain.log

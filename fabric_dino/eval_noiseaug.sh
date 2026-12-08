#!/bin/bash
# 噪声增强实验评测：等训练结束后，对 4 个模型（baseline / noiseaug，各 2 个种子）
# 在 clean / noise_15 / noise_30 三种测试条件下做同口径对比
cd /data/anonym1/yf/fabric/fabric_dino || exit 1
PYT=/data/anonym1/anaconda3/envs/yolo26_env/bin/python
G=data/fabric_coco_official/annotations/instances_test.json
IMG=data/fabric_coco_official/test

echo "等待训练结束 ..."
while pgrep -f "train_clean_seed.py" > /dev/null 2>&1; do sleep 30; done
sleep 20
echo "训练结束 $(date +%T)"
echo

for V in baseline baseline_s1 noiseaug_s0 noiseaug_s1; do
  W=/data/anonym1/yf/fabric/runs_clean/$V/weights/best.pt
  [ -f "$W" ] || { echo "[$V] 无权重，跳过"; continue; }
  if [ ! -f work_dirs/rob_$V/rob_noise_30.pkl ]; then
    echo "[$V] 推理 clean / noise_15 / noise_30 ..."
    ROB_CONDS=clean,noise_15,noise_30 CUDA_VISIBLE_DEVICES=3 $PYT -u scripts/robustness_eval.py \
      "$W" "$G" "$IMG" work_dirs/rob_$V 1024 > /dev/null 2>&1
  fi
done

for COND in clean noise_15 noise_30; do
  echo
  echo "==================== 测试条件：$COND ===================="
  for V in baseline baseline_s1 noiseaug_s0 noiseaug_s1; do
    P=work_dirs/rob_$V/rob_$COND.pkl
    [ -f "$P" ] || continue
    echo -n "$(printf %-13s $V) "
    $PYT -u scripts/sweep_competition_metrics.py "$P" "$G" 2>&1 | grep "最佳F1" | sed "s/最佳F1: //"
  done
done
echo
echo "==================== 图像级检出率（IoU≥0.5） ===================="
PYD=/data/anonym1/anaconda3/envs/dino-5090/bin/python
for COND in clean noise_30; do
  echo "--- $COND ---"
  for V in baseline noiseaug_s0 noiseaug_s1; do
    P=work_dirs/rob_$V/rob_$COND.pkl
    [ -f "$P" ] || continue
    echo -n "$(printf %-13s $V) "
    $PYD -u scripts/metric_variants.py "$G" "$P" 0.05 2>&1 | sed -n '5p'
  done
done
echo NOISEAUG_EVAL_DONE

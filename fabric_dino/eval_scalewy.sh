#!/bin/bash
# 6.X.5 Step：等 scalewy（wy 尺度增广）训练结束后，与 baseline 做同口径对比
cd /data/anonym1/yf/fabric/fabric_dino || exit 1
PYT=/data/anonym1/anaconda3/envs/yolo26_env/bin/python
PYD=/data/anonym1/anaconda3/envs/dino-5090/bin/python
G=data/fabric_coco_official/annotations/instances_test.json
IMG=data/fabric_coco_official/test

echo "等待训练结束 ..."
while pgrep -f "train_clean_one.py" > /dev/null 2>&1; do sleep 30; done
sleep 20
echo "训练结束 $(date +%T)"
echo

for V in baseline scalewy; do
  W=/data/anonym1/yf/fabric/runs_clean/$V/weights/best.pt
  if [ ! -f "$W" ]; then echo "[$V] 无权重，跳过"; continue; fi
  if [ ! -f work_dirs/ev_$V.pkl ]; then
    echo "[$V] 推理中 ..."
    CUDA_VISIBLE_DEVICES=3 $PYT -u scripts/eval_yolo26.py "$W" "$G" "$IMG" \
      work_dirs/ev_$V.pkl 1024 > /dev/null 2>&1
  fi
  echo -n "$V  "
  $PYT -u scripts/sweep_competition_metrics.py work_dirs/ev_$V.pkl "$G" 2>&1 \
    | grep -E "最佳F1|最高检出率" | tr '\n' ' '
  echo
done

echo
echo "=================== 逐类检出率对比（best-F1 阈值口径） ==================="
$PYD -u scripts/recall_cmp.py "$G" 0.25 work_dirs/ev_baseline.pkl work_dirs/ev_scalewy.pkl

echo
echo "=================== 按目标尺度段对比 ==================="
for V in baseline scalewy; do
  echo "--- $V ---"
  $PYD -u scripts/recall_by_scale.py "$G" work_dirs/ev_$V.pkl --conf 0.30 2>&1 | head -10
done

echo
echo "=================== 含该类的 mAP50（pycocotools 口径） ==================="
for V in baseline scalewy; do
  echo -n "$V  "
  $PYD -u scripts/eval_pkl.py "$G" work_dirs/ev_$V.pkl 2>&1 \
    | grep -oE "macro_mAP50=[0-9.]+"
done
echo SCALEWY_EVAL_DONE

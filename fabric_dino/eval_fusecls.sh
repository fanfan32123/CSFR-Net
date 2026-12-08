#!/bin/bash
# 6.X.6 Step6：等 fusecls 训练结束后，对 5 个模型做同口径对比
cd /data/anonym1/yf/fabric/fabric_dino
PYT=/data/anonym1/anaconda3/envs/yolo26_env/bin/python
PYD=/data/anonym1/anaconda3/envs/dino-5090/bin/python
G=data/fabric_coco_official/annotations/instances_test.json
IMG=data/fabric_coco_official/test

echo "等待训练结束 ..."
while pgrep -f "train_clean_one.py" > /dev/null 2>&1; do sleep 30; done
sleep 20
echo "训练结束 $(date +%T)"
echo

P=""
for V in baseline distill fuse40 fuse30 fusecls; do
  W=/data/anonym1/yf/fabric/runs_clean/$V/weights/best.pt
  if [ ! -f "$W" ]; then echo "[$V] 无权重"; continue; fi
  CUDA_VISIBLE_DEVICES=3 $PYT -u scripts/eval_yolo26.py "$W" "$G" "$IMG" \
    work_dirs/ev_$V.pkl 1024 > /dev/null 2>&1
  echo -n "$V  "
  $PYT -u scripts/sweep_competition_metrics.py work_dirs/ev_$V.pkl "$G" 2>&1 \
    | grep -E "最佳F1|最高检出率" | tr '\n' ' '
  echo
  P="$P work_dirs/ev_$V.pkl"
done
echo
$PYD -u scripts/recall_cmp.py "$G" 0.25 $P
echo EVAL_CLS_DONE

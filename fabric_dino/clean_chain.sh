#!/bin/bash
# 搭建两套干净训练集 + 生成伪标签 + 并行训练（基线 vs 蒸馏）
set -e
BASE=/data/anonym1/yf/fabric
CD=$BASE/fabric_dino
SRC=$BASE/data_clean
GTCLEAN=$BASE/data_clean/labels_gt

# ---------- 1) 两套数据集根目录 ----------
for V in baseline distill; do
  for S in train val; do
    mkdir -p $BASE/data_clean_$V/images/$S $BASE/data_clean_$V/labels/$S
  done
done

# 图片软链（两套共用）
for V in baseline distill; do
  for S in train val; do
    for f in $(ls $SRC/images/$S); do
      [ -e $BASE/data_clean_$V/images/$S/$f ] || ln -s $SRC/images/$S/$f $BASE/data_clean_$V/images/$S/$f
    done
  done
done

# val 标签：两套都用 GT
for V in baseline distill; do
  cp -n $GTCLEAN/val/*.txt $BASE/data_clean_$V/labels/val/ 2>/dev/null || true
done
# 基线 train 标签：GT
cp -n $GTCLEAN/train/*.txt $BASE/data_clean_baseline/labels/train/ 2>/dev/null || true

# ---------- 2) yaml ----------
for V in baseline distill; do
cat > $BASE/data_clean_$V.yaml <<YAML
path: $BASE/data_clean_$V
train: images/train
val: images/val
nc: 17
names:
  0: defect_00
  1: defect_01
  2: defect_02
  3: defect_03
  4: defect_04
  5: defect_05
  6: defect_06
  7: defect_07
  8: defect_08
  9: defect_09
  10: defect_10
  11: defect_11
  12: defect_12
  13: defect_13
  14: defect_14
  15: defect_15
  16: defect_16
YAML
done

echo "数据集搭好："
for V in baseline distill; do
  echo "  $V: train图 $(ls $BASE/data_clean_$V/images/train | wc -l) / train标签 $(ls $BASE/data_clean_$V/labels/train | wc -l) / val图 $(ls $BASE/data_clean_$V/images/val | wc -l)"
done

# ---------- 3) 生成干净伪标签（GPU3）----------
cd $CD
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=$CD
: > work_dirs/make_pseudo_clean.log
CUDA_VISIBLE_DEVICES=3 nohup /data/anonym1/anaconda3/envs/dino-5090/bin/python -u scripts/make_pseudo_labels.py \
  $SRC/images/train $GTCLEAN/train $BASE/data_pseudo_clean/train_labels 0.30 \
  >> work_dirs/make_pseudo_clean.log 2>&1 &
PSEUDO_PID=$!
echo "伪标签 PID $PSEUDO_PID（GPU3）"

# ---------- 4) 等伪标签完成 ----------
while ps -p $PSEUDO_PID > /dev/null 2>&1; do sleep 20; done
sleep 5
N=$(ls $BASE/data_pseudo_clean/train_labels | wc -l)
echo "伪标签完成 $N 个" >> $CD/work_dirs/clean_chain.log
grep -E "完成：本次|新增按类" work_dirs/make_pseudo_clean.log | tail -2 >> $CD/work_dirs/clean_chain.log

ln -sfn $BASE/data_pseudo_clean/train_labels $BASE/data_clean_distill/labels/train

# ---------- 5) 并行训练：基线 GPU1 / 蒸馏 GPU2 ----------
cat > $CD/train_clean_one.py <<'PY'
import os, sys
from ultralytics import YOLO
variant = os.environ['VARIANT']          # baseline | distill
gpu = os.environ['GPUID']
base = '/data/anonym1/yf/fabric'
m = YOLO(base + '/yolo26m.pt')           # 用 COCO 预训练起步，不带任何泄漏权重
m.train(data='%s/data_clean_%s.yaml' % (base, variant),
        imgsz=1280, epochs=50, batch=8, lr0=0.001, patience=20,
        workers=2, cache=False, device=int(gpu),
        project='%s/runs_clean' % base, name=variant, exist_ok=True)
PY

cd $BASE
VARIANT=baseline GPUID=1 nohup /data/anonym1/anaconda3/envs/yolo26_env/bin/python -u $CD/train_clean_one.py \
  > $CD/work_dirs/train_clean_baseline.log 2>&1 &
echo "基线训练 GPU1 PID $!"
VARIANT=distill GPUID=2 nohup /data/anonym1/anaconda3/envs/yolo26_env/bin/python -u $CD/train_clean_one.py \
  > $CD/work_dirs/train_clean_distill.log 2>&1 &
echo "蒸馏训练 GPU2 PID $!"
echo "交替并行训练已启动" >> $CD/work_dirs/clean_chain.log

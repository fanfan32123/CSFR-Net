#!/bin/bash
# 6.X.6 Step3：建两套伪标签数据集并并行训练 YOLO26
#   fuse30 = thr 0.30 -> 833 伪标签框（激进）
#   fuse40 = thr 0.40 -> 328 伪标签框（与旧版 278 框规模可比）
# 训练配置与 clean_chain.sh 的 baseline/distill 完全一致，只换标签，保证可比。
set -e
BASE=/data/anonym1/yf/fabric
CD=$BASE/fabric_dino
SRC=$BASE/data_clean
GTCLEAN=$BASE/data_clean/labels_gt
PYT=/data/anonym1/anaconda3/envs/yolo26_env/bin/python

for T in 30 40; do
  D=$BASE/data_clean_fuse$T
  rm -rf "$D"
  mkdir -p $D/images/train $D/images/val $D/labels/train $D/labels/val
  for S in train val; do
    for f in $(ls $SRC/images/$S); do
      ln -s "$SRC/images/$S/$f" "$D/images/$S/$f"
    done
  done
  cp $GTCLEAN/val/*.txt $D/labels/val/
  cp /tmp/p_0.$T/*.txt $D/labels/train/
  cat > $BASE/data_clean_fuse$T.yaml <<YAML
path: $D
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
  echo "fuse$T: train 图 $(ls $D/images/train | wc -l) / 标签 $(ls $D/labels/train | wc -l) / val 标签 $(ls $D/labels/val | wc -l)"
done

cd "$BASE"
VARIANT=fuse30 GPUID=1 nohup $PYT -u "$CD/train_clean_one.py" > "$CD/work_dirs/train_fuse30.log" 2>&1 &
echo "fuse30 训练 PID $! (GPU1)"
VARIANT=fuse40 GPUID=2 nohup $PYT -u "$CD/train_clean_one.py" > "$CD/work_dirs/train_fuse40.log" 2>&1 &
echo "fuse40 训练 PID $! (GPU2)"
echo "日志：$CD/work_dirs/train_fuse{30,40}.log"

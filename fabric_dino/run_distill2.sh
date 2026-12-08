#!/bin/bash
# 6.X.6 定位蒸馏 Step3：建数据集 -> 融合教师 -> 生成伪标签 -> 训练 YOLO26
#
# 数据流：
#   work_dirs/teacher_train/*.pkl   (8 个 DINO 在 train 上的预测)
#        -> wbf_adaptive.py 融合 -> teacher_train_fuse.pkl
#        -> make_pseudo_from_fuse.py -> data_clean_fuse/labels/train
#        -> YOLO26 训练（与 clean_chain.sh 的 baseline/distill 完全同配置，只换标签）
set -e
BASE=/data/anonym1/yf/fabric
CD=$BASE/fabric_dino
SRC=$BASE/data_clean
GTCLEAN=$BASE/data_clean/labels_gt
D=$BASE/data_clean_fuse
PYD=/data/anonym1/anaconda3/envs/dino-5090/bin/python
PYT=/data/anonym1/anaconda3/envs/yolo26_env/bin/python

cd "$CD"

# ---------- 1) 数据集骨架 ----------
mkdir -p $D/images/train $D/images/val $D/labels/train $D/labels/val
for S in train val; do
  for f in $(ls $SRC/images/$S); do
    [ -e "$D/images/$S/$f" ] || ln -s "$SRC/images/$S/$f" "$D/images/$S/$f"
  done
done
cp -n $GTCLEAN/val/*.txt $D/labels/val/ 2>/dev/null || true

cat > $BASE/data_clean_fuse.yaml <<YAML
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

echo "== 数据集 =="
echo "  train 图 $(ls $D/images/train | wc -l) / val 图 $(ls $D/images/val | wc -l)"

# ---------- 2) 8 模型 WBF 融合（教师）----------
echo "== 教师融合 =="
ls -la work_dirs/teacher_train/*.pkl
DUMP_PKL=work_dirs/teacher_train_fuse.pkl $PYD -u scripts/wbf_adaptive.py \
  data/fabric_coco_official/annotations/instances_train.json \
  work_dirs/teacher_train/v20_ep21.pkl work_dirs/teacher_train/v23_s1024.pkl \
  work_dirs/teacher_train/v25_s1024.pkl work_dirs/teacher_train/v25.pkl \
  work_dirs/teacher_train/v26_s2048.pkl work_dirs/teacher_train/v24_s1024.pkl \
  work_dirs/teacher_train/v27.pkl work_dirs/teacher_train/v26_s1792.pkl \
  2>&1 | grep -E "^\[|已导出|WBF_DONE"

# ---------- 3) 生成伪标签 ----------
echo "== 生成伪标签 =="
$PYD -u scripts/make_pseudo_from_fuse.py \
  --fuse work_dirs/teacher_train_fuse.pkl \
  --ann data/fabric_coco_official/annotations/instances_train.json \
  --img-dir data/fabric_coco_official/train \
  --gt-dir "$GTCLEAN/train" \
  --out "$D/labels/train" --thr "${THR:-0.30}" 2>&1 | tail -8

rm -rf $D/labels_val_link 2>/dev/null || true
echo "  train 标签 $(ls $D/labels/train | wc -l) 个"

# ---------- 4) 训练 ----------
if [ "${SKIP_TRAIN:-0}" = "1" ]; then
  echo "SKIP_TRAIN=1，已跳过训练。"
  exit 0
fi
echo "== 训练 YOLO26 =="
cd "$BASE"
VARIANT=fuse GPUID="${GPUID:-1}" nohup $PYT -u $CD/train_clean_one.py \
  > $CD/work_dirs/train_clean_fuse.log 2>&1 &
echo "训练已启动 PID $!（VARIANT=fuse, GPU${GPUID:-1}）"
echo "日志：$CD/work_dirs/train_clean_fuse.log"

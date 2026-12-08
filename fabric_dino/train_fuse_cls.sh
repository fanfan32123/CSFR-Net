#!/bin/bash
# 6.X.6 Step5：按类别过滤的伪标签 —— 只补「确实受益」的类
#
# 依据：fuse30（833 框）的逐类结果表明，无差别补框会让训练被拽向小目标，
# 大目标类集体退步（HD 0.48→0.32、cy 0.68→0.54、bj 0.74→0.69），净效果为负。
# 这里只对在 fuse30 中明确受益的 5 个类补框（bd +0.035 / heidian +0.10 /
# cq +0.096 / bmss +0.039 / lj +0.048），其余类别保持 GT 不变。
set -e
BASE=/data/anonym1/yf/fabric
CD=$BASE/fabric_dino
SRC=$BASE/data_clean
GTCLEAN=$BASE/data_clean/labels_gt
PYD=/data/anonym1/anaconda3/envs/dino-5090/bin/python
PYT=/data/anonym1/anaconda3/envs/yolo26_env/bin/python
cd "$CD"

rm -rf /tmp/p_cls
echo "== 生成类过滤伪标签 =="
$PYD -u scripts/make_pseudo_from_fuse.py \
  --fuse work_dirs/teacher_train_fuse_max.pkl \
  --ann data/fabric_coco_official/annotations/instances_train.json \
  --img-dir data/fabric_coco_official/train \
  --gt-dir "$GTCLEAN/train" \
  --out /tmp/p_cls --thr 0.30 \
  --classes bd heidian lj cq bmss 2>&1 | grep -E "新增伪标签|按类新增|处理"

D=$BASE/data_clean_fusecls
rm -rf "$D"
mkdir -p $D/images/train $D/images/val $D/labels/train $D/labels/val
for S in train val; do
  for f in $(ls $SRC/images/$S); do
    ln -s "$SRC/images/$S/$f" "$D/images/$S/$f"
  done
done
cp $GTCLEAN/val/*.txt $D/labels/val/
cp /tmp/p_cls/*.txt $D/labels/train/
cat > $BASE/data_clean_fusecls.yaml <<YAML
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
echo "fusecls: train 图 $(ls $D/images/train | wc -l) / 标签 $(ls $D/labels/train | wc -l)"

cd "$BASE"
VARIANT=fusecls GPUID=1 nohup $PYT -u "$CD/train_clean_one.py" > "$CD/work_dirs/train_fusecls.log" 2>&1 &
echo "fusecls 训练 PID $! (GPU1)"
echo "日志：$CD/work_dirs/train_fusecls.log"

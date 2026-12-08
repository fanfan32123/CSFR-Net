#!/bin/bash
# WBF 参数与组合搜索
cd /data/anonym1/yf/fabric/fabric_dino
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
G=data/fabric_coco_official/annotations/instances_test.json

A=work_dirs/test_v20_ep21/raw.pkl         # v20 @800
B=work_dirs/test_v23_s1024/raw.pkl        # v23 @1024
C=work_dirs/test_v25_s1024/raw.pkl        # v25 @1024
D=work_dirs/test_v25/raw.pkl              # v25 @1280
E=work_dirs/test_v26_s2048/raw.pkl        # v26 @2048
F=work_dirs/test_v24_s1024/raw.pkl        # v24 @1024
H=work_dirs/test_v27/raw.pkl              # v27 5scale+增强
I=work_dirs/test_v28/raw.pkl              # v28 自标注
J=work_dirs/test_v29/raw.pkl              # v29 自标注对齐

run() {
  local tag="$1"; shift
  local out
  out=$($PY -u scripts/wbf_eval.py $G "$@" 2>/dev/null | grep "^\[WBF融合\]")
  echo "$tag  ->  $out"
}

echo "########## 1. iou_thr 扫描（5 份最优组合）##########"
for T in 0.45 0.50 0.55 0.60 0.65 0.70; do
  WBF_IOU=$T run "iou=$T" $A $B $C $D $E
done

echo
echo "########## 2. conf 策略（avg vs max）##########"
WBF_CONF=max run "conf=max " $A $B $C $D $E

echo
echo "########## 3. 组合搜索（iou=0.55 默认）##########"
run "A+B+C+D+E (基准)"  $A $B $C $D $E
run "A+B+C+D+E+F"       $A $B $C $D $E $F
run "A+B+C+D+E+H"       $A $B $C $D $E $H
run "A+B+C+D+E+F+H"     $A $B $C $D $E $F $H
run "A+B+C+E"           $A $B $C $E
run "A+B+C+D"           $A $B $C $D
run "B+C+D+E"           $B $C $D $E
run "A+C+D+E"           $A $C $D $E
echo WBFSCAN_DONE

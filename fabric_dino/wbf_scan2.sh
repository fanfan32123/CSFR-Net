#!/bin/bash
# WBF 组合第二轮：加数据多样性 / 尺度多样性成员
cd /data/anonym1/yf/fabric/fabric_dino
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
G=data/fabric_coco_official/annotations/instances_test.json

A=work_dirs/test_v20_ep21/raw.pkl         # v20 @800
B=work_dirs/test_v23_s1024/raw.pkl        # v23 @1024
C=work_dirs/test_v25_s1024/raw.pkl        # v25 @1024
D=work_dirs/test_v25/raw.pkl              # v25 @1280
E=work_dirs/test_v26_s2048/raw.pkl        # v26 @2048
F=work_dirs/test_v24_s1024/raw.pkl        # v24 @1024
H=work_dirs/test_v27/raw.pkl              # v27 5scale + CopyPaste
I=work_dirs/test_v28/raw.pkl              # v28 自标注(未对齐)
J=work_dirs/test_v29/raw.pkl              # v29 自标注(对齐)
K=work_dirs/test_v25_s1152/raw.pkl        # v25 @1152
L=work_dirs/test_v26_s1792/raw.pkl        # v26 @1792
M=work_dirs/test_v23/raw.pkl              # v23 @1280

run() {
  local tag="$1"; shift
  local out
  out=$($PY -u scripts/wbf_eval.py $G "$@" 2>/dev/null | grep "^\[WBF融合\]" | sed 's/.*macro mAP50=//')
  printf "%-26s %s\n" "$tag" "${out:-失败}"
}

BASE="$A $B $C $D $E $F $H"
echo "=== 当前最优 7 份为基准 ==="
run "7份(基准)"        $BASE
echo
echo "=== 加数据多样性成员 ==="
run "7份+I(v28自标注)"  $BASE $I
run "7份+J(v29对齐)"    $BASE $J
run "7份+I+J"          $BASE $I $J
echo
echo "=== 加尺度多样性成员 ==="
run "7份+K(v25@1152)"   $BASE $K
run "7份+L(v26@1792)"   $BASE $L
run "7份+M(v23@1280)"   $BASE $M
echo
echo "=== 全上 ==="
run "全部 12 份"        $BASE $I $J $K $L $M
run "7份+I+J+L"         $BASE $I $J $L
run "7份+I+J+L+M"       $BASE $I $J $L $M
echo WBFSCAN2_DONE

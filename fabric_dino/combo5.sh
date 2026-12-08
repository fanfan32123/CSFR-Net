#!/bin/bash
cd /data/anonym1/yf/fabric/fabric_dino
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
GT=data/fabric_coco_official/annotations/instances_test.json
A=work_dirs/test_v20_ep21/raw.pkl       # v20 @800   0.598
B=work_dirs/test_v23_s1024/raw.pkl      # v23 @1024  0.632
F=work_dirs/test_v25/raw.pkl            # v25 @1280  0.614
G=work_dirs/test_v25_s1024/raw.pkl      # v25 @1024  0.635
M=work_dirs/test_v26_s2048/raw.pkl      # v26 @2048  0.604
P=work_dirs/test_v27/raw.pkl            # v27 @1024  0.625 (5scale+CopyPaste)
Q=work_dirs/test_v27_s896/raw.pkl       # v27 @896   0.620

run() { echo -n "$1 : "; shift; $PY -u scripts/fuse_eval.py $GT "$@" 2>/dev/null | grep "融合" | sed -E 's/.*macro mAP50=//'; }

echo "=== 基准 ==="
run "A+B+F+G (旧最优)"        $A $B $F $G
run "A+B+F+G+M (含v26)"       $A $B $F $G $M
echo "=== 加入 v27（5scale+增强，架构/数据双差异）==="
run "A+B+F+G+P"               $A $B $F $G $P
run "A+B+F+G+M+P"             $A $B $F $G $M $P
run "A+B+F+G+M+P+Q"           $A $B $F $G $M $P $Q
run "B+G+P"                   $B $G $P
run "A+B+G+M+P"               $A $B $G $M $P

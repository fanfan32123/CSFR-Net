#!/bin/bash
cd /data/anonym1/yf/fabric/fabric_dino
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
GT=data/fabric_coco_official/annotations/instances_test.json
A=work_dirs/test_v20_ep21/raw.pkl        # v20 @800  0.598
B=work_dirs/test_v23_s1024/raw.pkl       # v23 @1024 0.632
E=work_dirs/test_v24/raw.pkl             # v24 @1280 0.597
F=work_dirs/test_v25/raw.pkl             # v25 @1280 0.614
G=work_dirs/test_v25_s1024/raw.pkl       # v25 @1024 0.635
J=work_dirs/test_v25_s1152/raw.pkl       # v25 @1152 0.627
K=work_dirs/test_v25_s896/raw.pkl        # v25 @896  0.599 (mAP_s 最高)

run() { echo -n "$1 : "; shift; $PY -u scripts/fuse_eval.py $GT "$@" 2>/dev/null | grep "融合" | sed -E 's/.*macro mAP50=//'; }

echo "=== 基准 ==="
run "A+B+F+G (旧最优 0.6659)"  $A $B $F $G
echo "=== 加入 1152 / 896 ==="
run "A+B+F+G+J"                $A $B $F $G $J
run "A+B+F+G+J+K"              $A $B $F $G $J $K
run "A+B+E+F+G+J"              $A $B $E $F $G $J
run "B+G+J"                    $B $G $J
run "A+B+G+J"                  $A $B $G $J
run "G+J+K"                    $G $J $K
run "A+B+G+J+K"                $A $B $G $J $K

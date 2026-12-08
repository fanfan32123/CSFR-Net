#!/bin/bash
cd /data/anonym1/yf/fabric/fabric_dino
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
GT=data/fabric_coco_official/annotations/instances_test.json
A=work_dirs/test_v20_ep21/raw.pkl        # v20 @800   0.598
B=work_dirs/test_v23_s1024/raw.pkl       # v23 @1024  0.632
C=work_dirs/test_v23/raw.pkl             # v23 @1280  0.607
E=work_dirs/test_v24/raw.pkl             # v24 @1280  0.597
F=work_dirs/test_v25/raw.pkl             # v25 @1280  0.614
G=work_dirs/test_v25_s1024/raw.pkl       # v25 @1024  0.635
H=work_dirs/test_v24_s1024/raw.pkl       # v24 @1024  0.619

run() { echo -n "$1 : "; shift; $PY -u scripts/fuse_eval.py $GT "$@" 2>/dev/null | grep "融合" | sed -E 's/.*macro mAP50=//'; }

echo "=== 单模型基线 ==="
run "v25@1024 单独"      $G
run "v23@1024 单独"      $B
echo
echo "=== 组合搜索 ==="
run "A+B+E+F"            $A $B $E $F
run "A+B+E+G"            $A $B $E $G
run "A+B+F+G"            $A $B $F $G
run "A+B+G+H"            $A $B $G $H
run "A+B+E+F+G"          $A $B $E $F $G
run "A+B+E+F+G+H"        $A $B $E $F $G $H
run "A+B+C+E+F+G+H"      $A $B $C $E $F $G $H
run "B+G"                $B $G
run "A+B+G"              $A $B $G

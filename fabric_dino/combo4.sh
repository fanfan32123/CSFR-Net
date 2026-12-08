#!/bin/bash
cd /data/anonym1/yf/fabric/fabric_dino
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
GT=data/fabric_coco_official/annotations/instances_test.json
A=work_dirs/test_v20_ep21/raw.pkl        # v20 @800   0.598
B=work_dirs/test_v23_s1024/raw.pkl       # v23 @1024  0.632
F=work_dirs/test_v25/raw.pkl             # v25 @1280  0.614
G=work_dirs/test_v25_s1024/raw.pkl       # v25 @1024  0.635
M=work_dirs/test_v26_s2048/raw.pkl       # v26 @2048  0.604
N=work_dirs/test_v26_s1792/raw.pkl       # v26 @1792  0.605
O=work_dirs/test_v26_s1536/raw.pkl       # v26 @1536  0.596

run() { echo -n "$1 : "; shift; $PY -u scripts/fuse_eval.py $GT "$@" 2>/dev/null | grep "融合" | sed -E 's/.*macro mAP50=//'; }

echo "=== 基准 ==="
run "A+B+F+G (旧最优)"      $A $B $F $G
echo "=== 加入 v26 ==="
run "A+B+F+G+N"             $A $B $F $G $N
run "A+B+F+G+M"             $A $B $F $G $M
run "A+B+F+G+N+O"           $A $B $F $G $N $O
run "A+B+G+N"               $A $B $G $N
run "B+G+N"                 $B $G $N
run "A+B+F+G+M+N+O"         $A $B $F $G $M $N $O

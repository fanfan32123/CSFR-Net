cd /data/anonym1/yf/fabric/fabric_dino
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
G=data/fabric_coco_official/annotations/instances_test.json
A=work_dirs/test_v20_ep21/raw.pkl
B=work_dirs/test_v23_s1024/raw.pkl
C=work_dirs/test_v23/raw.pkl
E=work_dirs/test_v24/raw.pkl
F=work_dirs/test_v25/raw.pkl
run() { echo -n "$1 : "; shift; $PY -u scripts/fuse_eval.py $G "$@" 2>/dev/null | grep "^\[融合" | sed -E 's/.*macro mAP50=//'; }
run "A+B+C (基准)"   $A $B $C
run "A+B+C+F"        $A $B $C $F
run "A+B+C+E+F"      $A $B $C $E $F
run "A+B+F"          $A $B $F
run "B+C+F"          $B $C $F
run "A+C+F"          $A $C $F
run "B+F"            $B $F
run "A+B+E+F"        $A $B $E $F

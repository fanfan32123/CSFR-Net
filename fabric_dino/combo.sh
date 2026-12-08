cd /data/anonym1/yf/fabric/fabric_dino
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
G=data/fabric_coco_official/annotations/instances_test.json
A=work_dirs/test_v20_ep21/raw.pkl          # v20 @800
B=work_dirs/test_v23_s1024/raw.pkl         # v23 @1024
C=work_dirs/test_v23/raw.pkl               # v23 @1280
D=work_dirs/test_v23_ep12/raw.pkl          # v23ep12 @1280
run() {
  echo -n "$1 : "
  shift
  $PY -u scripts/fuse_eval.py $G "$@" 2>/dev/null | grep "^\[融合" | sed -E 's/.*macro mAP50=//'
}
run "B 单独(1024)"          $B
run "A+B"                   $A $B
run "B+C"                   $B $C
run "A+B+C"                 $A $B $C
run "A+B+C+D"               $A $B $C $D
run "A+C+D"                 $A $C $D
run "B+D"                   $B $D

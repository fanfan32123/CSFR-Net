cd /data/anonym1/yf/fabric/fabric_dino
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
G=data/fabric_coco_official/annotations/instances_test.json
A=work_dirs/test_v20_ep21/raw.pkl; B=work_dirs/test_v23_s1024/raw.pkl
C=work_dirs/test_v25_s1024/raw.pkl; D=work_dirs/test_v25/raw.pkl
E=work_dirs/test_v26_s2048/raw.pkl; F=work_dirs/test_v24_s1024/raw.pkl
H=work_dirs/test_v27/raw.pkl;  L=work_dirs/test_v26_s1792/raw.pkl
FA=work_dirs/flip_v25/flipback.pkl
FB=work_dirs/flip_v23s1024/flipback.pkl
FC=work_dirs/flip_v26s2048/flipback.pkl

echo "=== 1. 验证 flipback 单份指标（应与原模型同量级）==="
for P in $FA $FB $FC; do
  echo -n "$(basename $(dirname $P)) : "
  $PY -u scripts/wbf_eval.py $G $P 2>/dev/null | grep "^\[WBF融合\]" | sed 's/.*macro mAP50=//'
done

echo
echo "=== 2. 组合搜索（原 8 份 + flip）==="
BASE="$A $B $C $D $E $F $H $L"
run() { local t="$1"; shift; echo -n "$t : "; $PY -u scripts/wbf_eval.py $G "$@" 2>/dev/null | grep "^\[WBF融合\]" | sed 's/.*macro mAP50=//'; }
run "8份基准        " $BASE
run "8份+flipV25     " $BASE $FA
run "8份+flipV23     " $BASE $FB
run "8份+flipV26     " $BASE $FC
run "8份+3flip       " $BASE $FA $FB $FC
run "8份+flipV25+V23 " $BASE $FA $FB
echo DONE_FLIP

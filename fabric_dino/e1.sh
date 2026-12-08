cd /data/anonym1/yf/fabric/fabric_dino
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
G=data/fabric_coco_official/annotations/instances_test.json
A=work_dirs/test_v20_ep21/raw.pkl; B=work_dirs/test_v23_s1024/raw.pkl
C=work_dirs/test_v25_s1024/raw.pkl; D=work_dirs/test_v25/raw.pkl
E=work_dirs/test_v26_s2048/raw.pkl; F=work_dirs/test_v24_s1024/raw.pkl
H=work_dirs/test_v27/raw.pkl; L=work_dirs/test_v26_s1792/raw.pkl
echo "=== 先单模型缩放再 WBF（PRE_SCALE）==="
for S in 1.0 0.95 0.90 0.85; do
  echo -n "PRE_SCALE=$S  ->  "
  PRE_SCALE=$S $PY -u scripts/wbf_eval.py $G $A $B $C $D $E $F $H $L 2>/dev/null | grep "^\[WBF融合\]" | sed 's/.*macro mAP50=//'
done
echo DONE_PRESCALE

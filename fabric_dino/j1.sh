cd /data/anonym1/yf/fabric/fabric_dino
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
G=data/fabric_coco_official/annotations/instances_test.json
A=work_dirs/test_v20_ep21/raw.pkl; B=work_dirs/test_v23_s1024/raw.pkl
C=work_dirs/test_v25_s1024/raw.pkl; D=work_dirs/test_v25/raw.pkl
E=work_dirs/test_v26_s2048/raw.pkl; F=work_dirs/test_v24_s1024/raw.pkl
H=work_dirs/test_v27/raw.pkl;  L=work_dirs/test_v26_s1792/raw.pkl
echo "########## 交叉验证：test 273 张按 md5 拆成 A/B 两半 ##########"
for SUB in a b; do
  echo "===== 子集 $SUB ====="
  for T in 0.45 0.50 0.55 0.60 0.65; do
    echo -n "  iou=$T  ->  "
    IMAGE_SUBSET=$SUB WBF_IOU=$T $PY -u scripts/wbf_eval.py $G $A $B $C $D $E $F $H $L 2>/dev/null \
      | grep "^\[WBF融合\]" | sed 's/.*macro mAP50=//'
  done
done
echo CV_DONE

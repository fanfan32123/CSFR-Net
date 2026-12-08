cd /data/anonym1/yf/fabric/fabric_dino
PYD=/data/anonym1/anaconda3/envs/dino-5090/bin/python
G=data/fabric_coco_official/annotations/instances_test.json
echo "=== 1) 生成最优融合结果（8 份 WBF）==="
DUMP_PKL=work_dirs/fuse_best.pkl $PYD -u scripts/wbf_eval.py $G \
  work_dirs/test_v20_ep21/raw.pkl work_dirs/test_v23_s1024/raw.pkl \
  work_dirs/test_v25_s1024/raw.pkl work_dirs/test_v25/raw.pkl \
  work_dirs/test_v26_s2048/raw.pkl work_dirs/test_v24_s1024/raw.pkl \
  work_dirs/test_v27/raw.pkl work_dirs/test_v26_s1792/raw.pkl 2>/dev/null \
  | grep -E "^\[|已导出"
echo
echo "=== 2) 多口径评测 ==="
$PYD -u scripts/eval_all_metrics.py $G work_dirs/fuse_best.pkl 2>/dev/null | tail -34

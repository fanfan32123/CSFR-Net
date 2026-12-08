cd /data/anonym1/yf/fabric/fabric_dino
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH=$PWD
PY=/data/anonym1/anaconda3/envs/yolo26_env/bin/python
BASE=/data/anonym1/yf/fabric/runs_clean/distill/weights/best.pt
GT=data/fabric_coco_official/annotations/instances_test.json
IMGDIR=data/fabric_coco_official/test
mkdir -p runs_fshot

# 基线（未微调）在 test 上的表现
echo "########## 基线（未微调）##########"
$PY -u scripts/eval_yolo26.py $BASE $GT $IMGDIR work_dirs/fs_base_test.pkl 1024 2>&1 | grep -E "导出|Error" | tail -2

for K in 1 3 5 10; do
  echo
  echo "########## ${K}-shot 微调 ##########"
  $PY -u scripts/finetune_fewshot.py \
    --base $BASE --data data/kshot_val/${K}shot/data.yaml \
    --epochs 120 --out runs_fshot/${K}shot --device 0 2>&1 | tail -4
  echo "--- ${K}-shot 在 test 上的评估 ---"
  $PY -u scripts/eval_yolo26.py runs_fshot/${K}shot/weights/best.pt $GT $IMGDIR work_dirs/fs_${K}shot_test.pkl 1024 2>&1 | grep -E "导出|Error" | tail -1
done
echo FS_ALL_DONE

cd /data/anonym1/yf/fabric/fabric_dino
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH=$PWD
PY=/data/anonym1/anaconda3/envs/yolo26_env/bin/python
PYD=/data/anonym1/anaconda3/envs/dino-5090/bin/python
BASE=/data/anonym1/yf/fabric/runs_clean/distill/weights/best.pt
GT=data/fabric_coco_official/annotations/instances_test.json
IMGDIR=data/fabric_coco_official/test

run() {
  K=$1; LR=$2; EP=$3; FR=$4
  TAG="${K}shot_lr${LR}_ep${EP}_fz${FR}"
  echo "### $TAG"
  $PY -u scripts/finetune_fewshot.py --base $BASE \
     --data data/kshot_val/${K}shot/data.yaml \
     --lr0 $LR --epochs $EP --freeze $FR --out runs_fshot/$TAG \
     > work_dirs/ft_$TAG.log 2>&1
  if [ ! -f runs_fshot/$TAG/weights/best.pt ]; then
    echo "   微调失败："; tail -3 work_dirs/ft_$TAG.log | cut -c1-140; return
  fi
  $PY -u scripts/eval_yolo26.py runs_fshot/$TAG/weights/best.pt $GT $IMGDIR \
     work_dirs/${TAG}_test.pkl 1024 > /dev/null 2>&1
  echo -n "   "
  $PYD -u scripts/sweep_competition_metrics.py work_dirs/${TAG}_test.pkl $GT 2>/dev/null \
     | grep -E "最佳F1:|最高检出率" | tr '\n' ' ' | sed 's/  */ /g'
  echo
}

for K in 1 10; do
  run $K 1e-4 30 0
  run $K 1e-3 30 10
done
echo FS_TUNE_DONE

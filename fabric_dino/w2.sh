FD=/data/anonym1/yf/fabric/fabric_dino
cd $FD
export CUDA_VISIBLE_DEVICES=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=$FD
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
ls work_dirs/dino_fabric_v28_extra/*.pth | xargs -n1 basename
mkdir -p work_dirs/test_v28
$PY -u _test_safe.py mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v28_extra.py \
  work_dirs/dino_fabric_v28_extra/best_coco_bbox_mAP_50_epoch_10.pth \
  --work-dir work_dirs/test_v28 --out work_dirs/test_v28/raw.pkl 2>&1 \
  | grep -E "copypaste" | sed 's/^.*INFO - //'
echo "=== 逐类对比 ==="
$PY -u scripts/per_class_ap50.py \
  data/fabric_coco_official/annotations/instances_test.json \
  work_dirs/test_v25_s1024/raw.pkl work_dirs/test_v28/raw.pkl 2>&1 \
  | grep -vE "Warning|warn|^  |^Loading|^Done" | tail -24

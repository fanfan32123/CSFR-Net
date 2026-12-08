FD=/data/anonym1/yf/fabric/fabric_dino
cd $FD
export CUDA_VISIBLE_DEVICES=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=$FD
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
CFG=mmdetection/configs/dino/custom_dino_r50_5scale_fabric_v27_allin.py
CK=work_dirs/dino_fabric_v27_allin/best_coco_bbox_mAP_50_epoch_16.pth
mkdir -p work_dirs/test_v27
$PY -u _test_safe.py $CFG $CK --work-dir work_dirs/test_v27 \
  --out work_dirs/test_v27/raw.pkl 2>&1 | grep -E "copypaste" | sed 's/^.*INFO - //'
echo "--- @896 ---"
mkdir -p work_dirs/test_v27_s896
$PY -u _test_safe.py $CFG $CK --work-dir work_dirs/test_v27_s896 \
  --out work_dirs/test_v27_s896/raw.pkl \
  --cfg-options test_dataloader.dataset.pipeline.1.scale="(896,1280)" 2>&1 | grep -E "copypaste" | sed 's/^.*INFO - //'
echo V27_EVAL_DONE

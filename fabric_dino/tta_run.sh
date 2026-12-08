FD=/data/anonym1/yf/fabric/fabric_dino
cd $FD
export CUDA_VISIBLE_DEVICES=3
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=$FD
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
CK=work_dirs/dino_fabric_v23_highres/best_coco_bbox_mAP_50_epoch_10.pth
CFG=mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v23_highres.py
for S in 1024 1600; do
  mkdir -p work_dirs/test_v23_s$S
  echo "### v23 @ $S  $(date +%T)"
  $PY -u _test_safe.py $CFG $CK --work-dir work_dirs/test_v23_s$S \
    --out work_dirs/test_v23_s$S/raw.pkl \
    --cfg-options test_dataloader.dataset.pipeline.1.scale="($S,1333)" 2>&1 \
    | grep -E "copypaste" | sed 's/^.*INFO - //'
done
echo TTA_DONE

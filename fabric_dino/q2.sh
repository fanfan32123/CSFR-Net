FD=/data/anonym1/yf/fabric/fabric_dino
cd $FD
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=$FD
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
CFG=mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v26_2048.py
CK=work_dirs/dino_fabric_v26_2048/best_coco_bbox_mAP_50_epoch_9.pth
i=0
for S in 1536 1792 2048; do
  G=$((i % 2))
  mkdir -p work_dirs/test_v26_s$S
  echo "### v26 @$S (GPU$G)"
  CUDA_VISIBLE_DEVICES=$((3+i%2)) $PY -u _test_safe.py $CFG $CK \
    --work-dir work_dirs/test_v26_s$S --out work_dirs/test_v26_s$S/raw.pkl \
    --cfg-options test_dataloader.dataset.pipeline.1.scale="($S,$S)" 2>&1 \
    | grep -E "copypaste" | sed 's/^.*INFO - //'
  i=$((i+1))
done
echo V26DONE

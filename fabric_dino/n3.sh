FD=/data/anonym1/yf/fabric/fabric_dino
cd $FD
export CUDA_VISIBLE_DEVICES=2
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=$FD
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
CFG=mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v25_coco1280.py
CK=work_dirs/dino_fabric_v25_coco1280/epoch_23.pth
for S in 1536 2048; do
  mkdir -p work_dirs/test_v25_s$S
  echo "### v25(训练@1280) 测试 @$S  $(date +%T)"
  $PY -u _test_safe.py $CFG $CK --work-dir work_dirs/test_v25_s$S \
    --out work_dirs/test_v25_s$S/raw.pkl \
    --cfg-options test_dataloader.dataset.pipeline.1.scale="($S,$S)" 2>&1 \
    | grep -E "copypaste" | sed 's/^.*INFO - //'
done
echo TTA_DONE

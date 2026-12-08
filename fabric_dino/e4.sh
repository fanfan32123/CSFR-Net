cd /data/anonym1/yf/fabric/fabric_dino
export CUDA_VISIBLE_DEVICES=2
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=$PWD
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
GT=data/fabric_coco_official/annotations/instances_test.json

run_flip() {
  tag=$1; cfg=$2; ckpt=$3; scale=$4
  echo "### $tag  $(date +%T)"
  mkdir -p work_dirs/flip_$tag
  $PY -u _test_safe.py $cfg $ckpt --work-dir work_dirs/flip_$tag \
      --out work_dirs/flip_$tag/raw.pkl \
      --cfg-options "test_dataloader.dataset.data_prefix.img=test_flip/" \
                    "test_dataloader.dataset.pipeline.1.scale=$scale" \
      > work_dirs/flip_$tag.log 2>&1
  if [ -f work_dirs/flip_$tag/raw.pkl ]; then
    echo -n "   指标: "; grep -oE "bbox_mAP_copypaste:.*" work_dirs/flip_$tag.log | tail -1
    $PY -u scripts/flip_back.py work_dirs/flip_$tag/raw.pkl $GT work_dirs/flip_$tag/flipback.pkl
  else
    echo "   失败，日志尾："; tail -3 work_dirs/flip_$tag.log
  fi
}

run_flip v25    mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v25_coco1280.py work_dirs/dino_fabric_v25_coco1280/epoch_23.pth "(1280,1333)"
run_flip v23s1024 mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v23_highres.py work_dirs/dino_fabric_v23_highres/epoch_10.pth "(1024,1024)"
run_flip v26s2048 mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v26_2048.py work_dirs/dino_fabric_v26_2048/best_coco_bbox_mAP_50_epoch_9.pth "(2048,2048)"
echo FLIP_ALL_DONE

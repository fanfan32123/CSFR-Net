#!/bin/bash
# 6.X.6 定位蒸馏 Step1：在官方 train（1264 张，与 test 零重叠）上跑 8 个 DINO 模型，
# 产出与 test 侧同构的 raw.pkl，供 WBF 融合生成高质量教师伪标签。
#
# 与旧的 make_pseudo_labels.py 的差别：
#   旧：2 模型路由融合（v20 整图 + v21 切块），在线推理即出标签
#   新：8 模型 WBF 融合（与离线最优方案同构，macro mAP50 0.6928），教师更强
cd /data/anonym1/yf/fabric/fabric_dino
set -u
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=$PWD
PY=/data/anonym1/anaconda3/envs/dino-5090/bin/python
OUT=work_dirs/teacher_train
mkdir -p "$OUT"

ANN="test_dataloader.dataset.ann_file=annotations/instances_train.json"
PRE="test_dataloader.dataset.data_prefix.img=train/"
# data_root 也要覆盖：v27 的 cfg 指向 data/fabric_coco_paste（CopyPaste 数据集），
# 不改的话 ann_file / data_prefix 会解析到那个目录，img_id 与官方 train 对不上
DR="test_dataloader.dataset.data_root=data/fabric_coco_official"
# 关键：test_evaluator 必须一起改，否则 mmdet 会拿 test 的 json 去 loadRes 我们的 train 预测，
# 触发 AssertionError: Results do not correspond to current coco set
EVAL="test_evaluator.ann_file=data/fabric_coco_official/annotations/instances_train.json"

run() {
  local gpu=$1 name=$2 cfg=$3 ck=$4 scale=$5
  if [ -f "$OUT/$name.pkl" ]; then echo "[skip ] $name"; return 0; fi
  echo "[start] $name GPU$gpu $(date +%T)"
  if [ "$scale" = "none" ]; then
    CUDA_VISIBLE_DEVICES=$gpu $PY -u _test_safe.py "$cfg" "$ck" \
      --work-dir "$OUT/$name" --out "$OUT/$name.pkl" \
      --cfg-options "$DR" "$ANN" "$PRE" "$EVAL" > "$OUT/$name.log" 2>&1
  else
    CUDA_VISIBLE_DEVICES=$gpu $PY -u _test_safe.py "$cfg" "$ck" \
      --work-dir "$OUT/$name" --out "$OUT/$name.pkl" \
      --cfg-options "$DR" "$ANN" "$PRE" "$EVAL" \
      "test_dataloader.dataset.pipeline.1.scale=$scale" > "$OUT/$name.log" 2>&1
  fi
  if [ -f "$OUT/$name.pkl" ]; then
    echo "[done ] $name $(date +%T)"
  else
    echo "[FAIL ] $name"; tail -3 "$OUT/$name.log"
  fi
}

D=mmdetection/configs/dino
C20=$D/custom_dino_r50_4scale_fabric_v20_official.py
C23=$D/custom_dino_r50_4scale_fabric_v23_highres.py
C25=$D/custom_dino_r50_4scale_fabric_v25_coco1280.py
C24=$D/custom_dino_r50_4scale_fabric_v24_multiscale.py
C26=$D/custom_dino_r50_4scale_fabric_v26_2048.py
C27=$D/custom_dino_r50_5scale_fabric_v27_allin.py

K20=work_dirs/dino_fabric_v20_official/best_coco_bbox_mAP_50_epoch_21.pth
K23=work_dirs/dino_fabric_v23_highres/epoch_10.pth
K25=work_dirs/dino_fabric_v25_coco1280/epoch_23.pth
K24=work_dirs/dino_fabric_v24_multiscale/best_coco_bbox_mAP_50_epoch_12.pth
K26=work_dirs/dino_fabric_v26_2048/best_coco_bbox_mAP_50_epoch_9.pth
K27=work_dirs/dino_fabric_v27_allin/best_coco_bbox_mAP_50_epoch_16.pth

# 4 卡并行，每卡一条串行队列（重的排前面）
( run 0 v20_ep21     "$C20" "$K20" none;          run 0 v25        "$C25" "$K25" "(1280,1333)" ) &
( run 1 v23_s1024    "$C23" "$K23" "(1024,1024)"; run 1 v26_s1792 "$C26" "$K26" "(1792,1792)" ) &
( run 2 v25_s1024    "$C25" "$K25" "(1024,1024)"; run 2 v27        "$C27" "$K27" none ) &
( run 3 v26_s2048    "$C26" "$K26" "(2048,2048)"; run 3 v24_s1024 "$C24" "$K24" "(1024,1024)" ) &
wait
echo "TEACHER_TRAIN_DONE $(date +%T)"
ls -la "$OUT"/*.pkl

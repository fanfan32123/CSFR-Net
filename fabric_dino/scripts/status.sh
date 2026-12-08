#!/bin/bash
# 一行看全蒸馏流水线状态：伪标签进度 + 训练进度 + GPU
# 注意：ultralytics 的进度条用回车符 \r 不换行，必须先 tr '\r' '\n' 才能取到最后一行
# 用法：  bash scripts/status.sh                 看一次
#        watch -n 30 bash scripts/status.sh      每 30 秒自动刷新
cd /data/anonym1/yf/fabric/fabric_dino

LAB=$(ls /data/anonym1/yf/fabric/data_distill/train_labels 2>/dev/null | wc -l)
TOT=4169
TD=work_dirs/train_distill.log

echo "=========== 蒸馏流水线状态 $(date '+%H:%M:%S') ==========="

# --- 阶段1：伪标签 ---
if [ "$LAB" -ge "$TOT" ]; then
  echo "[1/2] 伪标签：已完成 $LAB / $TOT"
  grep -E "完成：本次" work_dirs/make_pseudo.log 2>/dev/null | tail -1
else
  echo "[1/2] 伪标签：进行中 $LAB / $TOT ($((LAB * 100 / TOT))%)"
  grep -oE "[0-9]+/[0-9]+  GT [0-9]+  新增伪标签 [0-9]+" work_dirs/make_pseudo.log 2>/dev/null | tail -1
fi

# --- 阶段2：训练 ---
if [ -f $TD ]; then
  LAST=$(tr '\r' '\n' < $TD | grep -oE "[0-9]+/60 +[0-9.]+G.*it/s" | tail -1)
  AGE=$(( $(date +%s) - $(stat -c %Y $TD) ))
  if [ -n "$LAST" ]; then
    if [ $AGE -le 300 ]; then
      echo "[2/2] 训练中  ${LAST%% *}   日志 ${AGE}s 前更新"
    else
      echo "[2/2] 训练已停止  最后 ${LAST%% *}   日志 ${AGE}s 未更新"
    fi
    echo "$(echo "$LAST" | cut -c1-120)"
  else
    echo "[2/2] 训练启动中，日志尾部："
    tail -2 $TD | cut -c1-140
  fi
else
  echo "[2/2] 训练尚未开始（等伪标签完成后自动启动）"
fi

echo "--- GPU ---"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- 权重产物 ---"
ls /data/anonym1/yf/fabric/runs_distill/yolo26_distill/weights/ 2>/dev/null | tail -3

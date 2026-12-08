#!/bin/bash
# 实时监控噪声增强双种子训练（每 10 秒刷新，Ctrl+C 退出）
ROOT=/data/anonym1/yf/fabric
BAR=0
while true; do
  clear
  echo "========== 噪声增强训练监控   $(date '+%m-%d %H:%M:%S') =========="
  echo
  echo "【实验组】noiseaug（加噪 632 张，train 1896）"
  for V in noiseaug_s0 noiseaug_s1; do
    F=$ROOT/runs_clean/$V/results.csv
    if [ -f "$F" ]; then
      E=$(( $(wc -l < "$F") - 1 ))
      printf "  %-12s epoch %2d/50   " "$V" "$E"
      tail -1 "$F" | awk -F, '{printf "P=%.3f  R=%.3f  mAP50=%.3f  mAP50-95=%.3f\n",$6,$7,$8,$9}'
    else
      printf "  %-12s 初始化中...\n" "$V"
    fi
  done
  echo
  echo "【对照组】baseline（无加噪，train 1264，已完成）"
  for V in baseline baseline_s1; do
    F=$ROOT/runs_clean/$V/results.csv
    if [ -f "$F" ]; then
      E=$(( $(wc -l < "$F") - 1 ))
      printf "  %-12s epoch %2d/50   " "$V" "$E"
      tail -1 "$F" | awk -F, '{printf "P=%.3f  R=%.3f  mAP50=%.3f  mAP50-95=%.3f\n",$6,$7,$8,$9}'
    fi
  done
  echo
  echo "---------------------------------------------------------------"
  echo "  最终判定看测试集三个条件：clean / noise_15 / noise_30"
  echo "  （验证集 mAP 仅作训练过程参考，不作为结论）"
  echo
  echo "  Ctrl+C 退出监控"
  echo
  sleep 10
done

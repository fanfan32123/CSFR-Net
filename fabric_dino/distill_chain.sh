cd /data/anonym1/yf/fabric/fabric_dino
LOG=work_dirs/make_pseudo.log
PID=$(cat work_dirs/make_pseudo.pid)

# 等进程真正退出（不用 kill -0，之前误判过一次）
while ps -p $PID > /dev/null 2>&1; do sleep 20; done
sleep 5
# 再确认完成标记出现在日志里
for i in $(seq 1 60); do
  grep -q "输出目录:" $LOG && break
  sleep 10
done

N=$(ls /data/anonym1/yf/fabric/data_distill/train_labels | wc -l)
echo "伪标签完成，标签文件 $N 个" >> work_dirs/distill_chain.log

D=/data/anonym1/yf/fabric/data_distill
mkdir -p $D/labels
rm -rf $D/labels/train
ln -s $D/train_labels $D/labels/train

export CUDA_VISIBLE_DEVICES=1
cd /data/anonym1/yf/fabric
nohup /data/anonym1/anaconda3/envs/yolo26_env/bin/python -u - >> /data/anonym1/yf/fabric/fabric_dino/work_dirs/train_distill.log 2>&1 <<'PY'
from ultralytics import YOLO
m = YOLO('/data/anonym1/yf/fabric/runs_v6/main_yolo26/weights/best.pt')
m.train(data='/data/anonym1/yf/fabric/data_distill.yaml',
        imgsz=1280, epochs=60, batch=8, lr0=0.001, patience=20,
        device=1, project='/data/anonym1/yf/fabric/runs_distill',
        name='yolo26_distill', exist_ok=True)
PY
echo "蒸馏训练已结束/启动" >> /data/anonym1/yf/fabric/fabric_dino/work_dirs/distill_chain.log

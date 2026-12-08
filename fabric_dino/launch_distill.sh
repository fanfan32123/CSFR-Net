cd /data/anonym1/yf/fabric
export CUDA_VISIBLE_DEVICES=1
nohup /data/anonym1/anaconda3/envs/yolo26_env/bin/python -u - \
  > /data/anonym1/yf/fabric/fabric_dino/work_dirs/train_distill.log 2>&1 <<'PY' &
from ultralytics import YOLO
m = YOLO('/data/anonym1/yf/fabric/runs_v6/main_yolo26/weights/best.pt')
m.train(data='/data/anonym1/yf/fabric/data_distill.yaml',
        imgsz=1280,
        epochs=60,
        batch=8,
        lr0=0.001,
        patience=20,
        workers=2,
        cache=False,
        device=1,
        project='/data/anonym1/yf/fabric/runs_distill',
        name='yolo26_distill',
        exist_ok=True)
PY
echo "训练已启动 PID $!"

@echo off
REM ============================================================
REM  fabric_dino 一键环境安装（Windows，无 VS Build Tools 方案）
REM  适用：已装好与显卡匹配的 NVIDIA 驱动 + CUDA
REM  说明：mmcv/mmdet 走预编译 wheel，不需要编译器；
REM        仅当要用「源码可编辑安装」时才需要 VS Build Tools。
REM ============================================================
setlocal

REM 1) 建议新建独立环境（conda / venv 二选一）
REM    conda create -n dino-fabric python=3.10 -y && conda activate dino-fabric
REM    或： python -m venv .venv && .venv\Scripts\activate

REM 2) 安装 CUDA 版 PyTorch（这里用 cu121，按你本机 CUDA 选 cu118/cu121/cu124）
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121

REM 3) 基础依赖
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.1.0"

REM 4) 安装 mmdetection（预编译 wheel，无需编译）
pip install mmdet

REM 5) 仅用来获取 configs 目录（不编译），供放置自定义配置
if not exist mmdetection (
  git clone -b 3.x https://github.com/open-mmlab/mmdetection.git mmdetection
)

echo.
echo [完成] 环境已安装。下一步：
echo   1. 把 configs\custom_dino_r50_4scale_fabric.py 复制到 mmdetection\configs\dino\
echo   2. 运行 download_weights.bat 下载预训练权重
echo   3. 运行 run_train.bat 开始训练
pause

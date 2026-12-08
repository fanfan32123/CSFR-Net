@echo off
chcp 936 >nul
REM ============================================================
REM  下载 DINO-R50-4scale 在 COCO 上的预训练权重（微调初始化用）
REM  目标文件：checkpoints\dino_r50_4scale_12e_coco.pth  (约 251 MB)
REM  来源：MMDetection 官方 model zoo（metafile.yml 中的地址）
REM  注意：配置里 load_from 写死了这个文件名，请勿改名
REM ============================================================
setlocal
if not exist checkpoints mkdir checkpoints

echo 正在下载（约 251 MB，可能需要几分钟）...
powershell -NoProfile -Command "try { Invoke-WebRequest -Uri 'https://download.openmmlab.com/mmdetection/v3.0/dino/dino-4scale_r50_8xb2-12e_coco/dino-4scale_r50_8xb2-12e_coco_20221202_182705-55b2bba2.pth' -OutFile 'checkpoints\dino_r50_4scale_12e_coco.pth' -UseBasicParsing; Write-Host '下载完成' } catch { Write-Host '下载失败：' $_.Exception.Message; exit 1 }"

if not exist "checkpoints\dino_r50_4scale_12e_coco.pth" (
    echo.
    echo [失败] 文件未生成。请检查网络，或手动下载后放入 checkpoints\ 目录：
    echo https://download.openmmlab.com/mmdetection/v3.0/dino/dino-4scale_r50_8xb2-12e_coco/dino-4scale_r50_8xb2-12e_coco_20221202_182705-55b2bba2.pth
    pause
    exit /b 1
)

echo.
echo === 下载完成，校验文件大小（应约 251 MB）===
dir "checkpoints\dino_r50_4scale_12e_coco.pth"
pause

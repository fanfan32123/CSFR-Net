@echo off
REM 本机训练某个负责人名下的全部类别（Windows）
REM 用法: run_all.bat Sm [GPU编号] [其他 train.py 参数]
REM 例  : run_all.bat Sm 0 --imgsz 1024 --model yolo26m.pt

setlocal
if "%1"=="" (
  echo 用法: run_all.bat ^<Sm^|Yzh^|Xj^|Cc^> [GPU编号] [其他参数]
  exit /b 1
)
set OWNER=%1
set DEVICE=%2
if "%DEVICE%"=="" set DEVICE=0
shift & shift

echo ^>^>^> 负责人: %OWNER%   设备: %DEVICE%   附加参数: %1 %2 %3 %4 %5 %6
python train.py list %1 %2 %3 %4 %5 %6
python train.py train --owner %OWNER% --device %DEVICE% --copy %1 %2 %3 %4 %5 %6
python train.py report %1 %2 %3 %4 %5 %6
python train.py collect %1 %2 %3 %4 %5 %6
echo ^>^>^> 完成。请把 models\ 目录里的权重回传给负责人统一合并。
endlocal

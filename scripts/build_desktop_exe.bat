@echo off
chcp 65001 >nul
cd /d "%~dp0.."
if not exist ".venv\Scripts\activate.bat" (
  echo [!] Chua co moi truong ao .venv. Hay cai dat theo README.md truoc.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
python -m pip install --quiet pyinstaller
pyinstaller --noconfirm --clean --windowed ^
  --name BrainTumorMRI2D_App ^
  --paths . ^
  --exclude-module torch ^
  --exclude-module torchvision ^
  --exclude-module matplotlib ^
  --exclude-module streamlit ^
  --add-data "outputs\checkpoints\mobilenetv2_unet_2d_fp32.onnx;outputs\checkpoints" ^
  --add-data "outputs\checkpoints\light_multitask_unet_2d_fp32.onnx;outputs\checkpoints" ^
  --add-data "outputs\checkpoints\mobilenet_v2_cls_fp32.onnx;outputs\checkpoints" ^
  --collect-all onnxruntime ^
  app\desktop_app.py
echo.
echo [+] Dong goi xong! Mo thu muc: dist\BrainTumorMRI2D_App\BrainTumorMRI2D_App.exe
pause

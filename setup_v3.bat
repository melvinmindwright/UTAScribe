@echo off
setlocal
echo ============================================================
echo   UTAScribe v4.0.0-alpha39 — Isolated Windows Setup
echo   (Leaves your existing v2.6 folder completely untouched!)
echo ============================================================
echo.

if not exist "venv3\Scripts\python.exe" (
    echo [1/4] Creating isolated Python virtual environment: venv3 ...
    python -m venv venv3
    if errorlevel 1 (
        echo ERROR: Could not create venv3. Ensure Python 3.10 or 3.11 is on PATH.
        pause
        exit /b 1
    )
) else (
    echo [1/4] Existing venv3 detected — updating packages in place...
)

call venv3\Scripts\activate.bat
python -m pip install --upgrade pip wheel setuptools

echo.
echo [2/4] Installing UTAScribe v4.0.0-alpha39 dependencies (audio-separator, torchfcpe, pyworld, gradio)...
pip install -r requirements_v3.txt

echo.
echo [3/4] Locking CUDA PyTorch 2.5.1 + Torchvision 0.20.1 + Torchaudio 2.5.1 (RTX 4090 + MMS_FA)...
pip install --force-reinstall --no-deps torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121

echo.
echo [4/4] Quick verification check...
python -c "import torch, torchaudio, soundfile, gradio; print('CUDA:', torch.cuda.is_available(), '| Torch:', torch.__version__, '| Torchaudio:', torchaudio.__version__, '| MMS_FA:', hasattr(torchaudio.pipelines, 'MMS_FA'))"
python -c "import torchfcpe; print('torchfcpe: READY')" 2>nul || echo "torchfcpe: optional (will fall back to SwiftF0)"
python -c "import pyworld; print('pyworld WORLD D4C: READY')" 2>nul || echo "pyworld: optional (will use fast spectral tilt/CPP fallback)"

echo.
echo ============================================================
echo   Setup complete! Double-click run_studio_v3.bat to launch.
echo ============================================================
pause

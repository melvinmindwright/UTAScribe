@echo off
setlocal
echo ============================================================
echo   UTAScribe v3.8.1-alpha — Isolated Windows CUDA 12 Installer
echo ============================================================
echo.

if not exist "venv3\Scripts\python.exe" (
    echo [1/5] Creating isolated Python virtual environment: venv3 ...
    python -m venv venv3
    if errorlevel 1 (
        echo ERROR: Could not create venv3. Ensure Python 3.10 or 3.11 is on PATH.
        pause
        exit /b 1
    )
) else (
    echo [1/5] Existing venv3 detected — updating packages in place...
)

call venv3\Scripts\activate.bat
python -m pip install --upgrade pip wheel setuptools

echo.
echo [2/5] Installing UTAScribe dependencies (audio-separator, torchfcpe, pyworld, gradio)...
pip install -r requirements_v3.txt

echo.
echo [3/5] Locking CUDA 12 PyTorch 2.5.1 + Torchaudio 2.5.1 + CUDA 12 ONNX Runtime GPU...
pip install --force-reinstall --no-deps torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip uninstall -y onnxruntime onnxruntime-gpu >nul 2>&1
pip install "onnxruntime-gpu[cuda,cudnn]>=1.24.4,<1.27"

echo.
echo [4/5] Optional: OpenUtau-Chiaki (free DiffSinger voicebank for 1-click browser previews)
if exist "OpenUtau-Chiaki\OpenUtau.Cli.exe" (
    echo       OpenUtau-Chiaki already installed in .\OpenUtau-Chiaki — skipping.
    goto :verify
)
if exist "%LocalAppData%\OpenUtau.Chiaki\current\OpenUtau.Cli.exe" (
    echo       OpenUtau-Chiaki already installed in %%LocalAppData%%\OpenUtau.Chiaki — skipping.
    goto :verify
)
echo       Terms: https://chiaki.ch/en/character/chiaki#chiaki-terms
set "INSTALL_CHIAKI=Y"
set /p "INSTALL_CHIAKI=      Download & extract official OpenUtau-Chiaki portable build now? [Y/n]: "
if /i "%INSTALL_CHIAKI%"=="N" (
    echo       Skipping OpenUtau-Chiaki. (You can still export .ustx, .ust, and .svp normally.)
    goto :verify
)

echo       Fetching latest official OpenUtau-Chiaki Windows x64 portable release from GitHub...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference = 'Stop';" ^
  "$rel = Invoke-RestMethod -Uri 'https://api.github.com/repos/chiakich/OpenUtau-chiaki/releases/latest' -Headers @{ 'User-Agent' = 'UTAScribe-Installer' };" ^
  "$asset = $rel.assets | Where-Object { $_.name -match '(?i)win.*(x64|64).*\.zip$' -and $_.name -notmatch '(?i)(arm64|setup)' } | Select-Object -First 1;" ^
  "if (-not $asset) { $asset = $rel.assets | Where-Object { $_.name -match '(?i)win.*\.zip$' -and $_.name -notmatch '(?i)arm64' } | Select-Object -First 1 };" ^
  "if (-not $asset) { throw 'Could not find Windows portable zip in latest OpenUtau-Chiaki release.' };" ^
  "$zipPath = Join-Path $env:TEMP $asset.name;" ^
  "Write-Host ('      Downloading ' + $asset.name + '...');" ^
  "Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath;" ^
  "$dest = Join-Path (Get-Location) 'OpenUtau-Chiaki';" ^
  "if (Test-Path $dest) { Remove-Item -Recurse -Force $dest };" ^
  "Expand-Archive -Path $zipPath -DestinationPath $dest -Force;" ^
  "Remove-Item -Force $zipPath -ErrorAction SilentlyContinue;" ^
  "$cli = Get-ChildItem -Path $dest -Filter 'OpenUtau.Cli.exe' -Recurse | Select-Object -First 1;" ^
  "if ($cli -and ($cli.DirectoryName -ne $dest)) {" ^
  "  $sub = $cli.DirectoryName;" ^
  "  Get-ChildItem -Path $sub -Force | Move-Item -Destination $dest -Force;" ^
  "  Remove-Item -Recurse -Force $sub -ErrorAction SilentlyContinue;" ^
  "};" ^
  "if (Test-Path (Join-Path $dest 'OpenUtau.Cli.exe')) { Write-Host '      OpenUtau-Chiaki installed cleanly to .\OpenUtau-Chiaki' } else { Write-Warning '      Extracted, but OpenUtau.Cli.exe was not found at top level. Check .\OpenUtau-Chiaki.' }"
if errorlevel 1 (
    echo       [WARN] Automatic download did not complete. You can install manually anytime from:
    echo              https://github.com/chiakich/OpenUtau-chiaki/releases/latest
)

:verify
echo.
echo [5/5] Quick verification check...
python -c "import torch, torchaudio, soundfile, gradio, onnxruntime as ort; print('CUDA:', torch.cuda.is_available(), '| Torch:', torch.__version__, '| ORT EPs:', ort.get_available_providers(), '| MMS_FA:', hasattr(torchaudio.pipelines, 'MMS_FA'))"
python -c "import torchfcpe; print('torchfcpe: READY')" 2>nul || echo "torchfcpe: optional (will fall back to SwiftF0)"
python -c "import pyworld; print('pyworld WORLD D4C: READY')" 2>nul || echo "pyworld: optional (will use fast spectral tilt/CPP fallback)"

echo.
echo ============================================================
echo   Setup complete! Double-click run_studio_v3.bat to launch.
echo ============================================================
pause

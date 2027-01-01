from pathlib import Path
import shutil, struct, subprocess, sys, uuid, zlib, os

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import UTASCRIBE_MSI_VERSION, UTASCRIBE_VERSION

BUILD = ROOT / "build_msi_tmp"
STAGE = BUILD / "stage"
DIST = ROOT / "dist"
VERSION_MSI = UTASCRIBE_MSI_VERSION
MSI_NAME = f"UTAScribe-v{UTASCRIBE_VERSION}-x64.msi"
UPGRADE_CODE = "7E4B9A2C-3D51-4F8E-9B12-6C8A4D2E1F90"

def make_icon(ico_path: Path):
    w, h = 64, 64
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            dx, dy = x - 31.5, y - 31.5
            in_bg = (abs(dx) <= 28 and abs(dy) <= 28 and (abs(dx) + abs(dy) <= 48))
            bar = (abs(x - 20) <= 3 and 18 <= y <= 46) or (abs(x - 32) <= 3 and 12 <= y <= 52) or (abs(x - 44) <= 3 and 20 <= y <= 44)
            row += bytes((79, 209, 255, 255) if bar else ((28, 35, 68, 255) if in_bg else (0, 0, 0, 0)))
        rows.append(bytes(row))
    raw = b"".join(rows)
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    ico_path.write_bytes(struct.pack("<HHH", 0, 1, 1) + struct.pack("<BBBBHHII", w, h, 0, 0, 1, 32, len(png), 22) + png)

if BUILD.exists():
    shutil.rmtree(BUILD)
STAGE.mkdir(parents=True)
DIST.mkdir(parents=True, exist_ok=True)

for folder in ("src", "tools"):
    shutil.copytree(
        ROOT / folder, STAGE / folder,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "build_msi.py", "*.wav", "*.mp3", "*.svp", "*.ustx")
    )

for f in ("README.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "requirements_v3.txt"):
    src_file = ROOT / f
    if not src_file.exists():
        raise FileNotFoundError(f"Required release asset missing before MSI build: {src_file}")
    shutil.copy2(src_file, STAGE / f)

(STAGE / "first_run_setup.ps1").write_text(r"""$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force -Path "$PSScriptRoot\bin" | Out-Null

function Invoke-ResilientDownload {
    param([string[]]$Urls, [string]$OutFile)
    $curlExe = "$env:SystemRoot\System32\curl.exe"
    foreach ($u in $Urls) {
        Write-Host "  [*] Fetching: $u" -ForegroundColor DarkGray
        if (Test-Path $curlExe) {
            & $curlExe -fL --retry 4 --retry-delay 2 --connect-timeout 20 -o $OutFile $u
            if ($LASTEXITCODE -eq 0 -and (Test-Path $OutFile) -and (Get-Item $OutFile).Length -gt 0) { return }
        } else {
            try {
                Invoke-WebRequest -Uri $u -OutFile $OutFile -UseBasicParsing
                if ((Test-Path $OutFile) -and (Get-Item $OutFile).Length -gt 0) { return }
            } catch {}
        }
        Write-Host "  [!] Source unreachable, trying fallback mirror..." -ForegroundColor DarkYellow
    }
    throw "Download failed across all mirrors: $($Urls -join ', ')"
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  UTAScribe v__UTASCRIBE_VERSION__ - First-Run Environment Setup" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

if (-not (Test-Path "$env:SystemRoot\System32\msvcp140.dll") -or -not (Test-Path "$env:SystemRoot\System32\vcomp140.dll")) {
    Write-Host "[1/4] Installing Microsoft VC++ Runtime (required by PyTorch)..." -ForegroundColor Yellow
    $vc = "$env:TEMP\vc_redist.x64.exe"
    Invoke-ResilientDownload -Urls @("https://aka.ms/vs/17/release/vc_redist.x64.exe") -OutFile $vc
    Start-Process -FilePath $vc -ArgumentList "/install","/passive","/norestart" -Wait
} else {
    Write-Host "[1/4] Microsoft VC++ Runtime detected." -ForegroundColor Green
}

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue) -and -not (Test-Path "$PSScriptRoot\bin\ffmpeg.exe")) {
    Write-Host "[2/4] Downloading portable FFmpeg..." -ForegroundColor Yellow
    $ffz = "$env:TEMP\utascribe_ffmpeg.zip"
    Invoke-ResilientDownload -Urls @(
        "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
        "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
    ) -OutFile $ffz
    $ffx = "$env:TEMP\utascribe_ff_ext"
    if (Test-Path $ffx) { Remove-Item $ffx -Recurse -Force }
    Expand-Archive -Path $ffz -DestinationPath $ffx -Force
    Get-ChildItem -Path $ffx -Recurse -File | Where-Object { $_.Name -in @("ffmpeg.exe","ffprobe.exe") } | Copy-Item -Destination "$PSScriptRoot\bin\" -Force
    Remove-Item $ffz, $ffx -Recurse -Force -ErrorAction SilentlyContinue
} else {
    Write-Host "[2/4] FFmpeg detected." -ForegroundColor Green
}

$uv = "$PSScriptRoot\bin\uv.exe"
if (-not (Test-Path $uv)) {
    Write-Host "[3/4] Downloading fast Python bootstrapper (uv)..." -ForegroundColor Yellow
    $uvz = "$env:TEMP\utascribe_uv.zip"
    try {
        Invoke-ResilientDownload -Urls @(
            "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
        ) -OutFile $uvz
        Expand-Archive -Path $uvz -DestinationPath "$PSScriptRoot\bin" -Force
        Remove-Item $uvz -Force -ErrorAction SilentlyContinue
    } catch {
        Write-Host "  [!] Falling back to Astral mirror installer (releases.astral.sh)..." -ForegroundColor DarkYellow
        $uvPs1 = "$env:TEMP\uv_install.ps1"
        Invoke-ResilientDownload -Urls @("https://astral.sh/uv/install.ps1") -OutFile $uvPs1
        $env:UV_UNMANAGED_INSTALL = "$PSScriptRoot\bin"
        & powershell -NoProfile -ExecutionPolicy Bypass -File $uvPs1
        Remove-Item $uvPs1 -Force -ErrorAction SilentlyContinue
    }
}

$env:UV_PYTHON_INSTALL_DIR = "$PSScriptRoot\python_runtime"
if (-not (Test-Path "$PSScriptRoot\venv3\Scripts\python.exe")) {
    Write-Host "[3/4] Provisioning isolated Python 3.11.9 virtual environment..." -ForegroundColor Yellow
    & $uv venv "$PSScriptRoot\venv3" --python 3.11.9 --seed
    if ($LASTEXITCODE -ne 0) { throw "Failed to create venv3." }
}

Write-Host "[4/4] Installing UTAScribe dependencies & PyTorch 2.5.1 (CUDA 12.1 / CPU fallback)..." -ForegroundColor Yellow
& $uv pip install --python "$PSScriptRoot\venv3\Scripts\python.exe" -r "$PSScriptRoot\requirements_v3.txt"
if ($LASTEXITCODE -ne 0) { throw "Failed installing requirements_v3.txt." }
& $uv pip install --python "$PSScriptRoot\venv3\Scripts\python.exe" --reinstall --no-deps torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
if ($LASTEXITCODE -ne 0) { throw "Failed installing PyTorch." }
$prevEAP = $ErrorActionPreference; $ErrorActionPreference = "Continue"
& $uv pip uninstall --python "$PSScriptRoot\venv3\Scripts\python.exe" onnxruntime onnxruntime-gpu nvidia-cudnn-cu12
& $uv pip install --python "$PSScriptRoot\venv3\Scripts\python.exe" "onnxruntime-gpu>=1.20.1,<1.22" "pykakasi>=2.3.0"
if ($LASTEXITCODE -ne 0) { throw "Failed locking CUDA 12 onnxruntime-gpu." }
$ErrorActionPreference = $prevEAP
Write-Host "First-run setup complete!" -ForegroundColor Green
""".replace("__UTASCRIBE_VERSION__", UTASCRIBE_VERSION), encoding="utf-8")

(STAGE / "launch_helper.py").write_text("""from pathlib import Path
import runpy, socket, threading, time, webbrowser

app_txt = (Path(__file__).resolve().parent / "src" / "studio_app.py").read_text(encoding="utf-8", errors="ignore")
if "inbrowser=True" not in app_txt.replace(" ", ""):
    def _open():
        for _ in range(180):
            try:
                with socket.create_connection(("127.0.0.1", 7860), timeout=0.3):
                    webbrowser.open("http://127.0.0.1:7860")
                    return
            except OSError:
                time.sleep(0.5)
    threading.Thread(target=_open, daemon=True).start()

runpy.run_module("src.studio_app", run_name="__main__")
""", encoding="utf-8")

(STAGE / "launch_utascribe.bat").write_text("""@echo off
setlocal
cd /d "%~dp0"
set "PATH=%~dp0bin;%PATH%"
if not exist "venv3\\Scripts\\python.exe" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0first_run_setup.ps1"
    if errorlevel 1 (
        echo [!] First-run setup encountered an error.
        pause
        exit /b 1
    )
)
echo Launching UTAScribe Studio...
"venv3\\Scripts\\python.exe" "%~dp0launch_helper.py"
pause
""", encoding="utf-8")

ico_file = BUILD / "utascribe.ico"
make_icon(ico_file)

comp_refs = ["CmpCleanupDirs", "CmpStartMenuShortcut", "CmpDesktopShortcut"]
dir_ids = {"": "INSTALLFOLDER"}

def build_dir_xml(curr_dir: Path, rel_parts=()):
    lines = []
    for item in sorted(curr_dir.iterdir(), key=lambda p: (p.is_file(), p.name.lower())):
        if item.is_dir():
            sub_parts = rel_parts + (item.name,)
            sub_key = "/".join(sub_parts)
            sub_id = "DIR_" + uuid.uuid5(uuid.NAMESPACE_URL, sub_key).hex[:12].upper()
            dir_ids[sub_key] = sub_id
            lines.append(f'<Directory Id="{sub_id}" Name="{item.name}">')
            lines.extend(build_dir_xml(item, sub_parts))
            lines.append("</Directory>")
        else:
            f_rel = "/".join(rel_parts + (item.name,))
            h = uuid.uuid5(uuid.NAMESPACE_URL, "utascribe:" + f_rel).hex[:12].upper()
            guid = str(uuid.uuid5(uuid.NAMESPACE_URL, "utascribe-guid:" + f_rel)).upper()
            c_id, f_id = f"CMP_{h}", f"FIL_{h}"
            comp_refs.append(c_id)
            src_esc = str(item).replace("&", "&amp;")
            lines.append(
                f'<Component Id="{c_id}" Guid="{guid}">'
                f'<RegistryValue Root="HKCU" Key="Software\\MelvinMindwright\\UTAScribe\\Files" Name="{h}" Type="string" Value="{f_rel}" KeyPath="yes" />'
                f'<File Id="{f_id}" Source="{src_esc}" />'
                f'</Component>'
            )
    return lines

inner_xml = "\n".join(build_dir_xml(STAGE))
rm_folders = "\n".join(
    ['<RemoveFolder Id="RM_PROG" Directory="ProgramsDir" On="uninstall" />'] +
    [f'<RemoveFolder Id="RM_{did}" Directory="{did}" On="uninstall" />' for did in dir_ids.values()]
)
feat_refs = "\n".join(f'<ComponentRef Id="{cid}" />' for cid in comp_refs)

g_clean = str(uuid.uuid5(uuid.NAMESPACE_URL, "utascribe-static:CmpCleanupDirs")).upper()
g_start = str(uuid.uuid5(uuid.NAMESPACE_URL, "utascribe-static:CmpStartMenuShortcut")).upper()
g_desk  = str(uuid.uuid5(uuid.NAMESPACE_URL, "utascribe-static:CmpDesktopShortcut")).upper()

wxs = f"""<?xml version="1.0" encoding="UTF-8"?>
<Wix xmlns="http://wixtoolset.org/schemas/v4/wxs">
  <Package Name="UTAScribe Studio v{UTASCRIBE_VERSION}" Manufacturer="Melvin Mindwright" Version="{VERSION_MSI}"
           UpgradeCode="{UPGRADE_CODE}" Scope="perUser" Compressed="yes" InstallerVersion="500">
    <SummaryInformation Description="UTAScribe Vocal-to-SynthV/OpenUTAU Transcription Studio" />
    <MajorUpgrade AllowSameVersionUpgrades="yes" DowngradeErrorMessage="A newer version of [ProductName] is already installed." />
    <MediaTemplate EmbedCab="yes" CompressionLevel="high" />
    <Icon Id="UTAScribeIcon" SourceFile="{ico_file}" />
    <Property Id="ARPPRODUCTICON" Value="UTAScribeIcon" />
    <Property Id="ARPHELPLINK" Value="https://github.com/melvinmindwright/UTAScribe" />
    <StandardDirectory Id="LocalAppDataFolder">
      <Directory Id="ProgramsDir" Name="Programs">
        <Directory Id="INSTALLFOLDER" Name="UTAScribe">
          <Component Id="CmpCleanupDirs" Guid="{g_clean}">
            <RegistryValue Root="HKCU" Key="Software\\MelvinMindwright\\UTAScribe" Name="InstallDir" Type="string" Value="[INSTALLFOLDER]" KeyPath="yes" />
            {rm_folders}
          </Component>
          {inner_xml}
        </Directory>
      </Directory>
    </StandardDirectory>
    <StandardDirectory Id="ProgramMenuFolder">
      <Directory Id="AppProgramMenuDir" Name="UTAScribe">
        <Component Id="CmpStartMenuShortcut" Guid="{g_start}">
          <Shortcut Id="StartMenuShortcut" Name="UTAScribe Studio" Description="Launch UTAScribe Studio"
                    Target="[INSTALLFOLDER]launch_utascribe.bat" WorkingDirectory="INSTALLFOLDER" Icon="UTAScribeIcon" />
          <RemoveFolder Id="RmAppProgramMenuDir" On="uninstall" />
          <RegistryValue Root="HKCU" Key="Software\\MelvinMindwright\\UTAScribe" Name="StartMenuShortcut" Type="integer" Value="1" KeyPath="yes" />
        </Component>
      </Directory>
    </StandardDirectory>
    <StandardDirectory Id="DesktopFolder">
      <Component Id="CmpDesktopShortcut" Guid="{g_desk}">
        <Shortcut Id="DesktopShortcut" Name="UTAScribe Studio" Description="Launch UTAScribe Studio"
                  Target="[INSTALLFOLDER]launch_utascribe.bat" WorkingDirectory="INSTALLFOLDER" Icon="UTAScribeIcon" />
        <RegistryValue Root="HKCU" Key="Software\\MelvinMindwright\\UTAScribe" Name="DesktopShortcut" Type="integer" Value="1" KeyPath="yes" />
      </Component>
    </StandardDirectory>
    <Feature Id="MainFeature" Title="UTAScribe Studio" Level="1">{feat_refs}</Feature>
  </Package>
</Wix>"""

wxs_path = BUILD / "UTAScribe.wxs"
wxs_path.write_text(wxs, encoding="utf-8")

wix_exe = shutil.which("wix") or str(Path(os.environ["USERPROFILE"]) / ".dotnet" / "tools" / "wix.exe")
out_msi = DIST / MSI_NAME
subprocess.run([wix_exe, "build", "-arch", "x64", str(wxs_path), "-o", str(out_msi)], check=True)

(DIST / "Install_With_Verbose_Log.bat").write_text(f'@echo off\nmsiexec /i "%~dp0{MSI_NAME}" /L*v "%USERPROFILE%\\Desktop\\utascribe_msi_install.log"\npause\n', encoding="utf-8")
(DIST / "Test_UTAScribe_Sandbox.wsb").write_text(
    f"<Configuration>\n  <VGpu>Enable</VGpu>\n  <Networking>Enable</Networking>\n  <MemoryInMB>16384</MemoryInMB>\n"
    f"  <MappedFolders><MappedFolder><HostFolder>{DIST}</HostFolder><SandboxFolder>C:\\Users\\WDAGUtilityAccount\\Desktop\\MSI_Drop</SandboxFolder><ReadOnly>true</ReadOnly></MappedFolder></MappedFolders>\n"
    f"  <LogonCommand><Command>powershell.exe -NoProfile -ExecutionPolicy Bypass -Command \"Get-NetAdapter | Where-Object Status -eq 'Up' | Set-DnsClientServerAddress -ServerAddresses ('1.1.1.1','8.8.8.8'); ipconfig /flushdns\"</Command></LogonCommand>\n"
    f"</Configuration>\n",
    encoding="utf-8"
)

print(f"\n[SUCCESS] Built resilient MSI: {out_msi} ({out_msi.stat().st_size / 1024:.1f} KB)")


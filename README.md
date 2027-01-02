# UTAScribe Studio

> **Status: Experimental / Public Preview (`v4.0.0-alpha40`)** — UTAScribe is under active development. The default English pipeline (`MMS_FA` Phrase-Sandboxed Alignment + `OpenVPI GAME` + `FCPE`) and Japanese (`ja`) alpha pipeline produce ready-to-edit vocal projects, while newer features like `HubertFA` singing alignment are tagged `(Experimental)`. Bug reports, edge-case songs, and pull requests are welcome!

**UTAScribe** (`v4.0.0-alpha40`) is a free, local, 1-click vocal transcription, tuning, and Auto-Mix studio for **Synthesizer V Studio 2** (`.svp`), **OpenUTAU** (`.ustx`), and **classic UTAU** (`.ust`). Drop in any mixed song and its lyrics, and UTAScribe separates the lead vocal, detects tempo, extracts neural singing MIDI, continuous pitch/expression curves, and aligned syllable/mora notes — ready to open and render immediately.

> **Non-Commercial Model Weights Notice:** UTAScribe's source code is open source, and no model weights are bundled in this repository. On first run, the app automatically downloads third-party pretrained models — including **OpenVPI `GAME` v1.0.3** (`CC BY-NC-SA 4.0`), **Meta `MMS_FA`** (`CC BY-NC 4.0`), and optional **SingAlign / HubertFA** (`CC BY-NC-SA 4.0`) — which are licensed for **non-commercial use only**. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full licenses and attributions.

---

## What It Does

1. **Stage 1 — Stem Separation & De-Reverb (`audio-separator` + optional Meta `stem-fission`)**
   - Separates lead vocals and `off_vocal.wav` using **Mel-Band RoFormer** (`melband_roformer_big_beta6x.ckpt`) via `audio-separator`.
   - Optional karaoke backing-vocal split (`mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt`), Anvuew De-Reverb (`dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt`), and opt-in De-Echo (`dereverb-echo_mel_band_roformer_sdr_10.0169.ckpt`).
   - Also auto-detects the optional external **Meta `stem-fission` CLI** (`facebookresearch/stem-fission`) for de-reverb/separation when installed separately in the active environment.
   - Stems are cached per song so re-runs skip separation automatically.

2. **Stage 2 — Tempo, Neural Singing MIDI & Expression**
   - **Beats, Tempo & Meter Map (`auto` default):** Runs **Alluja `PhaseIt` v1.0** ONNX (`Apache 2.0`, auto-cached under `models/phaseit/`) for constant-BPM studio tracks and sustained multi-BPM plateau songs with integer time-signature / pre-roll support, and automatically falls back to **`CPJKU/beat_this`** on rubato or low-coherence tracks.
   - **Neural Singing MIDI (`OpenVPI GAME` v1.0.3):** `game_large` (default), `game_small`, or `heuristic` fallback runs locally via ONNX Runtime (`onnxruntime-gpu>=1.20.1,<1.22` for CUDA 12.1):
     - `encoder.onnx` and `segmenter.onnx` run on **`CUDAExecutionProvider`** (with DirectML/CPU fallback).
     - `dur2bd.onnx`, `bd2dur.onnx`, and `estimator.onnx` run on **`CPUExecutionProvider`** so 0-width `ReduceSum` axes never trip CUDA kernels.
     - For English tracks, scoped **FCPE phrase-end hold recovery** restores sustained open-phrase vowel endings cut off before rests.
   - **Continuous Pitch & Human Expression:** `torchfcpe` (CUDA) extracts frame-level F0 pitch curves and `pyworld` (WORLD D4C) extracts loudness, tension, breathiness, and voicing envelopes. **`expression_strength` defaults to `0.0`** so exported base notes stay clean and neutral until you choose to dial in human envelope intensity (`0.0–1.0`).

3. **Stage 3 — Lyric Alignment, Metadata Hygiene & Language Routing**
   - **LRCLIB Auto-Fetch & Metadata Sanitizer:** Fetches synced or plain lyrics via embedded audio tags (`ffprobe`) or cleaned filenames. Strips YouTube/downloader prefixes, resolution/rip suffixes (e.g., `Official Audio 003 1080p`), and non-sung lyric header/credit lines while preserving real numeric titles (`1979`, `Blink-182`, `21 Guns`).
   - **English Phrase-Sandboxed CTC Alignment (Default ON — `phrase_sandbox_align=True`):**
     - Combines dual-context `MMS_FA` emissions (full-stem + 24s overlapping chunks) with a 2D monotonic island-to-line DP matcher and emission-sliced local Viterbi sandboxes.
     - Skips wordless bridges, outros, and quiet solo bleed (decoupling soft fallback text from hard argmax skip costs), performs tiered LRC offset calibration with an unverified outlier guard, handles **plain-text enjambment reflow**, and applies `spaCy` shared-head syntactic phrase-boundary guards, P-center onset snapping, FCPE voicing-onset locks, and confidence-scaled pitch-step note snapping.
     - Can be toggled off (`--no-phrase-sandbox` or the Studio checkbox) for classic full-stem `MMS_FA`, or switched to experimental `HubertFA` (isolated into `<SongName>_HubertFA`).
   - **Japanese (`ja`) Alpha Pipeline:** Auto-detects Kana/Kanji lyrics (or selectable via Vocal Language), tokenizes moras via `pykakasi`, runs onset-first CTC/mora DP alignment with LRC offset calibration, intro-bleed skipping, peak-frame dead-CTC gating, and zero-coverage island recovery, and exports Romaji lyrics.

4. **Stage 4–5 — Multi-DAW Export, Preview & Auto-Mix**
   - Exports **`.svp`** (Synthesizer V Studio 2), **`.ustx`** (OpenUTAU / DiffSinger), and **`.ust`** (classic UTAU), plus `off_vocal.wav` and optional `backing_vocals.wav`.
   - In `.svp` projects, instrumental (`Off-Vocal (Mel-Band RoFormer)`) and backing (`Backing Vocals (RoFormer)`) tracks link **full resolved POSIX paths** so Synthesizer V renders waveforms reliably, and `Backing Vocals (RoFormer)` defaults to **unmuted** (`"mute": false`).
   - Optional headless OpenUtau/DiffSinger render, **Auto-Mix** (`pedalboard` + `pyloudnorm`), and acoustic QA preview inside the browser UI.

---

## Requirements

- **OS:** Windows 10/11 (64-bit)
- **Python:** 3.11 (provisioned automatically by the `.msi` installer; Python 3.10/3.11 for source setup)
- **GPU:** NVIDIA GPU with CUDA 12 drivers (tested on RTX 4090; CPU fallback works but is slower)
- **FFmpeg:** `ffmpeg` and `ffprobe` on `PATH` (downloaded automatically by the `.msi` installer if absent)

---

## Quick Start (Windows)

### Option A — Windows Installer (`.msi`)

Download and run **`UTAScribe-v4.0.0-alpha40-x64.msi`** from the Releases page, then launch **UTAScribe Studio** from the Start Menu or Desktop shortcut. On first launch, `first_run_setup.ps1` automatically provisions:
- Microsoft VC++ Runtime (if missing) & portable FFmpeg (if missing)
- Isolated Python 3.11.9 virtual environment (`venv3`) via `uv`
- PyTorch `2.5.1+cu121` / `torchaudio==2.5.1+cu121` / `torchvision==0.20.1+cu121`
- **`onnxruntime-gpu>=1.20.1,<1.22`** (CUDA 12.1 compatible) and **`pykakasi>=2.3.0`**

### Option B — From Source

1. **Clone or extract** this repository into a folder (for example, `G:\UTAScribe_v3`).
2. **Install dependencies** by double-clicking:
   ```bat
   setup_v3.bat
   ```
   This creates an isolated `venv3`, installs `requirements_v3.txt` (including `onnxruntime-gpu>=1.20.1,<1.22` and `pykakasi>=2.3.0`), and locks `torch==2.5.1+cu121`, `torchvision==0.20.1+cu121`, and `torchaudio==2.5.1+cu121`.
3. **If you need to re-pin CUDA 12 ONNX Runtime manually:**
   ```powershell
   .\venv3\Scripts\pip.exe uninstall -y onnxruntime onnxruntime-gpu nvidia-cudnn-cu12
   .\venv3\Scripts\pip.exe install "onnxruntime-gpu>=1.20.1,<1.22"
   ```
   *(Newer ONNX Runtime CUDA 13 builds conflict with PyTorch `cu121` and fall back to CPU.)*
4. **Launch UTAScribe Studio:**
   ```bat
   run_studio_v3.bat
   ```
   The Gradio interface opens automatically at `http://127.0.0.1:7860`.

---

## Using the Studio

- **Tab 1 (`1. Studio`):**
  1. Drop in an audio file (`.wav`, `.flac`, `.mp3`, `.m4a`, etc.).
  2. Click **Auto-Fetch Lyrics** (via LRCLIB) or paste your own lyrics (plain or LRC; Japanese Kana/Kanji is auto-detected).
  3. Click **Transcribe** to generate `.svp`, `.ustx`, `.ust`, and `off_vocal.wav`.
  4. *(Optional)* Open **Advanced Engine Options** to adjust Note Extractor (`game_large` / `game_small` / `heuristic`), toggle **Phrase-Sandboxed Alignment (English Beta)** (on by default), switch Lyric Aligner (`MMS_FA` default vs. `HubertFA` experimental), dial **Expression Strength** (default `0.0`), enable karaoke/de-echo, or pick your default SynthV singer.
- **Tab 2 (`2. Tools`):** Utilities for converting `.ustx` to `.svp`, headless DiffSinger rendering, Auto-Mix, and acoustic QA.

### CLI Usage

```powershell
.\venv3\Scripts\python.exe -m src.pipeline --help
# Disable English phrase-sandboxed alignment if you want classic full-stem MMS_FA:
.\venv3\Scripts\python.exe -m src.pipeline song.mp3 lyrics.txt --no-phrase-sandbox
```

---

## Repository Hygiene (For Contributors)

- **Do not commit** model checkpoints (`.ckpt`, `.onnx`, `.pth`), audio stems, voicebanks, or `venv3/` into Git. All models are downloaded automatically at runtime into the local cache directory.
- Keep `THIRD_PARTY_NOTICES.md` updated whenever adding a new model or dependency.
- `UTASCRIBE_VERSION` in `src/config.py` is the single source of truth for the app, `.svp`/`.ustx` track labels, CLI help, and `tools/build_msi.py` MSI packaging.

---

## Licensing & Attribution

- **UTAScribe source code:** Licensed under the **MIT License** (see [LICENSE](LICENSE)).
- **Third-party libraries & pretrained model weights:** Governed by their respective upstream licenses, including **CC BY-NC-SA 4.0** (OpenVPI `GAME`, SingAlign `HubertFA`), **CC BY-NC 4.0** (Meta `MMS_FA`), and **GPL-3.0** (`spotify/pedalboard`, `pykakasi`). Please review [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before redistributing or using outputs in commercial workflows.

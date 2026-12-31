# UTAScribe Studio

> **Status: Experimental / Public Preview (`v4.0.0-alpha38`)** — UTAScribe is under active development. The default pipeline (`MMS_FA` + `OpenVPI GAME` + `FCPE`) already produces usable vocal projects, while newer features like `HubertFA` singing alignment are tagged `(Experimental)` and actively being tuned. Bug reports, edge-case songs, and pull requests are welcome!

**UTAScribe** (`v4.0.0-alpha38`) is a free, local, 1-click vocal transcription, tuning, and Auto-Mix studio for **OpenUTAU** (`.ustx`), **classic UTAU** (`.ust`), and **Synthesizer V Studio 2** (`.svp`). Drop in any mixed song and its lyrics, and UTAScribe separates the lead vocal, extracts tempo, neural singing MIDI, continuous pitch/expression curves, and aligned syllable notes — ready to open and render immediately.

> **Non-Commercial Model Weights Notice:** UTAScribe's source code is open source, and no model weights are bundled in this repository. On first run, the app automatically downloads third-party pretrained models — including **OpenVPI `GAME` v1.0.3** (`CC BY-NC-SA 4.0`), **Meta `MMS_FA`** (`CC BY-NC 4.0`), and optional **SingAlign / HubertFA** (`CC BY-NC-SA 4.0`) — which are licensed for **non-commercial use only**. See [THIRD\_PARTY\_NOTICES.md](https://www.google.com/search?q=THIRD_PARTY_NOTICES.md) for full licenses and attributions.

---

## What It Does

1. **Stage 1 — Stem Separation & De-Reverb (`audio-separator`)**
   - Isolates the lead vocal and creates a clean `off_vocal.wav` using Mel-Band RoFormer (`melband_roformer_big_beta6x.ckpt`), optional karaoke backing-vocal removal (`mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt`), and Anvuew De-Reverb.
   - Stems are cached per song so re-runs skip separation automatically.
2. **Stage 2 — Tempo, Neural Singing MIDI & Expression**
   - **Beats & Tempo Map:** `CPJKU/beat_this` detects tempo and beat grid.
   - **Neural Singing MIDI:** **OpenVPI `GAME` v1.0.3** (`game_large` default, `game_small`, or `heuristic` fallback) extracts vocal note boundaries locally via ONNX Runtime, cached per song in `stems/game_notes_*.json`.
   - **Continuous Pitch & Human Expression:** `torchfcpe` (CUDA) extracts frame-level F0 pitch curves, and `pyworld` (WORLD D4C) extracts loudness, tension, breathiness, and voicing envelopes.
3. **Stage 3 — Lyric Alignment & Syllable Cleanup**
   - Auto-fetches lyrics from **LRCLIB** using embedded audio metadata (`ffprobe`) or clean filename parsing.
   - Aligns lyrics locally on GPU with **Meta `MMS_FA`** (`torchaudio`, stable default) — or optionally with **SingAlign / HubertFA** (`Experimental`, isolated into `<SongName>_HubertFA` so it never overwrites your stable track).
   - Applies P-center onset snapping, GAME note-boundary alignment, phrase-attack scoop recovery, and multi-syllable/continuation (`+` / `+~`) cleanup.
4. **Stage 4–5 — Multi-DAW Export, Preview & Auto-Mix**
   - Exports **`.ustx`** (OpenUTAU / DiffSinger), **`.ust`** (classic UTAU), **`.svp`** (Synthesizer V Studio 2, pre-linked to `off_vocal.wav` with Hybrid *AI Base + Human Envelope* curves), plus `off_vocal.wav`.
   - Optional headless OpenUtau/DiffSinger render, **Auto-Mix** (`pedalboard` + `pyloudnorm`), and acoustic QA preview inside the browser UI.

---

## Requirements

- **OS:** Windows 10/11 (64-bit)
- **Python:** 3.10 or 3.11 on `PATH`
- **GPU:** NVIDIA GPU with CUDA 12 drivers (tested on RTX 4090; CPU fallback works but is slower)
- **FFmpeg:** `ffmpeg` and `ffprobe` installed and available on `PATH`

---

## Quick Start (Windows)

1. **Clone or extract** this repository into a folder (for example, `G:\UTAScribe_v3`).
2. **Install dependencies** by double-clicking:
   ```bat
   setup_v3.bat
   ```
   This creates an isolated `venv3` virtual environment, installs packages from `requirements_v3.txt`, and locks `torch==2.5.1+cu121`, `torchvision==0.20.1+cu121`, and `torchaudio==2.5.1+cu121`.
3. **(Recommended for GPU-accelerated `GAME`)** Pin CUDA 12 ONNX Runtime so `GAME` runs on your GPU instead of CPU:
   ```powershell
   .\venv3\Scripts\pip.exe uninstall -y onnxruntime onnxruntime-gpu
   .\venv3\Scripts\pip.exe install "onnxruntime-gpu[cuda,cudnn]>=1.24.4,<1.27"
   ```
   *(ONNX Runtime `>= 1.27` targets CUDA 13 and will fall back to CPU alongside PyTorch `cu121`.)*
4. **Launch UTAScribe Studio:**
   ```bat
   run_studio_v3.bat
   ```
   The Gradio interface opens automatically at `http://127.0.0.1:7860`.

---

## Using the Studio

- **Tab 1 (`1. Studio`):**
  1. Drop in an audio file (`.wav`, `.flac`, `.mp3`, `.m4a`, etc.).
  2. Click **Auto-Fetch Lyrics** (via LRCLIB) or paste your own lyrics.
  3. Click **Transcribe** to generate `.ustx`, `.ust`, `.svp`, and `off_vocal.wav`.
  4. *(Optional)* Open **Advanced Engine Options** to switch the Note Extractor (`game_large` / `game_small` / `heuristic`), switch the Lyric Aligner (`MMS_FA` stable default vs. `HubertFA` experimental local singing aligner), toggle karaoke/dereverb options, or set your default SynthV singer.
- **Tab 2 (`2. Tools`):** Utilities for converting `.ustx` to `.svp`, headless DiffSinger rendering, Auto-Mix, and acoustic QA.

### CLI Usage

You can also run the pipeline directly from the command line:

```powershell
.\venv3\Scripts\python.exe -m src.pipeline --help
```

---

## Optional: HubertFA Local Singing Alignment (Experimental)

UTAScribe runs 100% locally with **no API keys or paid cloud services**. By default, Stage 3 uses **Meta `MMS_FA`** and writes to `output\<SongName>\`. Inside **Advanced Engine Options**, you can also test **SingAlign / HubertFA** (`Experimental`), which runs locally on your GPU and writes to an isolated `output\<SongName>_HubertFA\` folder so it never overwrites your stable project.

---

## Repository Hygiene (For Contributors)

- **Do not commit** model checkpoints (`.ckpt`, `.onnx`, `.pth`), audio stems, voicebanks, or `venv3/` into Git. All models are downloaded automatically at runtime into the local cache directory.
- Keep `THIRD_PARTY_NOTICES.md` updated whenever adding a new model or dependency.

---

## Licensing & Attribution

- **UTAScribe source code:** Licensed under the **MIT License** (see [LICENSE](https://www.google.com/search?q=LICENSE)).
- **Third-party libraries & pretrained model weights:** Governed by their respective upstream licenses, including **CC BY-NC-SA 4.0** (OpenVPI `GAME`, SingAlign `HubertFA`), **CC BY-NC 4.0** (Meta `MMS_FA`), and **GPL-3.0** (`spotify/pedalboard` installed separately via PyPI). Please review [THIRD\_PARTY\_NOTICES.md](https://www.google.com/search?q=THIRD_PARTY_NOTICES.md) before redistributing or using outputs in commercial workflows.


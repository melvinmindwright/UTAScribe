# Third-Party Notices & Model Attributions

UTAScribe does **not** bundle pretrained AI model weights, external DAWs, or voicebanks in this repository. All third-party libraries are installed from PyPI via `requirements_v3.txt`, and pretrained model weights (plus the optional `OpenUtau-Chiaki` preview renderer) are downloaded on demand from their official upstream hosts.

If you fork, redistribute, or use UTAScribe, please respect the license terms of every upstream project and model below — especially the **Non-Commercial (`NC`)** restrictions on the default neural note-extraction and forced-alignment weights.

## 1. Pretrained AI Models (Downloaded at Runtime)

### OpenVPI `GAME` v1.0.3 (Generative Adaptive MIDI Extractor)

* **Authors / Credit:** Team OpenVPI

* **Upstream Repository:** https://github.com/openvpi/GAME

* **ONNX Releases:** https://github.com/openvpi/GAME/releases (`GAME-1.0.3-large-onnx.zip`, `GAME-1.0.3-small-onnx.zip`)

* **Community Mirrors:** https://huggingface.co/aaatmy/game-large-onnx, https://huggingface.co/aaatmy/game-small-onnx

* **License:**

  * Inference code: **MIT License**

  * Pretrained `GAME-1.0` model weights: **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (`CC BY-NC-SA 4.0`)**

* **Notice:** Attribution to Team OpenVPI is required. Pretrained weights may not be used for commercial purposes.

### `SingAlign` / `HubertFA` (`hfa-english-fullweak-v2.ckpt` — English Singing Forced Aligner)

* **Authors / Credit:** `pymaster/SingAlign` (English singing weights), `wolfgitpr/HubertFA` & `qiuqiao/SOFA` (HubertFA architecture & Viterbi decoder), Meta AI (`facebook/hubert-base-ls960` SSL backbone)

* **Model & Upstream Repositories:** https://huggingface.co/pymaster/SingAlign, https://github.com/wolfgitpr/HubertFA, https://github.com/qiuqiao/SOFA, https://huggingface.co/facebook/hubert-base-ls960

* **Licenses:**

  * `HubertFA` / `SOFA` architecture code & `facebook/hubert-base-ls960`: **MIT License**

  * Pretrained `hfa-english-fullweak-v2.ckpt` English singing weights: **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (`CC BY-NC-SA 4.0`)**

* **Notice:** Downloaded automatically on first run (~54 MB into `models/hubertfa/`). Attribution is required, and the pretrained English singing alignment weights are for non-commercial use only.

### Meta AI `MMS_FA` (Massively Multilingual Speech Forced Aligner)

* **Authors / Credit:** Pratap et al., 2023 (*Scaling Speech Technology to 1,000+ Languages*), distributed via `torchaudio.pipelines.MMS_FA`

* **Documentation:** https://docs.pytorch.org/audio/main/generated/torchaudio.pipelines.MMS_FA.html

* **License:** **Creative Commons Attribution-NonCommercial 4.0 International (`CC BY-NC 4.0`)**

* **Notice:** Pretrained weights are for non-commercial use only and are downloaded automatically by `torchaudio` on first run.

### Alluja LLC `PhaseIt` v1.0 *(Optional / Auto Beat, Tempo & Meter Tracker)*

* **Authors / Credit:** Jack Hogan / Alluja LLC

* **Upstream Repositories:** https://github.com/Alluja-LLC/PhaseIt and https://huggingface.co/alluja/PhaseIt

* **License:** **Apache License 2.0** (code and pretrained `phaseit.onnx` weights)

* **Notice:** Un-gated public ONNX model (~82 MB, downloaded on demand into `models/phaseit/` only when `--beat-backend phaseit` or `auto` is selected). The 50 FPS dual-resolution mel extractor and RTS Kalman PLL / 27-state multi-meter Viterbi decoder in `src/stage2_phaseit.py` are adapted from `Alluja-LLC/PhaseIt` under the Apache License 2.0.

### CPJKU `beat_this`

* **Authors / Credit:** Francesco Foscarin, Jan Schlüter, Gerhard Widmer (Institute of Computational Perception, JKU Linz)

* **Upstream Repository:** https://github.com/CPJKU/beat_this

* **License:** **MIT License** (code and published model weights)

* **Upstream Data Note:** The authors note that some training audio files used to train the model were copyrighted or under limited Creative Commons licenses; users should assess suitability for their own use case.

### `FCPE` / `torchfcpe` (Fast Context-based Pitch Estimator)

* **Authors / Credit:** CNChTu / `torchfcpe` contributors

* **Upstream Repository:** https://github.com/CNChTu/FCPE

* **License:** **MIT License**

### Mel-Band RoFormer Stem Separation & De-Reverb Checkpoints

* **Wrapper:** `python-audio-separator` by Nomad Karaoke (https://github.com/nomadkaraoke/python-audio-separator — **MIT License**)

* **Default Checkpoints (downloaded on demand):**

  * `melband_roformer_big_beta6x.ckpt` (community-trained vocal separation checkpoint, `unwa`)

  * `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt` (`aufr33` / `viperx`)

  * `dereverb-echo_mel_band_roformer_sdr_10.0169.ckpt` / `dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt` (`anvuew`)

* **Notice:** These community-released weights are fetched directly via `audio-separator` and are not redistributed in this repository. Individual checkpoint terms vary and should be verified before any commercial deployment.

### Meta `stem-fission` *(Optional External CLI)*

* **Authors / Credit:** Meta FAIR (`facebookresearch/stem-fission`)

* **Upstream Repository:** https://github.com/facebookresearch/stem-fission

* **License:** **MIT License** (code and wrapper; requires a separate `torch>=2.11` / `torchcodec` environment if installed manually)

* **Notice:** Not bundled in this repository and not installed by `requirements_v3.txt` or the `.msi` installer. When detected on `PATH` or in the active venv, UTAScribe can optionally invoke `stem-fission` for Stage 1 de-reverb/separation.

### OpenUtau-Chiaki & CHiAKi (千亞紀) DiffSinger Voicebank *(Optional Preview Installer)*

* **Authors / Credit:** Voice by Suzukaze Chiaki; character design by Suzukaze Chiaki & ArmeCyan; illustration by shONe; `OpenUtau` by stakira & contributors.

* **Official Page & Full Terms:** https://chiaki.ch/en/character/chiaki#chiaki-terms

* **Official Releases:** https://github.com/chiakich/OpenUtau-chiaki/releases/latest and https://huggingface.co/chiakic/chiaki-diffsinger

* **Licenses:**

  * `OpenUtau` application core: **MIT License**

  * `chiaki_vocoder` (NSF-HiFiGAN): **Apache License 2.0**

  * CHiAKi DiffSinger voicebank: **`chiaki-voicebank-terms`** (custom free voicebank license; Chinese version prevails if translations differ)

* **Notice:** Never bundled in this repository — `setup_v3.bat` only offers to download the official `OpenUtau-Chiaki` release directly from GitHub with user consent. Rendered audio (personal or commercial, including guide vocals) is permitted with credit (e.g., `Vocal: CHiAKi (DiffSinger)` or `Guide Vocal: CHiAKi (DiffSinger)`). Do not redistribute the voicebank standalone, extract/fine-tune its weights, or use shONe's portrait/icon on merchandise or unrelated works.

## 2. Open-Source Python Libraries

| Library | Upstream | License | 
| ----- | ----- | ----- | 
| `audio-separator` | https://github.com/nomadkaraoke/python-audio-separator | MIT | 
| `beat_this` | https://github.com/CPJKU/beat_this | MIT | 
| `torchfcpe` | https://github.com/CNChTu/FCPE | MIT | 
| `pyworld` (WORLD Vocoder wrapper) | https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder | MIT (WORLD C++ core: Modified BSD) | 
| `pedalboard` | https://github.com/spotify/pedalboard | **GNU GPL v3.0** (includes JUCE / VST3 SDK under GPLv3) | 
| `pykakasi` | https://codeberg.org/miurahr/pykakasi | **GNU GPL v3.0** | 
| `spaCy` | https://github.com/explosion/spaCy | MIT | 
| `stem-fission` *(optional external CLI)* | https://github.com/facebookresearch/stem-fission | MIT | 
| `faster-whisper` | https://github.com/SYSTRAN/faster-whisper | MIT | 
| `onnxruntime` / `onnxruntime-gpu` | https://github.com/microsoft/onnxruntime | MIT | 
| `torch` / `torchaudio` / `torchvision` | https://github.com/pytorch/pytorch | BSD-3-Clause | 
| `gradio` | https://github.com/gradio-app/gradio | Apache-2.0 | 
| `transformers` | https://github.com/huggingface/transformers | Apache-2.0 | 
| `numpy`, `scipy`, `soundfile`, `pyloudnorm`, `ruamel.yaml`, `g2p-en` | PyPI | BSD / MIT / Apache-2.0 | 

> **GPL-3.0 Compatibility Note:** Because Stage 5 Auto-Mix imports `spotify/pedalboard` (GPL-3.0) and Japanese mora tokenization uses `pykakasi` (GPL-3.0), distributing UTAScribe as a combined application with those packages requires GPL-3.0 compatibility. If you prefer a permissive MIT distribution, keep GPL-3.0 libraries as optional user-installed extras or swap them to permissive alternatives.

## 3. External Services & Optional Integrations (Not Bundled)

* **LRCLIB** (https://lrclib.net/docs): Open, free public lyrics API queried on demand when the user clicks *Auto-Fetch Lyrics*. Please identify your client via `User-Agent` and respect LRCLIB's rate limits.


* **Other OpenUtau / DiffSinger Voicebanks** (https://github.com/stakira/OpenUtau): Individual voicebanks carry their own creator terms and are never bundled with UTAScribe.

* **Synthesizer V Studio 2 & Voice Databases**: Commercial software by Dreamtonics / third-party voice providers. UTAScribe contains no Synthesizer V code or voicebank assets and only exports standard `.svp` JSON project files.
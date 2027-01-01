"""Stage 1: Vocal Separation, Backing-Vocal Removal, and De-Echo / De-Reverb (GPU/CUDA)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import List, Optional

import numpy as np

from .config import PipelineConfig


@dataclass
class SeparationOutputs:
    off_vocal_wav: Path
    lead_dry_wav: Path
    raw_vocals_wav: Optional[Path] = None
    lead_align_wav: Optional[Path] = None
    backing_vocals_wav: Optional[Path] = None


def _rms_db(wav_path: Path) -> float:
    """Return RMS loudness in dBFS (-120.0 if silent/unreadable)."""
    if not wav_path.exists():
        return -120.0
    try:
        import soundfile as sf

        data, _sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        rms = float(np.sqrt(np.mean(data ** 2)))
        if rms <= 1e-6:
            return -120.0
        return float(20.0 * np.log10(rms))
    except Exception:
        return -120.0



def measure_integrated_lufs(wav_path: Path) -> float:
    """v3.9.0: Estimate integrated loudness (LUFS) using ITU-R BS.1770 K-weighting approximation.

    Falls back to RMS dBFS if scipy is unavailable. Returns -70.0 for silent/missing files.
    """
    if not wav_path or not wav_path.exists():
        return -70.0
    try:
        import soundfile as sf

        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        if data.size == 0:
            return -70.0
        try:
            from scipy.signal import butter, sosfilt

            nyq = 0.5 * float(sr)
            hp_norm = max(0.001, min(0.45, 60.0 / nyq))
            sos_hp = butter(2, hp_norm, btype="highpass", output="sos")
            weighted = sosfilt(sos_hp, data, axis=0)
        except Exception:
            weighted = data
        block_len = max(1, int(round(0.4 * sr)))
        hop = max(1, block_len // 4)
        n_frames = weighted.shape[0]
        if n_frames < block_len:
            ms = float(np.mean(weighted ** 2))
            return float(-0.691 + 10.0 * np.log10(max(ms, 1e-10)))
        energies = []
        for start in range(0, n_frames - block_len + 1, hop):
            seg = weighted[start : start + block_len]
            ms = float(np.sum(np.mean(seg ** 2, axis=0)))
            if ms > 1e-10:
                l_blk = -0.691 + 10.0 * np.log10(ms)
                if l_blk > -70.0:
                    energies.append((l_blk, ms))
        if not energies:
            return -70.0
        ungated_l = -0.691 + 10.0 * np.log10(float(np.mean([e[1] for e in energies])))
        rel_gate = ungated_l - 10.0
        gated_ms = [e[1] for e in energies if e[0] >= rel_gate]
        if not gated_ms:
            return float(ungated_l)
        return float(-0.691 + 10.0 * np.log10(float(np.mean(gated_ms))))
    except Exception:
        return _rms_db(wav_path)


def _pick_stem(paths: List[str], keywords: tuple[str, ...], exclude: tuple[str, ...] = ()) -> Optional[Path]:
    """Match stem output filename cleanly in keyword priority order, ignoring excluded labels."""
    for kw in keywords:
        for p in paths:
            name = Path(p).name.lower()
            if any(ex in name for ex in exclude):
                continue
            if kw in name:
                return Path(p)
    return None


def _resolve_outputs(stems_dir: Path, raw_list: List[str]) -> List[str]:
    return [str(stems_dir / Path(f).name) if not Path(f).is_absolute() else f for f in raw_list]


def build_consonant_preserved_vocal(
    lead_dry_wav: Path,
    pre_dereverb_wav: Path,
    out_wav: Path,
    mix: float = 0.18,
    hp_cutoff_hz: float = 3500.0,
) -> Path:
    """Blend high-frequency (>3.5 kHz) pre-dereverb air/consonants into dry vocal for Step 3 alignment.

    Keeps lead_dry.wav ultra-clean for Step 2B pitch/expression extraction while restoring soft
    unvoiced consonants (s, t, f, h, sh) that aggressive de-reverb/de-echo models can thin out.
    """
    if mix <= 0.0 or not lead_dry_wav.exists() or not pre_dereverb_wav.exists():
        return lead_dry_wav
    if lead_dry_wav.resolve() == pre_dereverb_wav.resolve():
        return lead_dry_wav

    try:
        from scipy.signal import butter, sosfiltfilt
        import soundfile as sf

        dry, sr_dry = sf.read(str(lead_dry_wav), dtype="float32", always_2d=True)
        pre, sr_pre = sf.read(str(pre_dereverb_wav), dtype="float32", always_2d=True)
        if sr_dry != sr_pre or dry.size == 0 or pre.size == 0:
            return lead_dry_wav

        n_len = min(dry.shape[0], pre.shape[0])
        ch = min(dry.shape[1], pre.shape[1])
        dry_trim = dry[:n_len, :ch]
        pre_trim = pre[:n_len, :ch]

        nyq = 0.5 * float(sr_dry)
        norm_cut = min(0.95, max(0.01, hp_cutoff_hz / nyq))
        if n_len > 32 and norm_cut < 0.90:
            sos = butter(4, norm_cut, btype="highpass", output="sos")
            high_band = sosfiltfilt(sos, pre_trim, axis=0).astype(np.float32)
        else:
            high_band = pre_trim

        blended = dry_trim + float(np.clip(mix, 0.0, 0.5)) * high_band

        # v3.0.6 Chorus Formant Guard: if de-reverb/de-echo hollows out any 250 ms window by >6 dB
        # (common on double-tracked rock/pop choruses), restore pre-dereverb vocal body in that window
        # for lead_align.wav so MMS_FA forced alignment never goes deaf during choruses.
        win = max(64, int(round(0.25 * sr_dry)))
        step = max(32, win // 2)
        dry_mono = np.mean(dry_trim, axis=1)
        pre_mono = np.mean(pre_trim, axis=1)
        restore_gain = np.zeros(n_len, dtype=np.float32)
        for i0 in range(0, n_len, step):
            i1 = min(n_len, i0 + win)
            r_dry = float(np.sqrt(np.mean(dry_mono[i0:i1] ** 2) + 1e-10))
            r_pre = float(np.sqrt(np.mean(pre_mono[i0:i1] ** 2) + 1e-10))
            if r_pre > 0.015 and r_pre > 2.0 * r_dry:  # >6 dB attenuation on active singing
                restore_gain[i0:i1] = np.maximum(restore_gain[i0:i1], 0.65)
        if np.any(restore_gain > 0.0):
            k_len = max(16, int(round(0.04 * sr_dry)))
            restore_gain = np.convolve(restore_gain, np.ones(k_len, dtype=np.float32) / k_len, mode="same")
            g = restore_gain[:, None]
            blended = (1.0 - g) * blended + g * pre_trim

        peak = float(np.max(np.abs(blended))) if blended.size else 1.0
        if peak > 0.98:
            blended = blended / peak * 0.96

        sf.write(str(out_wav), blended, sr_dry)
        return out_wav
    except Exception as exc:
        print(f"[Stage 1C] Note: consonant-preserved stem skipped ({exc}); using lead_dry.wav.")
        return lead_dry_wav


def _detect_separator_accel() -> tuple[bool, int]:
    """Detect CUDA availability and pick a safe VRAM-aware batch size for audio-separator."""
    try:
        import torch
        if not torch.cuda.is_available():
            return False, 1
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gb >= 12.0:
            return True, 4
        if vram_gb >= 7.5:
            return True, 2
        return True, 1
    except Exception:
        return False, 1


def _release_cuda_cache() -> None:
    try:
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _build_separator(
    model_cache_dir: Path,
    output_dir: Path,
    ensemble_preset: Optional[str] = None,
):
    """Create an audio-separator Separator with automatic CUDA FP16 autocast and safe batching."""
    from audio_separator.separator import Separator

    use_cuda, batch_size = _detect_separator_accel()
    base_kwargs = {
        "model_file_dir": str(model_cache_dir),
        "output_dir": str(output_dir),
        "output_format": "WAV",
    }
    if ensemble_preset is not None:
        base_kwargs["ensemble_preset"] = ensemble_preset

    accel_kwargs = dict(base_kwargs)
    if use_cuda:
        accel_kwargs["use_autocast"] = True
        accel_kwargs["mdxc_params"] = {
            "segment_size": 256,
            "override_model_segment_size": False,
            "batch_size": batch_size,
            "overlap": 4,
            "pitch_shift": 0,
        }
        accel_kwargs["mdx_params"] = {
            "hop_length": 1024,
            "segment_size": 256,
            "overlap": 0.25,
            "batch_size": batch_size,
            "enable_denoise": False,
        }
        accel_kwargs["vr_params"] = {
            "batch_size": min(batch_size * 2, 8),
            "window_size": 512,
            "aggression": 5,
            "enable_tta": False,
            "enable_post_process": False,
            "post_process_threshold": 0.2,
            "high_end_process": False,
        }
    try:
        return Separator(**accel_kwargs)
    except TypeError:
        return Separator(**base_kwargs)




def _find_stem_fission_exe() -> Optional[str]:
    """Locate the stem-fission CLI executable in the active venv or PATH."""
    import sys
    scripts_dir = Path(sys.executable).resolve().parent
    for cand in (scripts_dir / "stem-fission.exe", scripts_dir / "stem-fission"):
        if cand.exists():
            return str(cand)
    return shutil.which("stem-fission")


def _run_stem_fission(
    model_name: str,
    input_wav: Path,
    out_dir: Path,
    weights_dir: Path,
    stems: tuple[str, ...] = ("vocals",),
) -> Path:
    """Run Meta's stem-fission CLI and return the path to the generated vocals.wav."""
    import os
    import subprocess
    exe = _find_stem_fission_exe()
    if not exe:
        raise RuntimeError("stem-fission CLI not found in venv or PATH.")
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if _detect_separator_accel()[0] else "cpu"
    cmd = [
        exe,
        "--model", model_name,
        "--stems", *stems,
        "--quality", "medium",
        "--output-dir", str(out_dir),
        "--weights-dir", str(weights_dir),
        "--device", device,
        str(input_wav),
    ]
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if os.name == "nt":
        # Auto-discover FFmpeg shared DLL directories (WinGet / local bin) so torchcodec loads cleanly
        extra_bins = []
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            winget_root = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
            if winget_root.exists():
                for av_dll in winget_root.glob("Gyan.FFmpeg.Shared*/*/bin/avutil-*.dll"):
                    extra_bins.append(str(av_dll.parent))
                    break
        proj_bin = Path(__file__).resolve().parent.parent / "bin"
        if proj_bin.exists():
            extra_bins.append(str(proj_bin))
        if extra_bins:
            env["PATH"] = os.pathsep.join(extra_bins) + os.pathsep + env.get("PATH", "")
    print(f"[Stem Fission] Running {model_name} on {device} (stems={','.join(stems)})...", flush=True)
    proc = subprocess.run(cmd, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"stem-fission failed (exit {proc.returncode}). Check the terminal output above for details.")
    _release_cuda_cache()
    # Output is written to OUTPUT_DIR/<song_stem>/vocals.wav
    expected = out_dir / input_wav.stem / "vocals.wav"
    if expected.exists():
        return expected
    matches = sorted(out_dir.rglob("vocals.wav"))
    if matches:
        return matches[-1]
    raise RuntimeError(f"stem-fission finished but vocals.wav was not found under {out_dir}")


def _subtract_vocal_for_off_vocal(mix_wav: Path, vocal_wav: Path, out_wav: Path) -> Path:
    """Derive off_vocal.wav by subtracting isolated vocals from the original mixture."""
    import soundfile as sf
    mix, sr_m = sf.read(str(mix_wav), dtype="float32", always_2d=True)
    voc, sr_v = sf.read(str(vocal_wav), dtype="float32", always_2d=True)
    if sr_v != sr_m:
        import librosa
        voc = librosa.resample(voc.T, orig_sr=sr_v, target_sr=sr_m).T
    if voc.shape[1] == 1 and mix.shape[1] == 2:
        voc = np.repeat(voc, 2, axis=1)
    elif mix.shape[1] == 1 and voc.shape[1] == 2:
        mix = np.repeat(mix, 2, axis=1)
    n = min(len(mix), len(voc))
    inst = mix[:n] - voc[:n]
    peak = float(np.max(np.abs(inst))) if inst.size else 0.0
    if peak > 0.99:
        inst = inst * (0.99 / peak)
    sf.write(str(out_wav), inst, sr_m, subtype="PCM_16")
    return out_wav


def _run_dereverb_model(
    model_name: str,
    rev_in: Path,
    step1c_dir: Path,
    model_cache_dir: Path,
) -> Optional[Path]:
    """Run a single de-reverb/de-echo checkpoint (Stem Fission or audio-separator) and return the dry stem path."""
    if str(model_name).startswith("stem-fission:"):
        sf_model = str(model_name).split(":", 1)[1].strip() or "dereverb-v1-Large"
        return _run_stem_fission(sf_model, rev_in, step1c_dir, model_cache_dir, stems=("vocals",))
    sep_rev = _build_separator(model_cache_dir, step1c_dir)
    sep_rev.load_model(model_filename=model_name)
    rev_paths = _resolve_outputs(step1c_dir, sep_rev.separate(str(rev_in)))
    del sep_rev
    _release_cuda_cache()
    dry_stem = _pick_stem(
        rev_paths,
        (
            "(dry)",
            "(noreverb)",
            "(no reverb)",
            "(no_reverb)",
            "(no echo)",
            "(noecho)",
            "dry",
            "noreverb",
            "no_reverb",
            "no reverb",
            "no_echo",
        ),
        exclude=("(no dry)", "no dry", "no_dry", "nodry", "(reverb)", "_reverb", "(echo)", "_echo", "(wet)"),
    )
    if dry_stem is not None and _rms_db(dry_stem) > -55.0:
        return dry_stem
    return None


def separate_and_clean_vocals(
    song_path: Path,
    work_dir: Path,
    cfg: PipelineConfig,
) -> SeparationOutputs:
    """Run BS-RoFormer vocal split -> optional Karaoke split -> Mel-Band RoFormer De-Echo/De-Reverb."""
    stems_dir = work_dir / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)
    cfg.model_cache_dir.mkdir(parents=True, exist_ok=True)

    off_vocal_target = work_dir / "off_vocal.wav"
    lead_dry_target = work_dir / "lead_dry.wav"
    lead_align_target = work_dir / "lead_align.wav"
    raw_vocals_clean = stems_dir / "raw_vocals.wav"

    if song_path.suffix.lower() not in (".wav", ".flac", ".mp3", ".ogg"):
        import subprocess
        conv_wav = work_dir / "stems" / f"{song_path.stem}_input.wav"
        conv_wav.parent.mkdir(parents=True, exist_ok=True)
        if not conv_wav.exists():
            print(f"          [Stage 1] Converting {song_path.suffix} -> WAV via ffmpeg...")
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(song_path), "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(conv_wav)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        song_path = conv_wav

    if cfg.vocal_only:
        shutil.copy2(song_path, lead_dry_target)
        return SeparationOutputs(
            off_vocal_wav=off_vocal_target,
            lead_dry_wav=lead_dry_target,
            raw_vocals_wav=lead_dry_target,
            lead_align_wav=lead_dry_target,
        )

    mode_tag = "deecho" if cfg.use_deecho_model else "dereverb"
    back_tag = "backing" if cfg.keep_backing_in_off_vocal else "pure"
    vp_tag = "sf_" + cfg.vocal_preset.split(":", 1)[1].lower().replace("-", "") if str(cfg.vocal_preset).startswith("stem-fission:") else "roformer"
    stamp_file = stems_dir / f"stage1_v400_{vp_tag}_{mode_tag}_{back_tag}.stamp"
    # Reuse cache only if generated by v3.0 with matching de-echo/backing mode and audible vocals
    if (
        stamp_file.exists()
        and off_vocal_target.exists()
        and lead_dry_target.exists()
        and _rms_db(lead_dry_target) > -45.0
    ):
        print(f"[Stage 1] Reusing cached ({mode_tag}) off_vocal.wav and lead_dry.wav")
        cached_raw = raw_vocals_clean if raw_vocals_clean.exists() else lead_dry_target
        cached_align = lead_dry_target
        if not cfg.skip_dereverb and cfg.consonant_restore_mix > 0.0:
            if lead_align_target.exists() and _rms_db(lead_align_target) > -45.0:
                cached_align = lead_align_target
            else:
                pre_rev = stems_dir / "step1c" / "input_audio.wav"
                donor = pre_rev if pre_rev.exists() else cached_raw
                cached_align = build_consonant_preserved_vocal(
                    lead_dry_target, donor, lead_align_target, mix=cfg.consonant_restore_mix
                )
        cached_backing = work_dir / "backing_vocals.wav"
        return SeparationOutputs(
            off_vocal_wav=off_vocal_target,
            lead_dry_wav=lead_dry_target,
            raw_vocals_wav=cached_raw,
            lead_align_wav=cached_align,
            backing_vocals_wav=cached_backing if cached_backing.exists() else None,
        )

    step1a_stamp = stems_dir / f"step1a_{vp_tag}.stamp"
    # Step 1A: Vocals vs. Instrumental (Meta Stem Fission or RoFormer)
    if step1a_stamp.exists() and raw_vocals_clean.exists() and off_vocal_target.exists() and _rms_db(raw_vocals_clean) > -45.0:
        print(f"[Stage 1A] Reusing cached Step 1A ({vp_tag}) raw_vocals.wav & off_vocal.wav...")
        current_vocal = raw_vocals_clean
    else:
        print(f"[Stage 1A] Separating vocals & off-vocal (preset={cfg.vocal_preset})...")
        step1a_dir = stems_dir / "step1a"
        step1a_dir.mkdir(parents=True, exist_ok=True)
        if str(cfg.vocal_preset).startswith("stem-fission:"):
            sf_model = str(cfg.vocal_preset).split(":", 1)[1].strip() or "v1-Large"
            vocals_path = _run_stem_fission(sf_model, song_path, step1a_dir, cfg.model_cache_dir, stems=("vocals",))
            shutil.copy2(vocals_path, raw_vocals_clean)
            _subtract_vocal_for_off_vocal(song_path, raw_vocals_clean, off_vocal_target)
        else:
            if cfg.vocal_preset.lower().endswith((".ckpt", ".onnx", ".pth", ".yaml")):
                sep_main = _build_separator(cfg.model_cache_dir, step1a_dir)
                sep_main.load_model(model_filename=cfg.vocal_preset)
            else:
                sep_main = _build_separator(cfg.model_cache_dir, step1a_dir, ensemble_preset=cfg.vocal_preset)
                sep_main.load_model()
            step1a_in = step1a_dir / f'input_audio{song_path.suffix.lower() or ".wav"}'
            if not step1a_in.exists():
                shutil.copy2(song_path, step1a_in)
            main_paths = _resolve_outputs(step1a_dir, sep_main.separate(str(step1a_in)))
            del sep_main
            _release_cuda_cache()

            vocals_path = _pick_stem(main_paths, ("(vocals)", "_vocals", "vocals"), exclude=("instrumental", "no_vocals"))
            inst_path = _pick_stem(main_paths, ("(instrumental)", "instrumental", "no_vocals", "other"))
            if vocals_path is None:
                raise RuntimeError(f"Could not locate vocal stem in outputs: {main_paths}")
            if inst_path is not None:
                shutil.copy2(inst_path, off_vocal_target)
            shutil.copy2(vocals_path, raw_vocals_clean)
        step1a_stamp.write_text("ok", encoding="utf-8")
        current_vocal = raw_vocals_clean
        print(f"          Step 1A vocal RMS: {_rms_db(current_vocal):.1f} dBFS")

    # Step 1B: Karaoke split (either to strip backing from lead AND/OR mix backing into off_vocal.wav)
    if (not cfg.skip_karaoke) or cfg.keep_backing_in_off_vocal:
        print(f"[Stage 1B] Isolating lead vocal / stripping harmonies (preset={cfg.karaoke_preset})...")
        step1b_dir = stems_dir / "step1b"
        step1b_dir.mkdir(parents=True, exist_ok=True)
        kara_in = step1b_dir / "input_audio.wav"
        shutil.copy2(current_vocal, kara_in)
        if cfg.karaoke_preset.lower().endswith((".ckpt", ".onnx", ".pth", ".yaml")):
            sep_kara = _build_separator(cfg.model_cache_dir, step1b_dir)
            sep_kara.load_model(model_filename=cfg.karaoke_preset)
        else:
            sep_kara = _build_separator(cfg.model_cache_dir, step1b_dir, ensemble_preset=cfg.karaoke_preset)
            sep_kara.load_model()
        kara_paths = _resolve_outputs(step1b_dir, sep_kara.separate(str(kara_in)))
        del sep_kara
        _release_cuda_cache()
        lead_only = _pick_stem(
            kara_paths,
            ("(vocals)", "(lead", "vocals", "lead"),
            exclude=("instrumental", "backing", "other"),
        )
        if not cfg.skip_karaoke:
            if lead_only is not None and _rms_db(lead_only) > -55.0:
                current_vocal = lead_only
                print(f"          Step 1B lead vocal RMS: {_rms_db(current_vocal):.1f} dBFS")
            else:
                print(f"[Stage 1B] Warning: karaoke lead stem silent or missing ({kara_paths}); keeping Step 1A vocal.")

        backing_vocals_target = work_dir / "backing_vocals.wav"
        backing_stem = _pick_stem(
            kara_paths,
            ("(instrumental)", "instrumental", "backing", "other"),
            exclude=("(vocals)", "lead"),
        )
        if backing_stem is not None and _rms_db(backing_stem) > -65.0:
            shutil.copy2(backing_stem, backing_vocals_target)
            print(f"          Saved separated backing-vocal stem: backing_vocals.wav ({_rms_db(backing_vocals_target):.1f} dBFS)")

        if cfg.keep_backing_in_off_vocal and off_vocal_target.exists():
            if backing_stem is not None and _rms_db(backing_stem) > -65.0:
                import soundfile as sf

                shutil.copy2(off_vocal_target, work_dir / "off_vocal_pure.wav")
                inst_a, sr_a = sf.read(str(off_vocal_target), dtype="float32", always_2d=True)
                back_a, sr_b = sf.read(str(backing_stem), dtype="float32", always_2d=True)
                n_len = min(inst_a.shape[0], back_a.shape[0])
                ch = min(inst_a.shape[1], back_a.shape[1])
                mixed = inst_a[:n_len, :ch] + back_a[:n_len, :ch]
                peak = float(np.max(np.abs(mixed))) if mixed.size else 1.0
                if peak > 0.98:
                    mixed = mixed / peak * 0.96
                sf.write(str(off_vocal_target), mixed, sr_a)
                print("          Mixed backing vocals into off_vocal.wav (pure backup saved as off_vocal_pure.wav).")
            else:
                print("[Stage 1B] Note: backing-vocal stem was silent/not found; keeping pure off_vocal.wav.")

    # Step 1C: De-Echo + De-Reverb (v3.0 primary: Dereverb-Echo Mel-Band RoFormer with automatic fallback)
    pre_dereverb_vocal = current_vocal
    dereverb_applied = False
    if not cfg.skip_dereverb:
        step1c_dir = stems_dir / "step1c"
        step1c_dir.mkdir(parents=True, exist_ok=True)
        rev_in = step1c_dir / "input_audio.wav"
        shutil.copy2(current_vocal, rev_in)

        primary_model = cfg.dereverb_model if cfg.use_deecho_model else cfg.dereverb_fallback_model
        fallback_model = cfg.dereverb_fallback_model if primary_model != cfg.dereverb_fallback_model else None

        dry_stem = None
        try:
            print(f"[Stage 1C] Removing reverb & delay echoes ({primary_model})...")
            dry_stem = _run_dereverb_model(primary_model, rev_in, step1c_dir, cfg.model_cache_dir)
        except Exception as exc:
            print(f"[Stage 1C] Primary model ({primary_model}) unavailable: {exc}")

        if dry_stem is None and fallback_model:
            try:
                print(f"[Stage 1C] Falling back to de-reverb model ({fallback_model})...")
                dry_stem = _run_dereverb_model(fallback_model, rev_in, step1c_dir, cfg.model_cache_dir)
            except Exception as exc2:
                print(f"[Stage 1C] Fallback de-reverb also failed ({exc2}); keeping previous vocal.")

        if dry_stem is not None:
            current_vocal = dry_stem
            dereverb_applied = True
            print(f"          Step 1C dry vocal RMS: {_rms_db(current_vocal):.1f} dBFS")
        else:
            print("[Stage 1C] Warning: de-reverb/de-echo dry stem unavailable; keeping previous vocal.")

    shutil.copy2(current_vocal, lead_dry_target)

    # Build a consonant-preserved alignment stem for Step 3 alignment while keeping lead_dry.wav ultra-dry
    align_vocal = lead_dry_target
    if dereverb_applied and cfg.consonant_restore_mix > 0.0:
        align_vocal = build_consonant_preserved_vocal(
            lead_dry_target,
            pre_dereverb_vocal,
            lead_align_target,
            mix=cfg.consonant_restore_mix,
        )
        if align_vocal == lead_align_target:
            print(
                f"          Built consonant-preserved alignment stem (lead_align.wav, "
                f"{int(round(cfg.consonant_restore_mix * 100))}% >3.5 kHz blend)."
            )

    stamp_file.write_text(f"v3.0-{mode_tag}", encoding="utf-8")
    final_backing = work_dir / "backing_vocals.wav"
    return SeparationOutputs(
        off_vocal_wav=off_vocal_target,
        lead_dry_wav=lead_dry_target,
        raw_vocals_wav=raw_vocals_clean,
        lead_align_wav=align_vocal,
        backing_vocals_wav=final_backing if final_backing.exists() else None,
    )

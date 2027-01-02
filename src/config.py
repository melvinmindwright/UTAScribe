"""Configuration dataclasses for UTAScribe v3.1 (Rock Punch Expression & Auto-Mix)."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


UTASCRIBE_VERSION = "4.0.0-alpha40"


def _derive_msi_version(semver: str) -> str:
    """Derive a WiX 4-part numeric ProductVersion (major.minor.build.0) from UTASCRIBE_VERSION."""
    import re
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)(?:-(?:alpha|beta|rc)(\d+))?$", semver.strip())
    if not m:
        raise ValueError(f"Unsupported UTASCRIBE_VERSION format for MSI: {semver!r}")
    major, minor, patch, pre = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
    build = int(pre) if pre is not None else patch
    return f"{major}.{minor}.{build}.0"


UTASCRIBE_MSI_VERSION = _derive_msi_version(UTASCRIBE_VERSION)

VOICE_RANGE_PRESETS: Dict[str, Tuple[float, float]] = {
    "Low (Bass / Baritone: 60-850 Hz)": (60.0, 850.0),
    "Standard (Full Vocal: 65-1400 Hz)": (65.0, 1400.0),
    "High (Soprano / Falsetto: 120-1600 Hz)": (120.0, 1600.0),
}

NOTE_EXTRACTOR_PRESETS: Dict[str, str] = {
    "OpenVPI GAME v1.0.3 Large (Neural Singing MIDI — Recommended)": "game_large",
    "OpenVPI GAME v1.0.3 Small (Fast Neural Singing MIDI)": "game_small",
    "Classic F0 Heuristic (Vibrato Slicer)": "heuristic",
}

LYRIC_ALIGNER_PRESETS: Dict[str, str] = {
    "MMS_FA (Stable Default — Proven Timing)": "mms_fa",
    "HubertFA English (Experimental — Saves to _HubertFA Folder)": "hubertfa",
}

F0_BACKEND_PRESETS: Dict[str, str] = {
    "Auto (FCPE CUDA -> SwiftF0 Fallback)": "auto",
    "FCPE (Fast Neural F0 on CUDA)": "fcpe",
    "SwiftF0 (Classic Lightweight CPU)": "swiftf0",
}

EXPRESSION_PRESETS: Dict[str, str] = {
    "Rock Punch (Default — Full Voicing, Low Breath)": "rock_punch",
    "Natural Singer (Balanced)": "natural",
    "Airy Ballad (Soft / Breathy)": "airy_ballad",
}



COMMON_SYNTHV_SINGERS = [
    "ANRI Arcane RDX",
    "(None — Pick Manually in SynthV)",
    "Natalie",
    "Solaria",
    "Eleanor Forte AI",
    "Kasane Teto AI",
    "Asterian",
    "Felicia",
    "Sheena",
    "Mai",
    "Kevin",
    "Ninezero",
    "Ritchy",
    "Hayden",
]



def _has_stem_fission_cli() -> bool:
    """Return True if Meta's stem-fission CLI is installed in the active venv or PATH."""
    import shutil
    import sys
    scripts_dir = Path(sys.executable).resolve().parent
    for cand in (scripts_dir / "stem-fission.exe", scripts_dir / "stem-fission"):
        if cand.exists():
            return True
    return shutil.which("stem-fission") is not None


def detect_hardware_defaults() -> dict:
    """Inspect CUDA availability, VRAM, and stem-fission availability for optimal first-run defaults."""
    has_sf = _has_stem_fission_cli()
    cuda_ok = False
    vram_gb = 0.0
    gpu_name = "CPU"
    try:
        import torch
        if torch.cuda.is_available():
            cuda_ok = True
            props = torch.cuda.get_device_properties(0)
            vram_gb = float(props.total_memory) / (1024 ** 3)
            gpu_name = str(props.name)
    except Exception:
        pass

    if cuda_ok and vram_gb >= 10.0 and has_sf:
        return {
            "vocal_preset": "melband_roformer_big_beta6x.ckpt",
            "dereverb_fallback_model": "stem-fission:dereverb-v1-Small",
            "skip_dereverb": False,
            "summary": f"{gpu_name} ({vram_gb:.0f} GB VRAM) -> CUDA + Mel-Band RoFormer & Stem Fission dereverb-v1-Small",
        }
    if cuda_ok and vram_gb >= 6.0 and has_sf:
        return {
            "vocal_preset": "stem-fission:v1-Small",
            "dereverb_fallback_model": "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
            "skip_dereverb": False,
            "summary": f"{gpu_name} ({vram_gb:.0f} GB VRAM) -> CUDA + Stem Fission v1-Small & Anvuew De-Reverb",
        }
    if cuda_ok:
        return {
            "vocal_preset": "melband_roformer_big_beta6x.ckpt",
            "dereverb_fallback_model": "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
            "skip_dereverb": False,
            "summary": f"{gpu_name} ({vram_gb:.0f} GB VRAM) -> CUDA + Mel-Band RoFormer & Anvuew De-Reverb",
        }
    return {
        "vocal_preset": "melband_roformer_big_beta6x.ckpt",
        "dereverb_fallback_model": "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
        "skip_dereverb": True,
        "summary": "CPU mode -> Mel-Band RoFormer (De-Reverb skipped by default for speed)",
    }


@dataclass
class PipelineConfig:
    """End-to-end configuration for UTAScribe v3.1."""

    # Output & caching
    output_dir: Path = field(default_factory=lambda: Path("output"))
    model_cache_dir: Path = field(default_factory=lambda: Path("models"))

    # Stage 1: Vocal Separation & De-Echo / De-Reverb
    vocal_only: bool = False
    skip_karaoke: bool = True   # Opt-in (--karaoke): karaoke models often strip double-tracked lead vocals
    keep_backing_in_off_vocal: bool = False  # Mix karaoke backing harmonies back into off_vocal.wav
    export_backing_track: bool = True  # v3.9.0: Export Stage 1B backing stem as an optional muted track in .svp
    skip_dereverb: bool = False
    use_deecho_model: bool = False  # v3.0.6: Default to Anvuew De-Reverb (preserves double-tracked choruses); opt-in De-Echo for heavy delay
    consonant_restore_mix: float = 0.18  # Blend high-freq (>3.5 kHz) pre-dereverb consonants for Step 3 alignment
    vocal_preset: str = "auto"  # v4.0-alpha29: auto-selects Stem Fission / RoFormer by GPU VRAM
    karaoke_preset: str = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
    dereverb_model: str = "dereverb-echo_mel_band_roformer_sdr_10.0169.ckpt"
    dereverb_fallback_model: str = (
        "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt"
    )

    def __post_init__(self) -> None:
        if str(self.vocal_preset).strip().lower() == "auto":
            hw = detect_hardware_defaults()
            self.vocal_preset = hw["vocal_preset"]
            if self.dereverb_fallback_model == "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt":
                self.dereverb_fallback_model = hw["dereverb_fallback_model"]
            if hw.get("skip_dereverb") and not self.use_deecho_model:
                self.skip_dereverb = True
            print(f"[Hardware Auto-Config] {hw['summary']}")

    # Stage 2: Tempo, Neural F0 & Acoustic Expression
    device: str = "cuda"
    f0_backend: str = "auto"  # "auto" (FCPE -> SwiftF0), "fcpe", or "swiftf0"
    note_extractor: str = "game_large"  # v3.6.0: "game_large" | "game_small" | "heuristic"
    game_language: str = "en"
    game_nsteps: int = 8
    game_seg_threshold: float = 0.2
    game_seg_radius: int = 2
    game_est_threshold: float = 0.2
    beat_backend: str = "auto"  # "auto" (default: PhaseIt w/ beat_this fallback) | "beat_this" | "phaseit"
    constant_bpm: bool = False
    default_bpm: float = 120.0
    bpm_multiplier: float = 1.0  # 0.5 = half-time, 1.0 = normal, 2.0 = double-time
    auto_normalize_bpm: bool = True  # Fold half/double-time outliers into 85..170 BPM when bpm_multiplier == 1.0
    bpm_norm_min: float = 85.0
    bpm_norm_max: float = 170.0
    pitch_hold_ms: float = 50.0  # v3.0.4: catch fast 16th-note words ("eye", "for", "my")
    vibrato_seg_median_ms: float = 180.0  # v3.0: Full 5.5 Hz vibrato cycle (180 ms) for note segmentation
    loudness_gate_db: float = -38.0
    echo_tail_drop_db: float = 18.0       # Suppress discrete delay echoes >= 18 dB quieter than recent vocal peak
    echo_tail_ceiling_db: float = -36.0   # Only apply echo-tail gate below -36 dBFS (never touches normal vocals)
    echo_tail_window_sec: float = 1.0     # Causal lookback window for trailing delay echoes
    f0_confidence_threshold: float = 0.55
    fmin_hz: float = 65.0    # C2 (MIDI 36) — full bass-to-soprano vocal range
    fmax_hz: float = 1400.0  # F6 (MIDI 89) — captures high soprano & falsetto belts

    # Stage 2C: Multi-Parameter Human Expression Extraction (Hybrid "AI Base + Human Envelope")
    enable_human_expression: bool = True   # Extract tension, breathiness, voicing, loudness from lead_dry.wav
    expression_preset: str = "rock_punch"  # v3.1.0: "rock_punch" | "natural" | "airy_ballad"
    expression_strength: float = 0.0      # 0.0..1.0 intensity scaling for SynthV & DiffSinger curves
    enable_tension_curve: bool = True      # Spectral tilt + CPP -> SynthV tension / DiffSinger tenc
    enable_breathiness_curve: bool = True  # WORLD D4C / HNR -> SynthV breathiness / DiffSinger brec
    enable_voicing_curve: bool = True      # Periodic ratio -> SynthV voicing / DiffSinger voic
    enable_gender_curve: bool = False      # Optional subtle formant shift -> SynthV gender / DiffSinger genc

    # Stage 3: Forced Alignment, P-Center Vowel-Onset Snap & Cross-Referencing
    lyric_aligner: str = "mms_fa"      # v3.7.3: "mms_fa" (stable default) | "hubertfa" (experimental, separate _HubertFA project)
    phrase_sandbox_align: bool = True   # Default ON for English: 2D island-to-line matcher + emission-sliced CTC sandbox
    enable_pcenter_snap: bool = True   # v3.0: Snap consonant-initial word starts to acoustic vowel P-center
    enable_fcpe_onset_lock: bool = True  # v3.9.0: Lock post-rest & unvoiced-consonant starts to exact FCPE voicing onset
    fcpe_onset_max_shift_ms: float = 55.0  # v3.9.0: Max forward shift to lock onto FCPE voicing onset
    enable_syntactic_boundary_guard: bool = True  # v3.9.4: Local spaCy + line-break syntactic phrase-boundary cross-reference
    vocal_language: str = "en"  # v4.0.0: Isolated language router ("en" | "ja")
    jp_aligner_backend: str = "auto"  # v4.0.0: Japanese forced aligner ("auto" | "sofa_ja" | "hubertfa_ja" | "heuristic")
    game_boundary_snap_ms: float = 190.0  # v3.6.1: Snap early word starts to GAME pitch-change note boundaries
    pcenter_max_shift_ms: float = 40.0  # Max forward shift from consonant onset to vowel nucleus
    min_note_ticks: int = 30  # Fallback floor (1/16th of a quarter note at 480 PPQ)
    min_note_ms: float = 45.0  # Millisecond-aware minimum note duration (safe across half/double-time BPMs)
    low_confidence_threshold: float = 0.18
    min_word_split_gap_sec: float = 0.04
    keep_adlibs: bool = True  # v3.9.0: Retain isolated wordless ad-lib vowel islands ("oo", "oh", "a")
    adlib_min_duration_sec: float = 0.30
    adlib_min_isolation_sec: float = 0.25  # Must be separated from neighbor words by >= 250 ms
    adlib_lyric: str = "a"
    adlib_auto_vowel: bool = True  # v3.9.0: Classify isolated ad-lib vowels ("oo", "oh", "a")
    legato_bridge_max_ms: float = 160.0  # Bridge tiny intra-phrase consonant gaps (<= 160 ms) for smooth legato
    max_continuation_gap_ms: float = 150.0  # Never stretch a word across >150 ms silence to reach an orphan '+'/'+~'
    short_word_min_pad_ms: float = 110.0  # Give ultra-short words (< 95 ms) room to articulate into trailing rests
    short_note_spike_max_ms: float = 95.0  # Guard short consonant-onset notes against isolated pitch spikes
    short_note_spike_semitones: int = 3  # Clamp isolated >3-semitone spikes on short notes to nearer neighbor

    # Stage 4: OpenUTAU (.ustx) & Synthesizer V Studio 2 (.svp) Export
    resolution: int = 480
    phonemizer: str = "OpenUtau.Core.DiffSinger.DiffSingerEnglishPhonemizer"
    pitd_simplify_epsilon_cents: float = 8.0
    pitd_smooth_sigma: float = 1.5   # Smooth raw F0 micro-jitter in pitd
    pitd_max_cents: int = 350        # Prevent harsh octave/consonant cliff spikes
    enable_dyn_curve: bool = True    # Extract vocal loudness envelope from lead_dry.wav
    export_svp: bool = True          # Also export native Synthesizer V Studio 2 (.svp) JSON project
    svp_default_singer: str = "ANRI Arcane RDX"     # v3.2.0: Auto-load this SynthV voice database when opening .svp
    svp_vocal_mode: str = ""         # Optional SynthV vocalModePreset (e.g. Power, Solid, Clear)
    svp_include_pitch_delta: bool = False  # Keep False for Hybrid "AI Base + Human Envelope" (instantMode=True)
    enable_dynamic_mix_calibration: bool = True  # v3.9.0: Auto-calibrate .svp mixer faders from off_vocal integrated LUFS
    svp_target_off_vocal_lufs: float = -18.0  # v3.9.0: Target instrumental loudness in .svp mix
    enable_ustx_realism_pass: bool = False  # v3.9.0: Optional .ustx breath markers + dynamic velocity pass (off by default)
    export_legacy_ust: bool = True


VOCAL_LANGUAGE_PRESETS = {
    "English (en)": "en",
    "Japanese (ja — Alpha)": "ja",
}


def safe_project_slug(raw_stem: str, max_len: int = 56) -> str:
    """Sanitize and deterministically truncate long audio filenames for Windows MAX_PATH safety."""
    import hashlib, re
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (raw_stem or "project").strip()).strip(" ._")
    if not s:
        s = "project"
    if len(s) <= max_len:
        return s
    digest = hashlib.sha1(raw_stem.encode("utf-8", errors="ignore")).hexdigest()[:8]
    keep = max(16, max_len - 9)
    return f"{s[:keep].rstrip(' ._-')}_{digest}"

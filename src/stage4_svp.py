"""Stage 4B: Native Synthesizer V Studio 2 (.svp JSON) Exporter — Hybrid 'AI Base + Human Envelope'."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import uuid

from .config import UTASCRIBE_VERSION, PipelineConfig
from .stage2_tempo_pitch import TimeAxis
from .stage3_align import AlignedNote

BLICKS_PER_QUARTER = 705_600_000


def ticks_to_blicks(ticks: int, resolution: int = 480) -> int:
    """Convert OpenUTAU ticks (480 PPQ) to Synthesizer V blicks (705,600,000 PPQ)."""
    if ticks <= 0:
        return 0
    if resolution == 480:
        return int(ticks) * 1_470_000
    return int(round(float(ticks) * (BLICKS_PER_QUARTER / float(resolution))))


# v3.8.9o: SynthV Studio 2 Pro 2.3.0 English G2P safety maps
# - Apostrophe-less g-dropped "-in" words trigger an iy->eh vowel-reduction bug in SV2 2.3.0
#   ("believin" -> "beleven", "readin" -> "reddin"); normalizing to "-ing" fixes G2P cleanly.
_SVP_GDROP_TO_ING: Dict[str, str] = {
    "believin": "believing", "readin": "reading", "nothin": "nothing", "somethin": "something",
    "leavin": "leaving", "feelin": "feeling", "breathin": "breathing", "shinin": "shining",
    "drivin": "driving", "movin": "moving", "runnin": "running", "comin": "coming",
    "goin": "going", "waitin": "waiting", "cryin": "crying", "tryin": "trying",
    "dancin": "dancing", "singin": "singing", "talkin": "talking", "walkin": "walking",
    "thinkin": "thinking", "lookin": "looking", "livin": "living", "lovin": "loving",
    "givin": "giving", "makin": "making", "takin": "taking", "fallin": "falling",
    "callin": "calling", "holdin": "holding", "tellin": "telling", "dreamin": "dreaming",
    "screamin": "screaming", "bleedin": "bleeding", "burnin": "burning", "turnin": "turning",
    "fightin": "fighting", "hidin": "hiding", "ridin": "riding", "slidin": "sliding",
    "smilin": "smiling", "lyin": "lying", "dyin": "dying", "flyin": "flying",
}

# Explicit ARPAbet syllable overrides for informal contractions SynthV G2P mispronounces (e.g. "kinda" -> "kin-da")
_SVP_INFORMAL_PHONEMES: Dict[str, Tuple[str, ...]] = {
    "kinda": ("k ay n", "d ah"),
    "wanna": ("w aa", "n ah"),
    "gonna": ("g aa", "n ah"),
    "gotta": ("g aa", "t ah"),
    "outta": ("aw", "t ah"),
    "sorta": ("s ao r", "t ah"),
    "tryna": ("t r ay", "n ah"),
    "lemme": ("l eh", "m iy"),
    "gimme": ("g ih", "m iy"),
}


_JP_ROMAJI_TOKENS = frozenset({
    "a", "i", "u", "e", "o", "n",
    "ka", "ki", "ku", "ke", "ko", "ga", "gi", "gu", "ge", "go",
    "sa", "shi", "su", "se", "so", "za", "ji", "zu", "ze", "zo",
    "ta", "chi", "tsu", "te", "to", "da", "de", "do",
    "na", "ni", "nu", "ne", "no",
    "ha", "hi", "fu", "he", "ho", "ba", "bi", "bu", "be", "bo", "pa", "pi", "pu", "pe", "po",
    "ma", "mi", "mu", "me", "mo", "ya", "yu", "yo",
    "ra", "ri", "ru", "re", "ro", "wa", "wi", "we", "wo",
    "kya", "kyu", "kyo", "gya", "gyu", "gyo",
    "sha", "shu", "sho", "ja", "ju", "jo",
    "cha", "chu", "cho", "nya", "nyu", "nyo",
    "hya", "hyu", "hyo", "bya", "byu", "byo", "pya", "pyu", "pyo",
    "mya", "myu", "myo", "rya", "ryu", "ryo",
    "fa", "fi", "fe", "fo", "ti", "di", "tu", "du", "va", "vi", "vu", "ve", "vo",
    "she", "je", "che", "tsa", "tsi", "tse", "tso", "br",
})


def _is_embedded_english_lyric(lyric: str, prev_was_eng: bool = False) -> bool:
    tok = (lyric or "").strip().lower()
    if not tok:
        return False
    if tok in ("+", "-"):
        return prev_was_eng
    if tok.isascii() and any(c.isalpha() for c in tok) and tok not in _JP_ROMAJI_TOKENS:
        return True
    return False


def map_openutau_lyric_to_svp(lyric: str) -> str:
    """Convert OpenUTAU EN-to-JA continuation markers to Synthesizer V syntax."""
    s = (lyric or "").strip()
    if s == "+~":
        return "-"  # Melisma / extend current syllable across pitch change
    if s == "+":
        return "+"  # Advance to next syllable of multi-syllable word
    low = s.lower().rstrip("'")
    if low in _SVP_GDROP_TO_ING:
        return _SVP_GDROP_TO_ING[low]
    return s or "a"


def _empty_parameters() -> dict:
    return {
        "pitchDelta": {"mode": "linear", "points": []},
        "vibratoEnv": {"mode": "cubic", "points": []},
        "loudness": {"mode": "cubic", "points": []},
        "tension": {"mode": "cubic", "points": []},
        "breathiness": {"mode": "cubic", "points": []},
        "voicing": {"mode": "cubic", "points": []},
        "gender": {"mode": "cubic", "points": []},
    }



def _portable_audio_ref(audio_path: Path, svp_out: Path) -> str:
    return audio_path.resolve().as_posix()


def _build_svp_dict(
    project_name: str,
    tempos: List[Tuple[int, float]],
    notes_tuples: List[Tuple[int, int, int, str]],
    pitd_xs: List[int],
    pitd_ys: List[int],
    resolution: int = 480,
    off_vocal_rel_path: Optional[str] = None,
    off_vocal_duration_sec: float = 0.0,
    include_pitch_delta: bool = False,
    expression_points: Optional[Dict[str, List[float]]] = None,
    singer_name: str = "",
    vocal_mode: str = "",
    off_vocal_gain_db: float = -6.0,
    backing_rel_path: Optional[str] = None,
    backing_duration_sec: float = 0.0,
    vocal_language: str = "en",
    meters: Optional[List[Tuple[int, int, int]]] = None,
) -> dict:
    """Build a valid Synthesizer V Studio 2 AI (.svp, v146) JSON dictionary.

    v3.0 Hybrid 'AI Base + Human Envelope' paradigm:
      - Keeps musicalType='singing' and instantMode=True so SynthV Studio 2's AI pitch engine
        handles clean, artifact-free note transitions and vibrato.
      - Injects the real singer's orthogonal loudness, tension, breathiness, voicing (and optional
        gender) cubic parameter curves directly into mainGroup.parameters.
    """
    lead_uuid = str(uuid.uuid4())
    tempo_entries = [
        {"position": ticks_to_blicks(pos, resolution), "bpm": float(bpm)}
        for pos, bpm in (tempos or [(0, 120.0)])
    ]

    # Rebalance crushed same-pitch 2-syllable splits using local BPM at each note
    rebalanced = [list(t) for t in notes_tuples]
    sorted_tempos = sorted(tempos or [(0, 120.0)], key=lambda x: x[0])

    def _local_ticks_per_ms(tick_pos: int) -> float:
        bpm_loc = float(sorted_tempos[0][1])
        for tp, tb in sorted_tempos:
            if tp <= tick_pos:
                bpm_loc = float(tb)
            else:
                break
        return (bpm_loc * float(resolution)) / 60000.0

    for idx in range(len(rebalanced) - 1):
        p1, d1, t1, l1 = rebalanced[idx]
        p2, d2, t2, l2 = rebalanced[idx + 1]
        tpms_local = _local_ticks_per_ms(p1)
        crushed_thresh_ticks = max(20, int(round(80.0 * tpms_local)))
        if (
            l2 == "+"
            and l1 not in ("+", "+~", "-")
            and t1 == t2
            and 0 <= (p2 - (p1 + d1)) <= 20
            and d1 < crushed_thresh_ticks
            and d2 >= int(2.2 * d1)
            and (d1 + d2) >= int(160.0 * tpms_local)
        ):
            total_span = (p2 + d2) - p1
            new_d1 = max(d1, int(round(total_span * 0.42)))
            new_d2 = max(15, total_span - new_d1)
            rebalanced[idx][1] = new_d1
            rebalanced[idx + 1][0] = p1 + new_d1
            rebalanced[idx + 1][1] = new_d2

    # Precompute explicit ARPAbet phoneme overrides for informal contractions (e.g. "kinda")
    note_phonemes: List[str] = [""] * len(rebalanced)
    idx_p = 0
    while idx_p < len(rebalanced):
        raw_l = (rebalanced[idx_p][3] or "").strip().lower()
        if raw_l in _SVP_INFORMAL_PHONEMES:
            syl_phs = _SVP_INFORMAL_PHONEMES[raw_l]
            # Collect syllable-onset indices for this word (note 0 + any '+' continuations)
            syl_note_idxs = [idx_p]
            j_p = idx_p + 1
            while j_p < len(rebalanced) and (rebalanced[j_p][3] or "").strip() in ("+", "+~", "-"):
                if (rebalanced[j_p][3] or "").strip() == "+":
                    syl_note_idxs.append(j_p)
                j_p += 1
            if len(syl_note_idxs) == len(syl_phs):
                for ni, ph_str in zip(syl_note_idxs, syl_phs):
                    note_phonemes[ni] = ph_str
            elif len(syl_note_idxs) == 1:
                note_phonemes[idx_p] = " ".join(syl_phs)
            idx_p = j_p
            continue
        # v3.9.3: Held "to" (>= 170ms at local BPM) uses full vowel "t uw" ("too") instead of reduced "t ah" ("tuh")
        if raw_l == "to" and str(vocal_language).lower().startswith("en"):
            tpms_to = _local_ticks_per_ms(rebalanced[idx_p][0])
            dur_ms_to = rebalanced[idx_p][1] / tpms_to if tpms_to > 0.0 else 0.0
            if dur_ms_to >= 170.0:
                note_phonemes[idx_p] = "t uw"
        idx_p += 1

    svp_notes = []
    prev_was_eng = False
    for n_i, (pos_tick, dur_tick, tone, lyric) in enumerate(rebalanced):
        onset_b = ticks_to_blicks(pos_tick, resolution)
        dur_b = max(ticks_to_blicks(15, resolution), ticks_to_blicks(dur_tick, resolution))
        if n_i + 1 < len(rebalanced):
            next_onset_b = ticks_to_blicks(rebalanced[n_i + 1][0], resolution)
            if next_onset_b > onset_b and onset_b + dur_b > next_onset_b:
                dur_b = max(ticks_to_blicks(15, resolution), next_onset_b - onset_b)
        svp_notes.append(
            {
                "musicalType": "singing",
                "onset": onset_b,
                "duration": dur_b,
                "lyrics": map_openutau_lyric_to_svp(lyric),
                "phonemes": note_phonemes[n_i] if str(vocal_language).lower().startswith("en") else "",
                "accent": "",
                "pitch": int(tone),
                "detune": 0,
                "instantMode": not include_pitch_delta,
                "attributes": (
                    {"evenSyllableDuration": True, "languageOverride": "english", "phonesetOverride": "arpabet"}
                    if (str(vocal_language).lower().startswith("ja") and _is_embedded_english_lyric(lyric, prev_was_eng))
                    else {"evenSyllableDuration": True}
                ),
                "systemAttributes": {"evenSyllableDuration": True},
                "pitchTakes": {
                    "activeTakeId": 0,
                    "takes": [{"id": 0, "expr": 0, "liked": False}],
                },
                "timbreTakes": {
                    "activeTakeId": 0,
                    "takes": [{"id": 0, "expr": 0, "liked": False}],
                },
            }
        )
        prev_was_eng = _is_embedded_english_lyric(lyric, prev_was_eng)

    lead_params = _empty_parameters()
    if include_pitch_delta and pitd_xs and pitd_ys:
        pts: List[float] = []
        for x_tick, y_cents in zip(pitd_xs, pitd_ys):
            pts.append(ticks_to_blicks(int(x_tick), resolution))
            pts.append(float(y_cents))
        lead_params["pitchDelta"]["mode"] = "linear"
        lead_params["pitchDelta"]["points"] = pts

    # v3.0: Inject real singer's human expression envelopes into SynthV cubic parameter lanes
    if expression_points:
        for lane in ("loudness", "tension", "breathiness", "voicing", "gender"):
            pts_lane = expression_points.get(lane)
            if pts_lane:
                lead_params[lane]["mode"] = "cubic"
                lead_params[lane]["points"] = list(pts_lane)

    tracks = [
        {
            "name": f"Lead Vocal (UTAScribe v{UTASCRIBE_VERSION})",
            "dispColor": "ff4fa3ff",
            "dispOrder": 0,
            "renderEnabled": True,
            "mixer": {
                "gainDecibel": 2.5,
                "pan": 0.0,
                "mute": False,
                "solo": False,
                "display": True,
            },
            "mainGroup": {
                "name": "main",
                "uuid": lead_uuid,
                "parameters": lead_params,
                "notes": svp_notes,
            },
            "mainRef": {
                "groupID": lead_uuid,
                "blickOffset": 0,
                "pitchOffset": 0,
                "isInstrumental": False,
                "database": {
                    "name": (singer_name or "").strip(),
                    "language": "japanese" if vocal_language == "ja" else "english",
                    "phoneset": "romaji" if vocal_language == "ja" else "arpabet",
                    "languageOverride": "japanese" if vocal_language == "ja" else "english",
                    "phonesetOverride": "romaji" if vocal_language == "ja" else "arpabet",
                },
                "dictionary": "",
                "voice": {
                    "vocalModeInherited": not bool((vocal_mode or "").strip()),
                    "vocalModePreset": (vocal_mode or "").strip(),
                    "vocalModeParams": {},
                },
            },
            "groups": [],
        }
    ]

    if off_vocal_rel_path:
        inst_uuid = str(uuid.uuid4())
        tracks.append(
            {
                "name": "Off-Vocal (Mel-Band RoFormer)",
                "dispColor": "ff4fd18b",
                "dispOrder": 1,
                "renderEnabled": False,
                "mixer": {
                    "gainDecibel": round(float(off_vocal_gain_db), 2),
                    "pan": 0.0,
                    "mute": False,
                    "solo": False,
                    "display": True,
                },
                "mainGroup": {
                    "name": "main",
                    "uuid": inst_uuid,
                    "parameters": _empty_parameters(),
                    "notes": [],
                },
                "mainRef": {
                    "groupID": inst_uuid,
                    "blickOffset": 0,
                    "pitchOffset": 0,
                    "isInstrumental": True,
                    "audio": {
                        "filename": off_vocal_rel_path.replace("\\", "/"),
                        "duration": round(float(off_vocal_duration_sec), 3),
                    },
                    "database": {
                        "name": "",
                        "language": "",
                        "phoneset": "",
                        "languageOverride": "",
                        "phonesetOverride": "",
                    },
                    "dictionary": "",
                    "voice": {},
                },
                "groups": [],
            }
        )

    if backing_rel_path:
        back_uuid = str(uuid.uuid4())
        tracks.append(
            {
                "name": "Backing Vocals (RoFormer)",
                "dispColor": "ffba7cff",
                "dispOrder": len(tracks),
                "renderEnabled": False,
                "mixer": {
                    "gainDecibel": round(float(off_vocal_gain_db) - 1.5, 2),
                    "pan": 0.0,
                    "mute": False,
                    "solo": False,
                    "display": True,
                },
                "mainGroup": {
                    "name": "main",
                    "uuid": back_uuid,
                    "parameters": _empty_parameters(),
                    "notes": [],
                },
                "mainRef": {
                    "groupID": back_uuid,
                    "blickOffset": 0,
                    "pitchOffset": 0,
                    "isInstrumental": True,
                    "audio": {
                        "filename": backing_rel_path.replace("\\", "/"),
                        "duration": round(float(backing_duration_sec), 3),
                    },
                    "database": {
                        "name": "",
                        "language": "",
                        "phoneset": "",
                        "languageOverride": "",
                        "phonesetOverride": "",
                    },
                    "dictionary": "",
                    "voice": {},
                },
                "groups": [],
            }
        )

    meter_entries = [
        {"index": int(idx), "numerator": int(num), "denominator": int(den)}
        for idx, num, den in (meters or [(0, 4, 4)])
    ]
    return {
        "version": 146,
        "time": {
            "meter": meter_entries,
            "tempo": tempo_entries,
        },
        "library": [],
        "tracks": tracks,
        "renderConfig": {
            "destination": "./",
            "filename": project_name,
            "numChannels": 2,
            "aspirationFormat": "noAspiration",
            "bitDepth": 16,
            "sampleRate": 44100,
            "exportMixDown": True,
            "exportPitch": False,
        },
    }


def write_svp(
    output_svp: Path,
    project_name: str,
    notes: List[AlignedNote],
    pitd_xs: List[int],
    pitd_ys: List[int],
    time_axis: TimeAxis,
    cfg: PipelineConfig,
    off_vocal_wav: Optional[Path] = None,
    off_vocal_duration_ms: float = 0.0,
    include_pitch_delta: Optional[bool] = None,
    expression_points: Optional[Dict[str, List[float]]] = None,
    off_vocal_lufs: Optional[float] = None,
    backing_vocals_wav: Optional[Path] = None,
    backing_vocals_duration_ms: float = 0.0,
) -> Path:
    """Serialize a native Synthesizer V Studio 2 (.svp) JSON project file."""
    tempos = [(int(t.position_tick), float(t.bpm)) for t in time_axis.tempos]
    notes_tuples = [
        (int(n.position_tick), int(n.duration_tick), int(n.tone), n.lyric)
        for n in notes
    ]

    rel_audio = None
    if off_vocal_wav is not None and off_vocal_wav.exists():
        # Use resolved absolute forward-slash path so SynthV Studio 2 always loads off_vocal.wav immediately
        rel_audio = off_vocal_wav.resolve().as_posix()

    # v3.9.0: Dynamic per-song mix calibration from off_vocal integrated LUFS
    off_gain_db = -6.0
    if getattr(cfg, "enable_dynamic_mix_calibration", True) and off_vocal_lufs is not None and off_vocal_lufs > -60.0:
        target_lufs = float(getattr(cfg, "svp_target_off_vocal_lufs", -18.0))
        off_gain_db = max(-14.0, min(0.0, target_lufs - float(off_vocal_lufs)))

    backing_rel = None
    if (
        getattr(cfg, "export_backing_track", True)
        and backing_vocals_wav is not None
        and backing_vocals_wav.exists()
    ):
        backing_rel = backing_vocals_wav.resolve().as_posix()

    use_pitch = cfg.svp_include_pitch_delta if include_pitch_delta is None else bool(include_pitch_delta)
    svp_obj = _build_svp_dict(
        project_name=project_name,
        tempos=tempos,
        notes_tuples=notes_tuples,
        pitd_xs=pitd_xs,
        pitd_ys=pitd_ys,
        resolution=cfg.resolution,
        off_vocal_rel_path=rel_audio,
        off_vocal_duration_sec=off_vocal_duration_ms / 1000.0,
        include_pitch_delta=use_pitch,
        expression_points=expression_points,
        singer_name=getattr(cfg, "svp_default_singer", ""),
        vocal_mode=getattr(cfg, "svp_vocal_mode", ""),
        off_vocal_gain_db=off_gain_db,
        backing_rel_path=backing_rel,
        backing_duration_sec=backing_vocals_duration_ms / 1000.0,
        vocal_language=getattr(cfg, "vocal_language", "en"),
        meters=[(int(m.bar_index), int(m.numerator), int(m.denominator)) for m in time_axis.meters],
    )

    output_svp.parent.mkdir(parents=True, exist_ok=True)
    output_svp.write_text(json.dumps(svp_obj, indent=2), encoding="utf-8")
    return output_svp


def convert_ustx_to_svp(
    ustx_path: Path,
    out_svp: Optional[Path] = None,
    include_pitch_delta: bool = False,
    singer_name: str = "",
    vocal_mode: str = "",
) -> Path:
    """Convert any UTAScribe .ustx file (including v3.0 DiffSinger expression curves) into native .svp."""
    from ruamel.yaml import YAML

    yaml = YAML(typ="safe")
    raw_text = ustx_path.read_text(encoding="utf-8")
    lines = [ln for ln in raw_text.splitlines() if not ln.startswith("%YAML")]
    data = yaml.load("\n".join(lines)) or {}

    resolution = int(data.get("resolution", 480))
    project_name = str(data.get("name") or ustx_path.stem)

    raw_tempos = data.get("tempos") or [{"position": 0, "bpm": float(data.get("bpm", 120.0))}]
    tempos = [(int(t.get("position", 0)), float(t.get("bpm", 120.0))) for t in raw_tempos]
    raw_ts = data.get("time_signatures")
    if raw_ts:
        ustx_meters = [
            (
                max(0, int(ts.get("bar_position", 0))),
                max(1, int(ts.get("beat_per_bar", 4))),
                int(ts.get("beat_unit", 4)) if int(ts.get("beat_unit", 4)) in (2, 4, 8, 16) else 4,
            )
            for ts in raw_ts
        ]
    else:
        ustx_meters = [(0, max(1, int(data.get("beat_per_bar", 4))), int(data.get("beat_unit", 4)))]

    voice_parts = data.get("voice_parts") or []
    notes_tuples: List[Tuple[int, int, int, str]] = []
    pitd_xs: List[int] = []
    pitd_ys: List[int] = []
    expr_pts: Dict[str, List[float]] = {}

    if voice_parts:
        vp = voice_parts[0]
        part_pos = int(vp.get("position", 0))
        for n in vp.get("notes") or []:
            notes_tuples.append(
                (
                    part_pos + int(n.get("position", 0)),
                    int(n.get("duration", 120)),
                    int(n.get("tone", 60)),
                    str(n.get("lyric", "a")),
                )
            )
        for c in vp.get("curves") or []:
            abbr = c.get("abbr")
            c_xs = [part_pos + int(x) for x in (c.get("xs") or [])]
            c_ys = [float(y) for y in (c.get("ys") or [])]
            if abbr == "pitd":
                pitd_xs = c_xs
                pitd_ys = [int(round(y)) for y in c_ys]
            elif abbr == "dyn" and c_xs:
                pts: List[float] = []
                for x, y in zip(c_xs, c_ys):
                    pts.extend([ticks_to_blicks(x, resolution), round(max(-12.0, min(6.0, y / 15.0)), 3)])
                expr_pts["loudness"] = pts
            elif abbr == "tenc" and c_xs:
                pts = []
                for x, y in zip(c_xs, c_ys):
                    pts.extend([ticks_to_blicks(x, resolution), round(max(-0.8, min(0.8, y / 100.0)), 3)])
                expr_pts["tension"] = pts
            elif abbr == "brec" and c_xs:
                pts = []
                for x, y in zip(c_xs, c_ys):
                    pts.extend([ticks_to_blicks(x, resolution), round(max(-0.7, min(0.7, y / 100.0)), 3)])
                expr_pts["breathiness"] = pts
            elif abbr == "voic" and c_xs:
                pts = []
                for x, y in zip(c_xs, c_ys):
                    pts.extend([ticks_to_blicks(x, resolution), round(max(0.25, min(1.0, y / 100.0)), 3)])
                expr_pts["voicing"] = pts
            elif abbr == "genc" and c_xs:
                pts = []
                for x, y in zip(c_xs, c_ys):
                    pts.extend([ticks_to_blicks(x, resolution), round(max(-0.35, min(0.35, y / 100.0)), 3)])
                expr_pts["gender"] = pts

    dest_svp = out_svp or ustx_path.with_suffix(".svp")
    rel_audio = None
    audio_dur_sec = 0.0
    wave_parts = data.get("wave_parts") or []
    if wave_parts:
        wp = wave_parts[0]
        rel = wp.get("relative_path")
        audio_dur_sec = float(wp.get("file_duration_ms", 0.0)) / 1000.0
        if rel:
            cand = (ustx_path.parent / rel).resolve()
            rel_audio = cand.as_posix() if cand.exists() else str(rel)
    if not rel_audio:
        fallback_off = (ustx_path.parent / "off_vocal.wav").resolve()
        if fallback_off.exists():
            rel_audio = fallback_off.as_posix()
            if audio_dur_sec <= 0.0:
                try:
                    import wave
                    with wave.open(str(fallback_off), "rb") as wf:
                        audio_dur_sec = wf.getnframes() / float(wf.getframerate())
                except Exception:
                    audio_dur_sec = 0.0

    svp_obj = _build_svp_dict(
        project_name=project_name,
        tempos=tempos,
        notes_tuples=notes_tuples,
        pitd_xs=pitd_xs,
        pitd_ys=pitd_ys,
        resolution=resolution,
        off_vocal_rel_path=rel_audio,
        off_vocal_duration_sec=audio_dur_sec,
        include_pitch_delta=include_pitch_delta,
        expression_points=expr_pts or None,
        singer_name=singer_name,
        vocal_mode=vocal_mode,
        vocal_language="ja" if any(ord(ch) >= 0x3040 for ch in project_name) else "en",
        meters=ustx_meters,
    )

    dest_svp.parent.mkdir(parents=True, exist_ok=True)
    dest_svp.write_text(json.dumps(svp_obj, indent=2), encoding="utf-8")
    return dest_svp

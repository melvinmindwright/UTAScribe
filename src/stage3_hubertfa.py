"""Stage 3B: Local GPU Singing-Oriented Forced Aligner (HubertFA / SingAlign English v2).

Runs 100% locally on PyTorch CUDA (or CPU fallback) using:
  - Frozen SSL front-end: `facebook/hubert-base-ls960` (via transformers, auto-cached)
  - English singing alignment head: `pymaster/SingAlign` `hfa-english-fullweak-v2.ckpt`
    (auto-downloaded once ~54 MB into models/hubertfa/)
  - Exact HubertFA UNet + PowerCurveEdgeFusion + Viterbi AlignmentDecoder (zero Lightning dependency)
  - Phrase-chunked full-song alignment guided by fast MMS_FA rough boundaries, with per-phrase fallback.

Attribution:
  - Architecture & Viterbi decoder: wolfgitpr/HubertFA & qiuqiao/SOFA (MIT)
  - English singing weights (`hfa-english-fullweak-v2.ckpt`): pymaster/SingAlign (CC BY-NC-SA 4.0)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import PipelineConfig
from .lyrics import LyricWord
from .stage3_align import AlignedWord


HUBERTFA_HF_URL = "https://huggingface.co/pymaster/SingAlign/resolve/main/hfa-english-fullweak-v2.ckpt"
HUBERTFA_FILENAME = "hfa-english-fullweak-v2.ckpt"
HUBERT_HF_REPO = "facebook/hubert-base-ls960"

ARPABET_39 = (
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH",
    "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH",
    "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
)
DEFAULT_VOCAB: Dict[str, int] = {"SP": 0, **{ph: i + 1 for i, ph in enumerate(ARPABET_39)}}

_CACHED_BUNDLE: Optional[dict] = None
_G2P_INSTANCE = None


# ---------------------------------------------------------------------------
# Auto-download helper
# ---------------------------------------------------------------------------
def ensure_hubertfa_checkpoint(model_cache_dir: Path) -> Path:
    """Download `hfa-english-fullweak-v2.ckpt` (~54 MB) once into models/hubertfa/."""
    hfa_dir = Path(model_cache_dir) / "hubertfa"
    hfa_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = hfa_dir / HUBERTFA_FILENAME
    if ckpt_path.exists() and ckpt_path.stat().st_size > 40_000_000:
        return ckpt_path

    tmp_path = hfa_dir / (HUBERTFA_FILENAME + ".part")
    print(f"[Stage 3 - HubertFA] Downloading English singing aligner (~54 MB) from Hugging Face...")
    req = urllib.request.Request(
        HUBERTFA_HF_URL,
        headers={"User-Agent": "UTAScribe/3.7.0"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out_f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
    if tmp_path.stat().st_size < 40_000_000:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError("Downloaded HubertFA checkpoint was unexpectedly small or truncated.")
    tmp_path.replace(ckpt_path)
    print(f"[Stage 3 - HubertFA] Saved checkpoint to {ckpt_path}")
    return ckpt_path


# ---------------------------------------------------------------------------
# Pure-PyTorch HubertFA Head (matches SingAlign hfa-english-fullweak-v2.ckpt 100%)
# ---------------------------------------------------------------------------
def _build_hubertfa_head_module(
    vocab_size: int = 40,
    input_dims: int = 768,
    hidden_dims: int = 192,
    down_sampling_factor: int = 2,
    down_sampling_times: int = 3,
    channels_scaleup_factor: float = 1.5,
    dropout: float = 0.1,
    curves_dropout: float = 0.1,
):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _SEAttention(nn.Module):
        def __init__(self, channels: int, reduction: int = 16):
            super().__init__()
            self.excite = nn.Sequential(
                nn.Linear(channels, channels // reduction, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(channels // reduction, channels, bias=False),
                nn.Sigmoid(),
            )

        def forward(self, x):  # [B, C, T]
            scale = self.excite(x.mean(dim=-1)).unsqueeze(-1)
            return x * scale

    class _AttentionResidualBasicBlock(nn.Module):
        def __init__(self, in_dims: int, out_dims: int, n_groups: int = 16, drop: float = 0.1):
            super().__init__()
            h_dims = max(n_groups, (out_dims // n_groups) * n_groups)
            self.activation = nn.Hardswish()
            self.block = nn.Sequential(
                nn.Conv1d(in_dims, h_dims, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(n_groups, h_dims),
                self.activation,
                nn.Dropout1d(drop) if drop > 0 else nn.Identity(),
                nn.Conv1d(h_dims, out_dims, kernel_size=3, padding=1, bias=False),
            )
            self.attention = _SEAttention(out_dims)
            self.shortcut = (
                nn.Identity()
                if in_dims == out_dims
                else nn.Conv1d(in_dims, out_dims, kernel_size=1, bias=False)
            )
            self.out = nn.Sequential(
                nn.GroupNorm(1, out_dims),
                self.activation,
                nn.Dropout(drop) if drop > 0 else nn.Identity(),
            )

        def forward(self, x):
            residual = self.shortcut(x)
            x = self.attention(self.block(x))
            return self.out(x + residual)

    class _AttentionBlock(nn.Module):
        def __init__(self, in_dims: int, out_dims: int, drop: float = 0.1):
            super().__init__()
            self.block = _AttentionResidualBasicBlock(in_dims, out_dims, drop=drop)
            self.attention = _SEAttention(out_dims)

        def forward(self, x):
            return self.attention(self.block(x))

    class _DownSampling(nn.Module):
        def __init__(self, in_dims: int, out_dims: int, factor: int = 2):
            super().__init__()
            self.factor = factor
            self.conv = nn.Conv1d(in_dims, out_dims, kernel_size=factor, stride=factor)

        def forward(self, x):
            pad = (-x.shape[-1]) % self.factor
            if pad:
                x = F.pad(x, (0, pad))
            return self.conv(x)

    class _UpSampling(nn.Module):
        def __init__(self, in_dims: int, out_dims: int, factor: int = 2):
            super().__init__()
            self.conv = nn.ConvTranspose1d(in_dims, out_dims, kernel_size=factor, stride=factor)

        def forward(self, x):
            return self.conv(x)

    class _UNetBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.divisible_factor = down_sampling_factor ** down_sampling_times
            ch = lambda lvl: int(channels_scaleup_factor ** lvl) * hidden_dims

            self.encoders = nn.ModuleList()
            self.encoders.append(_AttentionBlock(input_dims, hidden_dims, dropout))
            for i in range(1, down_sampling_times):
                self.encoders.append(
                    nn.Sequential(
                        _DownSampling(ch(i - 1), ch(i), down_sampling_factor),
                        _AttentionBlock(ch(i), ch(i), dropout),
                    )
                )

            self.bottle_neck = nn.Sequential(
                _DownSampling(ch(down_sampling_times - 1), ch(down_sampling_times), down_sampling_factor),
                _AttentionBlock(ch(down_sampling_times), ch(down_sampling_times), dropout),
                _UpSampling(ch(down_sampling_times), ch(down_sampling_times - 1), down_sampling_factor),
            )

            self.decoders = nn.ModuleList()
            for i in range(1, down_sampling_times):
                lvl = down_sampling_times - i
                self.decoders.append(
                    nn.Sequential(
                        _AttentionBlock(ch(lvl), ch(lvl), dropout),
                        _UpSampling(ch(lvl), ch(lvl - 1), down_sampling_factor),
                    )
                )
            self.decoders.append(_AttentionBlock(hidden_dims, hidden_dims, dropout))

        def forward(self, x):  # [B, C, T]
            T = x.shape[-1]
            pad = (-T) % self.divisible_factor
            if pad:
                x = F.pad(x, (0, pad))
            enc_outs = []
            cur = x
            for enc in self.encoders:
                cur = enc(cur)
                enc_outs.append(cur)
            cur = self.bottle_neck(enc_outs[-1])
            for i, dec in enumerate(self.decoders):
                skip = enc_outs[-1 - i]
                if cur.shape != skip.shape:
                    skip = F.interpolate(skip, size=cur.shape[2:])
                cur = dec(cur + skip)
            return cur[:, :, :T]

    class _InstanceNorm1dONNX(nn.Module):
        def __init__(self, num_features: int, eps: float = 1e-5):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(1, num_features, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_features, 1))

        def forward(self, x):
            mean = x.mean(dim=2, keepdim=True)
            var = x.var(dim=2, keepdim=True, unbiased=False)
            return ((x - mean) / torch.sqrt(var + self.eps)) * self.weight + self.bias

    class _CurveResBlock(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
            self.norm1 = _InstanceNorm1dONNX(channels)
            self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False)
            self.norm2 = _InstanceNorm1dONNX(channels)
            self.activation = nn.SiLU()

        def forward(self, x):
            out = self.activation(self.norm1(self.conv1(x)))
            out = self.norm2(self.conv2(out))
            return self.activation(out + x)

    class _PowerCurveProcessor(nn.Module):
        def __init__(self, h_dim: int = 64):
            super().__init__()
            self.power_branch = nn.Sequential(
                nn.Conv1d(1, h_dim, kernel_size=5, padding=2),
                _InstanceNorm1dONNX(h_dim),
                nn.SiLU(),
                _CurveResBlock(h_dim),
            )
            self.fusion = nn.Sequential(
                _CurveResBlock(h_dim),
                nn.Conv1d(h_dim, h_dim, kernel_size=1),
            )

        def forward(self, x):
            return self.fusion(self.power_branch(x[:, 0:1, :]))

    class _PowerCurveEdgeFusion(nn.Module):
        def __init__(self, feat_dim: int, h_dim: int = 64, drop: float = 0.1):
            super().__init__()
            self.curve_processor = _PowerCurveProcessor(h_dim=h_dim)
            self.feature_proj = nn.Sequential(
                nn.Conv1d(feat_dim, h_dim, kernel_size=1),
                _InstanceNorm1dONNX(h_dim),
                nn.SiLU(),
            )
            self.gate = nn.Sequential(
                nn.Conv1d(h_dim * 2, h_dim, kernel_size=1),
                _InstanceNorm1dONNX(h_dim),
                nn.Sigmoid(),
            )
            self.fusion_output = nn.Sequential(
                nn.Conv1d(h_dim * 2, h_dim, kernel_size=1),
                _InstanceNorm1dONNX(h_dim),
                nn.SiLU(),
                nn.Dropout(drop),
                nn.Conv1d(h_dim, 1, kernel_size=1),
                nn.Sigmoid(),
            )

        def forward(self, x, curves):
            c_feat = self.curve_processor(curves)
            f_proj = self.feature_proj(x)
            g = self.gate(torch.cat([f_proj, c_feat], dim=1))
            gated = g * f_proj + (1.0 - g) * c_feat
            return self.fusion_output(torch.cat([gated, c_feat], dim=1))

    class _HubertFAHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = _UNetBackbone()
            self.head = nn.Conv1d(hidden_dims, vocab_size + 2, kernel_size=1)
            self.curves_edge_fusion = _PowerCurveEdgeFusion(hidden_dims, h_dim=64, drop=curves_dropout)

        def forward(self, x, curves):
            feat = self.backbone(x)
            edge_enh = self.curves_edge_fusion(feat, curves)
            logits = self.head(feat)
            ph_frame_logits = logits[:, 2:, :]
            ph_edge_logits = logits[:, 0, :] + edge_enh.squeeze(1)
            return ph_frame_logits, ph_edge_logits

    return _HubertFAHead()


def _compute_power_curve(wav_44k, n_frames: int, window_size: int = 882, hop_size: int = 441):
    """Exact HubertFA RMS power curve in dB: returns [1, 1, n_frames]."""
    import torch

    w_size = window_size + 1 if window_size % 2 == 0 else window_size
    wav_size = wav_44k.size(0)
    frame_centers = torch.arange(0, n_frames, device=wav_44k.device) * hop_size + hop_size // 2
    window_starts = (frame_centers - w_size // 2).clamp(min=0)
    indices = torch.arange(w_size, device=wav_44k.device).unsqueeze(0)
    window_indices = torch.clamp(window_starts.unsqueeze(1) + indices, 0, max(0, wav_size - 1))
    window_audio = wav_44k[window_indices.long()]
    rms = torch.sqrt((window_audio ** 2).mean(dim=1))
    power_db = 20.0 * torch.log10(rms.clamp(min=1e-10))
    return power_db.unsqueeze(0).unsqueeze(0)


# ---------------------------------------------------------------------------
# Exact HubertFA Viterbi Alignment Decoder (NumPy)
# ---------------------------------------------------------------------------
def _viterbi_align_phonemes(
    ph_frame_logits: np.ndarray,  # [vocab_size, T]
    ph_edge_logits: np.ndarray,   # [T]
    ph_seq_ids: np.ndarray,       # [S]
    frame_length: float = 0.01,
) -> Tuple[List[int], np.ndarray, float]:
    """Run HubertFA's edge-guided Viterbi forced alignment.

    Returns:
      - ph_idx_seq: list of indices into ph_seq_ids
      - ph_intervals: [N, 2] array of (start_sec, end_sec)
      - total_confidence: scalar confidence
    """
    vocab_size, T = ph_frame_logits.shape
    S = len(ph_seq_ids)
    if T <= 0 or S <= 0:
        return [], np.zeros((0, 2), dtype=np.float32), 0.0

    ph_mask = np.full(vocab_size, 1e9, dtype=np.float32)
    ph_mask[ph_seq_ids] = 0.0
    ph_mask[0] = 0.0

    adj = ph_frame_logits.astype(np.float32) - ph_mask[:, np.newaxis]
    adj_max = np.max(adj, axis=0, keepdims=True)
    ph_prob_log = adj - adj_max - np.log(np.sum(np.exp(adj - adj_max), axis=0, keepdims=True) + 1e-12)

    edge_clip = np.clip(ph_edge_logits.astype(np.float32), -40.0, 40.0)
    ph_edge_pred = np.clip(1.0 / (1.0 + np.exp(-edge_clip)), 0.0, 1.0).astype(np.float32)
    edge_diff = np.concatenate((np.diff(ph_edge_pred, axis=0), [0.0]), axis=0)
    edge_prob = np.clip(ph_edge_pred + np.concatenate(([0.0], ph_edge_pred[:-1])), 0.0, 1.0)

    prob_log = ph_prob_log[ph_seq_ids, :]  # [S, T]
    curr_ph_max = np.full(S, -np.inf, dtype=np.float32)
    dp = np.full((S, T), -np.inf, dtype=np.float32)
    backtrack = np.full((S, T), -1, dtype=np.int32)

    dp[0, 0] = prob_log[0, 0]
    curr_ph_max[0] = prob_log[0, 0]
    if ph_seq_ids[0] == 0 and S > 1:
        dp[1, 0] = prob_log[1, 0]
        curr_ph_max[1] = prob_log[1, 0]

    edge_log = np.log(edge_prob + 1e-6).astype(np.float32)
    not_edge_log = np.log(1.0 - edge_prob + 1e-6).astype(np.float32)
    mask_reset = ph_seq_ids == 0
    prob3_pad = 2 if S >= 2 else 1

    prob1 = np.empty(S, dtype=np.float32)
    prob2 = np.full(S, -np.inf, dtype=np.float32)
    prob3 = np.full(S, -np.inf, dtype=np.float32)
    i_vals_p3 = np.arange(prob3_pad, S)
    idx_arr = np.clip(i_vals_p3 - prob3_pad + 1, 0, S - 1)
    mask_cond_p3 = (idx_arr >= S - 1) | (ph_seq_ids[idx_arr] == 0)
    ts_ratio = float(T) / float(max(1, S))
    s_arange = np.arange(S)

    for t in range(1, T):
        pl_t = prob_log[:, t]
        el_t = edge_log[t]
        nel_t = not_edge_log[t]
        dp_prev = dp[:, t - 1]

        prob1[:] = dp_prev + pl_t + nel_t
        if S > 1:
            prob2[1:] = dp_prev[: S - 1] + pl_t[: S - 1] + el_t + curr_ph_max[: S - 1] * ts_ratio
        if len(i_vals_p3) > 0:
            cand = dp_prev[: S - prob3_pad] + pl_t[: S - prob3_pad] + el_t + curr_ph_max[: S - prob3_pad] * ts_ratio
            prob3[i_vals_p3] = np.where(mask_cond_p3, cand, -np.inf)

        stacked = np.vstack((prob1, prob2, prob3))
        max_idx = np.argmax(stacked, axis=0)
        dp[:, t] = stacked[max_idx, s_arange]
        backtrack[:, t] = max_idx

        m0 = max_idx == 0
        np.maximum(curr_ph_max, pl_t, out=curr_ph_max, where=m0)
        np.copyto(curr_ph_max, pl_t, where=~m0)
        curr_ph_max[mask_reset] = 0.0
        if S > 1:
            prob2[1:] = -np.inf
        if len(i_vals_p3) > 0:
            prob3[i_vals_p3] = -np.inf

    if S == 1:
        s = 0
    else:
        s = S - 2 if (dp[-2, -1] > dp[-1, -1] and ph_seq_ids[-1] == 0) else S - 1

    ph_idx_seq: List[int] = []
    ph_time_int: List[int] = []
    frame_conf: List[float] = []
    for t in range(T - 1, -1, -1):
        frame_conf.append(float(dp[s, t]))
        if backtrack[s, t] != 0:
            ph_idx_seq.append(int(s))
            ph_time_int.append(int(t))
            if backtrack[s, t] == 1:
                s = max(0, s - 1)
            elif backtrack[s, t] == 2:
                s = max(0, s - 2)

    ph_idx_seq.reverse()
    ph_time_int.reverse()
    frame_conf.reverse()

    fc_arr = np.exp(np.diff(np.pad(np.array(frame_conf, dtype=np.float64), (1, 0), "constant", constant_values=0.0)))
    total_conf = float(np.clip(np.exp(np.mean(np.log(np.clip(fc_arr, 1e-6, 1.0))) / 3.0), 0.05, 0.99))

    ti = np.array(ph_time_int, dtype=np.int32)
    frac = np.clip(edge_diff[ti] / 2.0, -0.5, 0.5)
    t_pred = frame_length * np.concatenate([ti.astype(np.float32) + frac, [float(T)]])
    t_pred = np.clip(t_pred, 0.0, None)
    # Guarantee monotonic intervals
    t_pred = np.maximum.accumulate(t_pred)
    intervals = np.stack([t_pred[:-1], t_pred[1:]], axis=1)
    return ph_idx_seq, intervals, total_conf


# ---------------------------------------------------------------------------
# English G2P -> ARPAbet 39
# ---------------------------------------------------------------------------
_STRESS_RE = re.compile(r"[0-2]$")
_LETTER_FALLBACK = {
    "a": ["AE"], "b": ["B"], "c": ["K"], "d": ["D"], "e": ["EH"], "f": ["F"],
    "g": ["G"], "h": ["HH"], "i": ["IH"], "j": ["JH"], "k": ["K"], "l": ["L"],
    "m": ["M"], "n": ["N"], "o": ["AO"], "p": ["P"], "q": ["K"], "r": ["R"],
    "s": ["S"], "t": ["T"], "u": ["AH"], "v": ["V"], "w": ["W"], "x": ["K", "S"],
    "y": ["Y"], "z": ["Z"],
}


def _get_g2p():
    global _G2P_INSTANCE
    if _G2P_INSTANCE is None:
        try:
            from g2p_en import G2p

            _G2P_INSTANCE = G2p()
        except Exception:
            _G2P_INSTANCE = False
    return _G2P_INSTANCE if _G2P_INSTANCE is not False else None


def word_to_arpabet(word: str, vocab: Dict[str, int]) -> List[str]:
    """Convert an English word into valid HubertFA ARPAbet phonemes (no stress digits)."""
    clean = re.sub(r"[^a-zA-Z']", "", (word or "").strip()).lower()
    if not clean:
        return ["AH"]

    g2p = _get_g2p()
    phs: List[str] = []
    if g2p is not None:
        try:
            raw = g2p(clean)
            for tok in raw:
                p = _STRESS_RE.sub("", str(tok).strip().upper())
                if p in vocab and p != "SP":
                    phs.append(p)
        except Exception:
            phs = []

    if not phs:
        for ch in clean:
            for p in _LETTER_FALLBACK.get(ch, []):
                if p in vocab:
                    phs.append(p)
    return phs or ["AH"]

_ARPABET_VOWELS = frozenset({
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
    "IH", "IY", "OW", "OY", "UH", "UW",
})

_VALID_ONSET_PAIRS = frozenset({
    ("P", "R"), ("T", "R"), ("K", "R"), ("B", "R"), ("D", "R"), ("G", "R"),
    ("F", "R"), ("TH", "R"), ("SH", "R"),
    ("P", "L"), ("K", "L"), ("B", "L"), ("G", "L"), ("F", "L"), ("S", "L"),
    ("S", "P"), ("S", "T"), ("S", "K"), ("S", "M"), ("S", "N"), ("S", "W"),
    ("T", "W"), ("K", "W"), ("D", "W"), ("G", "W"),
})


def group_phoneme_intervals_into_syllables(
    phoneme_spans: List[Tuple[str, float, float]],
) -> Tuple[Tuple[float, float], ...]:
    """Group a word's aligned ARPAbet (phoneme, start_sec, end_sec) spans into acoustic syllables.

    Uses English vowel nuclei + Maximum Onset Principle so multi-syllable words like
    "secret" (S IY | K R AH T), "deception" (D IH | S EH P | SH AH N), and
    "remember" (R IH | M EH M | B ER) expose exact sung syllable boundaries.
    """
    if not phoneme_spans:
        return ()
    vowel_indices = [i for i, (ph, _, _) in enumerate(phoneme_spans) if ph in _ARPABET_VOWELS]
    if len(vowel_indices) <= 1:
        return ((float(phoneme_spans[0][1]), float(phoneme_spans[-1][2])),)

    # Determine split index (first phoneme index of each syllable)
    syl_starts = [0]
    for k in range(len(vowel_indices) - 1):
        v_cur = vowel_indices[k]
        v_nxt = vowel_indices[k + 1]
        n_cons = v_nxt - v_cur - 1
        if n_cons <= 0:
            split_at = v_nxt
        elif n_cons == 1:
            split_at = v_cur + 1
        else:
            # 2+ intervocalic consonants: keep valid 2-consonant English onset together
            last_two = (phoneme_spans[v_nxt - 2][0], phoneme_spans[v_nxt - 1][0])
            if last_two in _VALID_ONSET_PAIRS:
                split_at = v_nxt - 2
            else:
                split_at = v_nxt - 1
        syl_starts.append(split_at)

    spans: List[Tuple[float, float]] = []
    for s_i, st_idx in enumerate(syl_starts):
        en_idx = (syl_starts[s_i + 1] - 1) if (s_i + 1 < len(syl_starts)) else (len(phoneme_spans) - 1)
        en_idx = max(st_idx, en_idx)
        t0 = float(phoneme_spans[st_idx][1])
        t1 = float(phoneme_spans[en_idx][2])
        if t1 < t0:
            t1 = t0
        spans.append((t0, t1))
    return tuple(spans)


def _ensure_hf_hubert_safetensors_dir(cache_dir: Path) -> Path:
    """Download facebook/hubert-base-ls960 once and cache as model.safetensors locally.

    Bypasses transformers' torch>=2.6 pickle gate on pytorch_model.bin while preserving
    100% bit-exact HuggingFace HubertModel weights and weight-norm remapping.
    """
    import torch
    from safetensors.torch import save_file

    local_dir = Path(cache_dir) / "hubertfa" / "hubert-base-ls960"
    local_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = local_dir / "config.json"
    st_path = local_dir / "model.safetensors"

    if cfg_path.is_file() and st_path.is_file() and st_path.stat().st_size > 300_000_000:
        return local_dir

    def _download_hf_file(filename: str, dest: Path) -> None:
        if dest.is_file() and dest.stat().st_size > 100:
            return
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(repo_id=HUBERT_HF_REPO, filename=filename)
            shutil.copy2(downloaded, dest)
            return
        except Exception:
            pass
        url = f"https://huggingface.co/{HUBERT_HF_REPO}/resolve/main/{filename}"
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, str(tmp))
        tmp.replace(dest)

    print(f"[Stage 3 - HubertFA] Preparing exact HuggingFace HuBERT-Base safetensors cache in {local_dir}...")
    _download_hf_file("config.json", cfg_path)
    if not (st_path.is_file() and st_path.stat().st_size > 300_000_000):
        bin_path = local_dir / "pytorch_model.bin"
        _download_hf_file("pytorch_model.bin", bin_path)
        print("[Stage 3 - HubertFA] Converting pytorch_model.bin -> model.safetensors (one-time)...")
        sd = torch.load(str(bin_path), map_location="cpu", weights_only=False)
        clean_sd = {k: v.detach().cpu().contiguous() for k, v in sd.items() if isinstance(v, torch.Tensor)}
        tmp_st = st_path.with_suffix(".safetensors.part")
        save_file(clean_sd, str(tmp_st))
        tmp_st.replace(st_path)
        try:
            bin_path.unlink(missing_ok=True)
        except Exception:
            pass
    return local_dir


def _load_hubertfa_bundle(cfg: PipelineConfig) -> dict:
    """Load and cache HuBERT-base-ls960 + HubertFA English singing head."""
    global _CACHED_BUNDLE
    if _CACHED_BUNDLE is not None:
        return _CACHED_BUNDLE

    import torch
    import torchaudio

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = ensure_hubertfa_checkpoint(cfg.model_cache_dir)

    t0 = time.perf_counter()
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    hp = ckpt.get("hyper_parameters") or {}
    raw_vocab = hp.get("vocab") or DEFAULT_VOCAB
    vocab = {k: int(v) for k, v in raw_vocab.items() if isinstance(k, str) and not k.startswith("<")}
    vocab_size = int(raw_vocab.get("<vocab_size>", len(vocab)))

    hfa_cfg = hp.get("config") or {}
    fa_arg = hfa_cfg.get("fa_arg") or {}
    mel_cfg = hfa_cfg.get("mel_spec_config") or {}
    hub_cfg = hfa_cfg.get("hubert_config") or {}

    fa_head = _build_hubertfa_head_module(
        vocab_size=vocab_size,
        input_dims=int(hub_cfg.get("channel", 768)),
        hidden_dims=int(fa_arg.get("hidden_dims", 192)),
        down_sampling_factor=int(fa_arg.get("down_sampling_factor", 2)),
        down_sampling_times=int(fa_arg.get("down_sampling_times", 3)),
        channels_scaleup_factor=float(fa_arg.get("channels_scaleup_factor", 1.5)),
        dropout=float(fa_arg.get("dropout", 0.1)),
        curves_dropout=float(fa_arg.get("curves_attention_dropout", 0.1)),
    )

    sd = ckpt["state_dict"]
    clean_sd = {
        k: v for k, v in sd.items()
        if k.startswith("backbone.") or k.startswith("head.") or k.startswith("curves_edge_fusion.")
    }
    fa_head.load_state_dict(clean_sd, strict=True)
    fa_head = fa_head.to(device).eval()

    hubert = None
    hubert_backend = "transformers_hf"
    try:
        from transformers import HubertModel

        hf_local_dir = _ensure_hf_hubert_safetensors_dir(cfg.model_cache_dir)
        print(f"[Stage 3 - HubertFA] Loading exact HuggingFace HuBERT-Base (safetensors) on {device}...")
        hubert = HubertModel.from_pretrained(
            str(hf_local_dir), local_files_only=True, use_safetensors=True
        ).to(device).eval()
        hubert_backend = "transformers_hf"
    except Exception as hf_exc:
        print(f"[Stage 3 - HubertFA] HF safetensors loader fallback to torchaudio ({hf_exc})")
        hubert = torchaudio.pipelines.HUBERT_BASE.get_model().to(device).eval()
        hubert_backend = "torchaudio"
    print(
        f"[Stage 3 - HubertFA] Ready in {time.perf_counter() - t0:.2f}s "
        f"(vocab={vocab_size}, backend={hubert_backend}, device={device})"
    )

    _CACHED_BUNDLE = {
        "device": device,
        "hubert": hubert,
        "hubert_backend": hubert_backend,
        "fa_head": fa_head,
        "vocab": vocab,
        "sample_rate": int(mel_cfg.get("sample_rate", 44100)),
        "hop_size": int(mel_cfg.get("hop_size", 441)),
        "window_size": int(mel_cfg.get("window_size", 882)),
        "hubert_sr": int(hub_cfg.get("sample_rate", 16000)),
        "hubert_hop": int(hub_cfg.get("hop_size", 320)),
    }
    return _CACHED_BUNDLE


# ---------------------------------------------------------------------------
# Full-Song Phrase-Chunked Singing Forced Alignment
# ---------------------------------------------------------------------------
def _normalize_phrase_pair(seg_44k, seg_16k, target_rms: float = 0.125, max_gain: float = 8.0):
    """Apply matched gentle RMS normalization to quiet sung phrases (up to +18 dB, peak <= 0.95)."""
    import torch

    rms = float(torch.sqrt(torch.mean(seg_44k * seg_44k) + 1e-10).item())
    peak = float(torch.max(torch.abs(seg_44k)).item()) if seg_44k.numel() else 0.0
    if rms <= 1e-4 or peak <= 1e-4:
        return seg_44k, seg_16k
    if rms >= target_rms:
        return seg_44k, seg_16k
    gain = min(max_gain, target_rms / rms, 0.95 / peak)
    if gain <= 1.05:
        return seg_44k, seg_16k
    return seg_44k * gain, seg_16k * gain


def _compute_neural_vowel_pcenter(
    w0: float,
    w1: float,
    phoneme_spans: List[Tuple[str, float, float]],
) -> Tuple[float, bool]:
    """Shift consonant-initial word start slightly toward HubertFA's detected vowel nucleus."""
    if not phoneme_spans or (w1 - w0) < 0.09:
        return w0, False
    first_ph = phoneme_spans[0][0]
    if first_ph in _ARPABET_VOWELS:
        return w0, False
    first_vowel_t0 = None
    for ph, t0_p, _t1_p in phoneme_spans:
        if ph in _ARPABET_VOWELS:
            first_vowel_t0 = float(t0_p)
            break
    if first_vowel_t0 is None:
        return w0, False
    lead_dur = first_vowel_t0 - w0
    if 0.025 <= lead_dur <= 0.115:
        shift = min(0.055, 0.55 * lead_dur)
        new_w0 = w0 + shift
        if (w1 - new_w0) >= 0.065:
            return new_w0, True
    return w0, False


def _group_rough_words_into_phrases(
    rough_words: List[AlignedWord],
    gap_split_sec: float = 0.55,
    max_phrase_sec: float = 10.5,
    held_note_split_sec: float = 1.65,
) -> List[List[int]]:
    """Group rough MMS_FA word indices into tight sung phrases (<= 7.5s) for HubertFA.

    Splits on breath gaps (>= 0.28s) OR right after a sustained held word (>= 0.85s) so
    HubertFA cannot pull the next line's opening word early into a 2-second held vowel tail.
    """
    if not rough_words:
        return []
    phrases: List[List[int]] = [[0]]
    p_start = rough_words[0].start_sec
    for i in range(1, len(rough_words)):
        prev_w = rough_words[i - 1]
        gap = rough_words[i].start_sec - prev_w.end_sec
        prev_dur = prev_w.end_sec - prev_w.start_sec
        span = rough_words[i].end_sec - p_start
        if gap >= gap_split_sec or prev_dur >= held_note_split_sec or span >= max_phrase_sec:
            phrases.append([i])
            p_start = rough_words[i].start_sec
        else:
            phrases[-1].append(i)
    return phrases


def run_hubertfa_lyric_alignment(
    align_wav: Path,
    words: List[LyricWord],
    rough_words: List[AlignedWord],
    cfg: PipelineConfig,
) -> List[AlignedWord]:
    """Refine word timestamps using local GPU HubertFA English singing forced alignment.

    Uses `rough_words` (from fast MMS_FA) to slice the song into natural sung phrases,
    then runs `facebook/hubert-base-ls960` + `hfa-english-fullweak-v2.ckpt` on each phrase.
    """
    if not words or not rough_words or len(words) != len(rough_words):
        return rough_words

    import soundfile as sf
    import torch
    import torchaudio

    t0 = time.perf_counter()
    bundle = _load_hubertfa_bundle(cfg)
    device = bundle["device"]
    hubert = bundle["hubert"]
    fa_head = bundle["fa_head"]
    vocab = bundle["vocab"]
    sr_target = bundle["sample_rate"]
    hop_size = bundle["hop_size"]
    win_size = bundle["window_size"]
    hub_sr = bundle["hubert_sr"]
    hub_hop = bundle["hubert_hop"]
    frame_len = hop_size / float(sr_target)

    # Load vocal stem mono and resample to 44.1 kHz & 16 kHz once
    audio_np, sr_in = sf.read(str(align_wav), dtype="float32", always_2d=True)
    mono = audio_np.mean(axis=1)
    wav_t = torch.from_numpy(mono)
    if sr_in != sr_target:
        wav_44k_full = torchaudio.functional.resample(wav_t, sr_in, sr_target)
    else:
        wav_44k_full = wav_t
    if sr_in != hub_sr:
        wav_16k_full = torchaudio.functional.resample(wav_t, sr_in, hub_sr)
    else:
        wav_16k_full = wav_t
    total_dur = len(wav_44k_full) / float(sr_target)

    phrases = _group_rough_words_into_phrases(rough_words)
    print(f"[Stage 3 - HubertFA] Aligning {len(words)} words across {len(phrases)} sung phrase(s)...")

    refined: List[AlignedWord] = list(rough_words)
    ok_phrases = 0
    neural_pcenter_count = 0

    for p_idx, w_indices in enumerate(phrases):
        prev_end = rough_words[w_indices[0] - 1].end_sec if w_indices[0] > 0 else 0.0
        next_start = rough_words[w_indices[-1] + 1].start_sec if (w_indices[-1] + 1) < len(rough_words) else total_dur

        pad_l = min(0.35, max(0.05, 0.5 * (rough_words[w_indices[0]].start_sec - prev_end)))
        pad_r = min(0.35, max(0.05, 0.5 * (next_start - rough_words[w_indices[-1]].end_sec)))
        c_start = max(0.0, rough_words[w_indices[0]].start_sec - pad_l)
        c_end = min(total_dur, rough_words[w_indices[-1]].end_sec + pad_r)
        if c_end - c_start < 0.12:
            continue

        s44_0 = int(round(c_start * sr_target))
        s44_1 = min(len(wav_44k_full), int(round(c_end * sr_target)))
        s16_0 = int(round(c_start * hub_sr))
        s16_1 = min(len(wav_16k_full), int(round(c_end * hub_sr)))

        seg_44k = wav_44k_full[s44_0:s44_1].to(device)
        seg_16k = wav_16k_full[s16_0:s16_1].to(device)
        if seg_16k.numel() < 400 or seg_44k.numel() < hop_size:
            continue
        seg_44k, seg_16k = _normalize_phrase_pair(seg_44k, seg_16k)

        # Build phoneme sequence with optional SP between every word
        ph_seq: List[str] = ["SP"]
        ph_to_local_w: List[int] = [-1]
        for local_i, global_i in enumerate(w_indices):
            w_phs = word_to_arpabet(words[global_i].display, vocab)
            for p in w_phs:
                ph_seq.append(p)
                ph_to_local_w.append(local_i)
            ph_seq.append("SP")
            ph_to_local_w.append(-1)

        ph_seq_ids = np.array([vocab[p] for p in ph_seq], dtype=np.int64)

        try:
            with torch.inference_mode():
                if bundle.get("hubert_backend") == "torchaudio":
                    feats, _ = hubert.extract_features(seg_16k.unsqueeze(0))
                    units = feats[-1]  # [1, T_16, 768] (layer 12)
                else:
                    units = hubert(seg_16k.unsqueeze(0))["last_hidden_state"]  # [1, T_16, 768]
                n_frames = seg_44k.numel() // hop_size + 1
                ratio = (hop_size / float(sr_target)) / (hub_hop / float(hub_sr))
                idx = torch.clamp(
                    torch.round(ratio * torch.arange(n_frames, device=device)).long(),
                    max=units.size(1) - 1,
                )
                units_100 = torch.gather(
                    units, 1, idx.unsqueeze(0).unsqueeze(-1).expand(1, n_frames, units.size(-1))
                )
                feat = units_100.transpose(1, 2).float()  # [1, 768, n_frames]
                curves = _compute_power_curve(seg_44k, n_frames, win_size, hop_size)
                ph_frame_logits, ph_edge_logits = fa_head(feat, curves)

            seg_dur = seg_44k.numel() / float(sr_target)
            num_valid = max(1, min(ph_frame_logits.shape[-1], int((seg_dur * sr_target + 0.5) / hop_size)))
            fl_np = ph_frame_logits[0, :, :num_valid].float().cpu().numpy()
            el_np = ph_edge_logits[0, :num_valid].float().cpu().numpy()

            ph_idx_seq, ph_intervals, phrase_conf = _viterbi_align_phonemes(
                fl_np, el_np, ph_seq_ids, frame_length=frame_len
            )

            # Aggregate phoneme intervals AND exact acoustic syllable spans for each word
            word_bounds: Dict[int, List[float]] = {}
            word_ph_spans: Dict[int, List[Tuple[str, float, float]]] = {}
            for dec_i, s_idx in enumerate(ph_idx_seq):
                lw = ph_to_local_w[s_idx]
                if lw < 0:
                    continue
                ph_lbl = ph_seq[s_idx]
                t0_p = float(ph_intervals[dec_i, 0]) + c_start
                t1_p = float(ph_intervals[dec_i, 1]) + c_start
                word_ph_spans.setdefault(lw, []).append((ph_lbl, t0_p, t1_p))
                if lw not in word_bounds:
                    word_bounds[lw] = [t0_p, t1_p]
                else:
                    word_bounds[lw][0] = min(word_bounds[lw][0], t0_p)
                    word_bounds[lw][1] = max(word_bounds[lw][1], t1_p)

            if len(word_bounds) == len(w_indices):
                for local_i, global_i in enumerate(w_indices):
                    w0, w1 = word_bounds[local_i]
                    rw = rough_words[global_i]
                    # Confidence-gated anti-jump guard: allow HubertFA up to 0.85s rescue when MMS_FA was low-conf
                    max_jump = 0.85 if (rw.confidence < 0.45 and phrase_conf >= 0.45) else 0.35
                    if abs(w0 - rw.start_sec) > max_jump:
                        continue
                    # Anti-truncation guard: never chop >0.30s off a held word's tail (e.g. "deception", "night")
                    if w1 < rw.end_sec - 0.30:
                        w1 = rw.end_sec
                    # Short-word articulation floor (e.g. "us" in "led us")
                    if w1 < w0 + 0.055:
                        w1 = max(w0 + 0.055, rw.end_sec)

                    ph_spans_w = word_ph_spans.get(local_i, [])
                    w0, snapped_pc = _compute_neural_vowel_pcenter(w0, w1, ph_spans_w)
                    if snapped_pc:
                        neural_pcenter_count += 1

                    raw_syls = group_phoneme_intervals_into_syllables(ph_spans_w)
                    if raw_syls:
                        # Clamp syllable spans to [w0, w1] so final held syllable extends to w1
                        syl_list = [(max(w0, s0), min(w1, max(s0, s1))) for s0, s1 in raw_syls]
                        syl_list[0] = (w0, max(w0, syl_list[0][1]))
                        syl_list[-1] = (syl_list[-1][0], max(syl_list[-1][0], w1))
                        syl_spans = tuple(syl_list)
                    else:
                        syl_spans = ()

                    refined[global_i] = AlignedWord(
                        word=rw.word,
                        start_sec=w0,
                        end_sec=w1,
                        confidence=max(rw.confidence, phrase_conf),
                        syllable_spans=syl_spans,
                    )
                ok_phrases += 1
        except Exception as exc:
            print(f"[Stage 3 - HubertFA] Phrase {p_idx + 1}/{len(phrases)} fallback to MMS_FA ({exc})")

    print(
        f"[Stage 3 - HubertFA] Refined {ok_phrases}/{len(phrases)} phrase(s) in "
        f"{time.perf_counter() - t0:.2f}s (neural vowel P-center snapped {neural_pcenter_count}/{len(words)} words)."
    )
    return refined

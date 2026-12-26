"""Gestalt Pitch CVAE (RTX 4090) + Built-In Expressive Pitch Style Presets."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .stage2_tempo_pitch import TempoPoint, TimeAxis, detect_vocal_key_scale
from .stage4_ustx import _rdp_simplify
from .ust_parser import (
    FRAMES_PER_NOTE,
    MAX_CENT_DEV,
    ParsedNote,
    TrainingPhrase,
    build_phrase_context,
    parse_ustx_file,
    split_into_phrases,
)


def decompose_pitch_curve(curve: np.ndarray, sigma: float = 2.5) -> Tuple[np.ndarray, np.ndarray]:
    """Split a pitch curve into slow trend (slides/scoops) + fast detail (vibrato).

    Uses an edge-padded 1D Gaussian low-pass filter so slow pitch trajectories stay intact
    while 4-8 Hz vibrato oscillations are isolated cleanly into the residual.
    """
    arr = np.asarray(curve, dtype=np.float32)
    if arr.size < 5 or sigma <= 0.0:
        return arr.copy(), np.zeros_like(arr)

    radius = max(2, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / float(sigma)) ** 2)
    kernel /= float(np.sum(kernel))

    padded = np.pad(arr, (radius, radius), mode="edge")
    slow = np.convolve(padded, kernel, mode="valid").astype(np.float32)
    fast = (arr - slow).astype(np.float32)
    return slow, fast


def blend_pitch_curves_vibrato_safe(
    orig_curve: np.ndarray,
    gen_curve: np.ndarray,
    blend_original: float,
    vibrato_source: str = "auto",
) -> np.ndarray:
    """Blend human and AI/preset pitd curves without destructive vibrato phase cancellation.

    vibrato_source:
      - 'auto': blend slow trends, keep one vibrato source (human if blend >= 0.5 else AI/preset)
      - 'human': blend slow trends, always keep original singer's vibrato
      - 'ai': blend slow trends, always keep AI/preset vibrato
      - 'linear': legacy direct linear blend of full curves
    """
    alpha = float(np.clip(blend_original, 0.0, 1.0))
    orig = np.asarray(orig_curve, dtype=np.float32)
    gen = np.asarray(gen_curve, dtype=np.float32)

    if vibrato_source == "linear":
        return np.clip((alpha * orig) + ((1.0 - alpha) * gen), -MAX_CENT_DEV, MAX_CENT_DEV)

    if alpha <= 1e-6 and vibrato_source in ("auto", "ai"):
        return np.clip(gen, -MAX_CENT_DEV, MAX_CENT_DEV)
    if alpha >= 1.0 - 1e-6 and vibrato_source in ("auto", "human"):
        return np.clip(orig, -MAX_CENT_DEV, MAX_CENT_DEV)

    orig_slow, orig_vib = decompose_pitch_curve(orig)
    gen_slow, gen_vib = decompose_pitch_curve(gen)
    blended_slow = (alpha * orig_slow) + ((1.0 - alpha) * gen_slow)

    if vibrato_source == "human":
        chosen_vib = orig_vib
    elif vibrato_source == "ai":
        chosen_vib = gen_vib
    else:
        chosen_vib = orig_vib if alpha >= 0.5 else gen_vib

    return np.clip(blended_slow + chosen_vib, -MAX_CENT_DEV, MAX_CENT_DEV)


def _generate_preset_phrase_curve(phrase: List[ParsedNote], preset: str, intensity: float = 1.0) -> np.ndarray:
    """Deterministic expressive pitch curve presets (works immediately with zero training)."""
    out = np.zeros(len(phrase) * FRAMES_PER_NOTE, dtype=np.float32)
    t_norm = np.linspace(0.0, 1.0, FRAMES_PER_NOTE, dtype=np.float32)

    for i, note in enumerate(phrase):
        s = i * FRAMES_PER_NOTE
        e = s + FRAMES_PER_NOTE
        prev_iv = (note.tone - phrase[i - 1].tone) if i > 0 else 0
        next_iv = (phrase[i + 1].tone - note.tone) if i + 1 < len(phrase) else 0
        seg = np.zeros(FRAMES_PER_NOTE, dtype=np.float32)

        if preset == "clean_pop":
            # Smooth original pitd with gentle moving average
            k = np.ones(5, dtype=np.float32) / 5.0
            seg = np.convolve(note.pitd_rel, k, mode="same") * 0.65

        elif preset == "rock_scoop":
            # Scale scoop depth down on short notes (< 240 ticks) so fast notes hit pitch dead-center
            dur_scale = float(np.clip(note.duration_tick / 240.0, 0.25, 1.0))
            if i == 0:
                seg += (-95.0 * dur_scale) * np.exp(-t_norm * 10.0)
            elif prev_iv >= 3:
                seg += (-55.0 * dur_scale) * np.exp(-t_norm * 11.0) + (22.0 * dur_scale) * np.exp(-((t_norm - 0.22) / 0.12) ** 2)
            elif prev_iv <= -3:
                seg += (48.0 * dur_scale) * np.exp(-t_norm * 11.0)
            # Subtle expressive vibrato on sustained notes (> 320 ticks)
            if note.duration_tick >= 320:
                env = np.clip((t_norm - 0.30) / 0.25, 0.0, 1.0) * np.clip((1.0 - t_norm) / 0.15, 0.0, 1.0)
                cycles = max(1.5, note.duration_tick / 160.0)
                seg += env * 24.0 * np.sin(2.0 * np.pi * cycles * t_norm)
            # Phrase-end fall-off
            if i == len(phrase) - 1 and note.duration_tick >= 280:
                tail = np.clip((t_norm - 0.80) / 0.20, 0.0, 1.0)
                seg += -70.0 * (tail ** 2)

        elif preset == "ballad_vibrato":
            dur_scale = float(np.clip(note.duration_tick / 240.0, 0.25, 1.0))
            if i == 0:
                seg += (-60.0 * dur_scale) * np.exp(-t_norm * 8.5)
            elif prev_iv != 0:
                seg += (float(np.clip(-prev_iv * 15.0, -75.0, 75.0)) * dur_scale) * np.exp(-t_norm * 9.5)
            # Warm delayed vibrato on notes > 260 ticks
            if note.duration_tick >= 260:
                env = np.clip((t_norm - 0.25) / 0.30, 0.0, 1.0) * np.clip((1.0 - t_norm) / 0.15, 0.0, 1.0)
                cycles = max(1.5, note.duration_tick / 175.0)
                seg += env * 30.0 * np.sin(2.0 * np.pi * cycles * t_norm)
            if i == len(phrase) - 1 and note.duration_tick >= 320:
                tail = np.clip((t_norm - 0.82) / 0.18, 0.0, 1.0)
                seg += -48.0 * (tail ** 2)

        else:
            seg = note.pitd_rel.copy()

        out[s:e] = np.clip(seg * intensity, -MAX_CENT_DEV, MAX_CENT_DEV)
    return out


def build_cvae_model(latent_dim: int = 16, hidden_dim: int = 96):
    """Instantiate the 1D Conv Conditional Variational Autoencoder (PyTorch)."""
    import torch
    import torch.nn as nn

    class GestaltPitchCVAE(nn.Module):
        def __init__(self, c_dim: int = 6, z_dim: int = latent_dim, h_dim: int = hidden_dim) -> None:
            super().__init__()
            self.z_dim = z_dim
            self.hidden_dim = h_dim
            self.encoder = nn.Sequential(
                nn.Conv1d(c_dim + 1, h_dim, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(h_dim, h_dim, kernel_size=5, padding=4, dilation=2),
                nn.GELU(),
                nn.Conv1d(h_dim, h_dim, kernel_size=5, padding=8, dilation=4),
                nn.GELU(),
            )
            self.fc_mu = nn.Linear(h_dim, z_dim)
            self.fc_logvar = nn.Linear(h_dim, z_dim)

            self.decoder = nn.Sequential(
                nn.Conv1d(c_dim + z_dim, h_dim, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(h_dim, h_dim, kernel_size=5, padding=4, dilation=2),
                nn.GELU(),
                nn.Conv1d(h_dim, h_dim, kernel_size=5, padding=8, dilation=4),
                nn.GELU(),
                nn.Conv1d(h_dim, h_dim // 2, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv1d(h_dim // 2, 1, kernel_size=3, padding=1),
                nn.Tanh(),
            )

        def encode(self, ctx: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            h = self.encoder(torch.cat([ctx, target], dim=1))
            pooled = h.mean(dim=-1)
            return self.fc_mu(pooled), self.fc_logvar(pooled)

        def decode(self, ctx: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            z_expand = z.unsqueeze(-1).expand(-1, -1, ctx.shape[-1])
            return self.decoder(torch.cat([ctx, z_expand], dim=1))

        def forward(self, ctx: torch.Tensor, target: torch.Tensor):
            mu, logvar = self.encode(ctx, target)
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
            pred = self.decode(ctx, z)
            return pred, mu, logvar

    return GestaltPitchCVAE()


def train_gestalt_cvae(
    phrases: List[TrainingPhrase],
    save_path: Path,
    epochs: int = 80,
    latent_dim: int = 16,
    lr: float = 1e-3,
    device_str: str = "cuda",
    progress_cb: Optional[Callable[[int, int, float], None]] = None,
) -> dict:
    """Train a Gestalt Pitch CVAE on mixed UST/USTX phrases on RTX 4090."""
    if len(phrases) < 4:
        raise ValueError("Need at least 4 tuned phrases to train a Gestalt Pitch CVAE.")

    import torch
    import torch.nn.functional as F

    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    model = build_cvae_model(latent_dim=latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Pad all phrases in mini-batches dynamically
    rng = np.random.default_rng(42)
    batch_size = min(16, len(phrases))
    final_loss = 0.0

    model.train()
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(phrases))
        ep_loss = 0.0
        steps = 0
        # KL annealing prevents posterior collapse while preserving sharp scoops
        beta = min(0.015, 0.015 * (ep / max(1, epochs * 0.4)))

        for start in range(0, len(phrases), batch_size):
            batch_idx = order[start : start + batch_size]
            max_t = max(phrases[i].context.shape[1] for i in batch_idx)
            ctx_b = np.zeros((len(batch_idx), 6, max_t), dtype=np.float32)
            tgt_b = np.zeros((len(batch_idx), 1, max_t), dtype=np.float32)
            mask_b = np.zeros((len(batch_idx), 1, max_t), dtype=np.float32)

            for bi, idx in enumerate(batch_idx):
                t_len = phrases[idx].context.shape[1]
                ctx_b[bi, :, :t_len] = phrases[idx].context
                tgt_b[bi, :, :t_len] = phrases[idx].target
                mask_b[bi, :, :t_len] = 1.0

            ctx_t = torch.from_numpy(ctx_b).to(device)
            tgt_t = torch.from_numpy(tgt_b).to(device)
            mask_t = torch.from_numpy(mask_b).to(device)

            optimizer.zero_grad()
            pred, mu, logvar = model(ctx_t, tgt_t)

            # Reconstruction + first-derivative loss (keeps scoops & vibrato crisp!)
            recon = (F.smooth_l1_loss(pred, tgt_t, reduction="none") * mask_t).sum() / mask_t.sum().clamp_min(1.0)
            dp = pred[:, :, 1:] - pred[:, :, :-1]
            dt = tgt_t[:, :, 1:] - tgt_t[:, :, :-1]
            dm = mask_t[:, :, 1:] * mask_t[:, :, :-1]
            deriv = (F.smooth_l1_loss(dp, dt, reduction="none") * dm).sum() / dm.sum().clamp_min(1.0)
            kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())

            loss = recon + 0.6 * deriv + beta * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            ep_loss += float(loss.item())
            steps += 1

        final_loss = ep_loss / max(1, steps)
        if progress_cb is not None:
            progress_cb(ep, epochs, final_loss)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "latent_dim": latent_dim,
            "hidden_dim": 96,
            "num_phrases": len(phrases),
            "final_loss": final_loss,
        },
        save_path,
    )
    return {
        "saved_to": str(save_path),
        "device": str(device),
        "epochs": epochs,
        "phrases": len(phrases),
        "final_loss": round(final_loss, 5),
    }



def _enforce_musical_intonation(
    curve: np.ndarray,
    phrase: List[ParsedNote],
    mode: str,
) -> np.ndarray:
    """Eliminate vocal pitch cracks and lock each note's sustained core in tune.

    Preserves expressive onset scoops, tail releases, and natural vibrato while
    preventing sour sustained pitch drift or single-frame F0 glitches.
    """
    out = np.asarray(curve, dtype=np.float32).copy()
    is_orig = (mode == "original")
    center_tol = 12.0 if is_orig else 8.0
    core_cap = 65.0 if is_orig else 55.0
    edge_cap = 140.0 if is_orig else 120.0

    for i, note in enumerate(phrase):
        s = i * FRAMES_PER_NOTE
        e = s + FRAMES_PER_NOTE
        seg = out[s:e].copy()
        if seg.size < 4:
            continue

        # 1. Remove single-frame pitch cracks (> 35 cent outlier spikes)
        padded = np.pad(seg, (1, 1), mode="edge")
        med3 = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]], axis=0), axis=0)
        spikes = np.abs(seg - med3) > 35.0
        seg[spikes] = med3[spikes]

        # 2. Anchor sustained middle 50% (frames 8..24) dead-on in tune
        q1 = FRAMES_PER_NOTE // 4
        q3 = (3 * FRAMES_PER_NOTE) // 4
        core_med = float(np.median(seg[q1:q3]))
        if abs(core_med) > center_tol:
            shift = core_med - float(np.sign(core_med)) * center_tol
            seg = seg - shift

        # 3. Musical bounds: tighter on sustained core, generous on onset scoop & tail release
        seg[q1:q3] = np.clip(seg[q1:q3], -core_cap, core_cap)
        seg[:q1] = np.clip(seg[:q1], -edge_cap, edge_cap)
        seg[q3:] = np.clip(seg[q3:], -edge_cap, edge_cap)

        # Short notes (< 160 ticks) should land quickly without wild swings
        if note.duration_tick < 160:
            seg = np.clip(seg, -65.0, 65.0)

        out[s:e] = seg
    return out



def sanitize_ustx_notes_scale_and_spikes(
    notes: List[ParsedNote],
    bpm: float = 120.0,
    min_diatonic_ratio: float = 0.88,
) -> Tuple[List[ParsedNote], Dict[int, int]]:
    """Repair isolated harmonic spikes & short out-of-scale notes on existing .ustx notes.

    Returns (updated_notes, {note_index: new_tone}) so both the generated pitch curve and
    saved .ustx note tones stay locked in scale.
    """
    if len(notes) < 4:
        return notes, {}

    ms_per_tick = (60000.0 / max(40.0, float(bpm))) / 480.0
    tones = [int(n.tone) for n in notes]
    changed: Dict[int, int] = {}

    # Pass 1: Isolated harmonic/subharmonic spikes inside same phrase (gap <= 150 ms)
    for i in range(1, len(notes) - 1):
        dur_ms = notes[i].duration_tick * ms_per_tick
        gap_prev = (notes[i].position_tick - (notes[i - 1].position_tick + notes[i - 1].duration_tick)) * ms_per_tick
        gap_next = (notes[i + 1].position_tick - (notes[i].position_tick + notes[i].duration_tick)) * ms_per_tick
        if dur_ms > 280.0 or gap_prev > 150.0 or gap_next > 150.0:
            continue
        d_prev = tones[i] - tones[i - 1]
        d_next = tones[i] - tones[i + 1]
        same_side = (d_prev > 0 and d_next > 0) or (d_prev < 0 and d_next < 0)
        if same_side and min(abs(d_prev), abs(d_next)) >= 6 and abs(tones[i - 1] - tones[i + 1]) <= 5:
            new_t = tones[i - 1] if notes[i - 1].duration_tick >= notes[i + 1].duration_tick else tones[i + 1]
            tones[i] = new_t
            changed[i] = new_t

    # Pass 2: Short out-of-scale glissando/passing notes
    _key, scale_pcs, ratio, pc_hist = detect_vocal_key_scale(
        [(tones[i], float(notes[i].duration_tick)) for i in range(len(notes))]
    )
    if ratio >= min_diatonic_ratio:
        for i in range(len(notes)):
            if (tones[i] % 12) in scale_pcs:
                continue
            dur_ms = notes[i].duration_tick * ms_per_tick
            if dur_ms > 220.0:
                continue
            old_t = tones[i]
            cands = []
            if i > 0 and (tones[i - 1] % 12) in scale_pcs and abs(tones[i - 1] - old_t) <= 2:
                cands.append((abs(tones[i - 1] - old_t), -notes[i - 1].duration_tick, tones[i - 1]))
            if i + 1 < len(notes) and (tones[i + 1] % 12) in scale_pcs and abs(tones[i + 1] - old_t) <= 2:
                cands.append((abs(tones[i + 1] - old_t), -notes[i + 1].duration_tick, tones[i + 1]))
            if cands:
                cands.sort()
                new_t = cands[0][2]
            else:
                up_ok = ((old_t + 1) % 12) in scale_pcs
                dn_ok = ((old_t - 1) % 12) in scale_pcs
                if up_ok and dn_ok:
                    new_t = (old_t + 1) if pc_hist[(old_t + 1) % 12] >= pc_hist[(old_t - 1) % 12] else (old_t - 1)
                elif up_ok:
                    new_t = old_t + 1
                else:
                    new_t = old_t - 1
            tones[i] = new_t
            changed[i] = new_t

    if not changed:
        return notes, {}

    updated: List[ParsedNote] = []
    for i, n in enumerate(notes):
        if i in changed:
            updated.append(
                ParsedNote(
                    position_tick=n.position_tick,
                    duration_tick=n.duration_tick,
                    tone=changed[i],
                    lyric=n.lyric,
                    pitd_rel=np.zeros_like(n.pitd_rel),
                )
            )
        else:
            updated.append(n)
    return updated, changed


def apply_pitch_style_to_ustx(
    base_ustx: Path,
    out_ustx: Path,
    mode: str,
    model_path: Optional[Path] = None,
    temperature: float = 0.85,
    intensity: float = 1.0,
    blend_original: float = 0.0,
    seed: int = 42,
    vibrato_source: str = "auto",
) -> Path:
    """Apply a built-in preset or trained Gestalt CVAE model to a base .ustx file."""
    from ruamel.yaml import YAML

    notes = parse_ustx_file(base_ustx)
    # Auto-clean harmonic spikes & short out-of-scale glitches on base .ustx before styling
    notes, tone_fixes = sanitize_ustx_notes_scale_and_spikes(notes)
    phrases = split_into_phrases(notes)

    cvae_model = None
    cvae_device = None
    cvae_z_dim = 16
    if mode == "gestalt_cvae":
        if model_path is None or not model_path.exists():
            raise FileNotFoundError(f"Gestalt model not found: {model_path}")
        import torch

        cvae_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(model_path, map_location=cvae_device, weights_only=True)
        cvae_z_dim = int(ckpt.get("latent_dim", 16))
        cvae_model = build_cvae_model(
            latent_dim=cvae_z_dim, hidden_dim=int(ckpt.get("hidden_dim", 96))
        ).to(cvae_device)
        cvae_model.load_state_dict(ckpt["state_dict"])
        cvae_model.eval()

    rng = np.random.default_rng(seed)
    xs_all: List[int] = []
    ys_all: List[int] = []

    for phrase in phrases:
        orig_curve = np.concatenate([n.pitd_rel for n in phrase], axis=0)
        if mode == "original":
            gen_curve = orig_curve
        elif mode == "gestalt_cvae" and cvae_model is not None:
            import torch

            ctx = build_phrase_context(phrase)
            ctx_t = torch.from_numpy(ctx[None, :, :]).to(cvae_device)
            z_np = rng.normal(0.0, max(0.05, temperature), size=(1, cvae_z_dim)).astype(np.float32)
            z_t = torch.from_numpy(z_np).to(cvae_device)
            with torch.inference_mode():
                pred = cvae_model.decode(ctx_t, z_t).cpu().numpy()[0, 0]
            gen_curve = np.clip(pred * MAX_CENT_DEV * intensity, -MAX_CENT_DEV, MAX_CENT_DEV)
        else:
            gen_curve = _generate_preset_phrase_curve(phrase, preset=mode, intensity=intensity)

        if mode == "original":
            final_curve = _enforce_musical_intonation(orig_curve, phrase, mode="original")
        else:
            gen_clean = _enforce_musical_intonation(gen_curve, phrase, mode=mode)
            orig_for_blend = _enforce_musical_intonation(orig_curve, phrase, mode="original")
            final_curve = blend_pitch_curves_vibrato_safe(
                orig_for_blend,
                gen_clean,
                blend_original=blend_original,
                vibrato_source=vibrato_source,
            )
            final_curve = _enforce_musical_intonation(final_curve, phrase, mode=mode)

        for i, note in enumerate(phrase):
            seg = final_curve[i * FRAMES_PER_NOTE : (i + 1) * FRAMES_PER_NOTE]
            t_ticks = np.linspace(
                note.position_tick,
                note.position_tick + note.duration_tick,
                FRAMES_PER_NOTE,
            )
            seg_xs: List[int] = []
            seg_ys: List[int] = []
            for tk, c_val in zip(t_ticks, seg):
                itk = int(round(float(tk)))
                if seg_xs and itk <= seg_xs[-1]:
                    continue
                seg_xs.append(itk)
                seg_ys.append(int(round(float(np.clip(c_val, -1200.0, 1200.0)))))
            s_xs, s_ys = _rdp_simplify(seg_xs, seg_ys, epsilon=6.0)
            prev_gap = (
                note.position_tick - (phrase[i - 1].position_tick + phrase[i - 1].duration_tick)
                if i > 0
                else 9999
            )
            next_gap = (
                phrase[i + 1].position_tick - (note.position_tick + note.duration_tick)
                if i + 1 < len(phrase)
                else 9999
            )
            lead_tk = max(0, note.position_tick - 5)
            if prev_gap > 60 and (not xs_all or lead_tk > xs_all[-1]):
                xs_all.append(lead_tk)
                ys_all.append(0)
            for xk, yk in zip(s_xs, s_ys):
                if xs_all and xk <= xs_all[-1]:
                    continue
                xs_all.append(int(xk))
                ys_all.append(int(yk))
            tail_tk = note.position_tick + note.duration_tick
            if next_gap > 60 and (not xs_all or tail_tk > xs_all[-1]):
                xs_all.append(tail_tk)
                ys_all.append(0)

    # Load base YAML 1.2 cleanly and replace pitd curve
    yaml = YAML()
    yaml.version = (1, 2)
    yaml.preserve_quotes = True
    yaml.default_flow_style = False
    yaml.width = 4096

    raw_text = base_ustx.read_text(encoding="utf-8")
    lines = [ln for ln in raw_text.splitlines() if not ln.startswith("%YAML")]
    data = yaml.load("\n".join(lines))

    # Persist any auto-repaired harmonic spike / out-of-scale note tones into the variant .ustx
    if tone_fixes and data.get("voice_parts"):
        raw_notes = data["voice_parts"][0].get("notes") or []
        valid_idx = 0
        for rn in raw_notes:
            dur = int(rn.get("duration", 0))
            lyr = str(rn.get("lyric", "")).strip()
            if dur <= 0 or not lyr or lyr.upper() == "R":
                continue
            if valid_idx in tone_fixes:
                rn["tone"] = int(tone_fixes[valid_idx])
            valid_idx += 1

    # Final strict monotonicity guarantee required by OpenUTAU UCurve
    mono_xs: List[int] = []
    mono_ys: List[int] = []
    for xk, yk in zip(xs_all, ys_all):
        if mono_xs and xk <= mono_xs[-1]:
            continue
        mono_xs.append(int(xk))
        mono_ys.append(int(yk))

    vp = data["voice_parts"][0]
    curves = [c for c in (vp.get("curves") or []) if c.get("abbr") != "pitd"]
    if mono_xs:
        curves.append({"xs": mono_xs, "ys": mono_ys, "abbr": "pitd"})
    vp["curves"] = curves

    # Keep wave_parts pointing directly to off_vocal.wav in the same folder
    import os
    for wp in (data.get("wave_parts") or []):
        rel = wp.get("relative_path")
        if rel:
            orig_audio = (base_ustx.parent / rel).resolve()
            if orig_audio.exists():
                rel_new = os.path.relpath(orig_audio, out_ustx.parent.resolve())
                wp["relative_path"] = rel_new.replace("\\", "/")

    out_ustx.parent.mkdir(parents=True, exist_ok=True)
    with out_ustx.open("w", encoding="utf-8") as f:
        yaml.dump(data, f)
    return out_ustx

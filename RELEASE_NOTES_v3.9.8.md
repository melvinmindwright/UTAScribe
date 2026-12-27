## UTAScribe Studio v3.9.8 — HubertFA English Baseline

Switches the recommended English alignment workflow to **HubertFA** with multi-pass timing, syntactic boundary protection, and pitch-outlier hardening for `.svp` and `.ustx` exports.

### Highlights
- **HubertFA Alignment & Onset Locking:** Singing-trained boundaries with FCPE voicing-onset locking and dynamic `-18.0 LUFS` mix calibration.
- **Syntactic & Stress Safeguards (`stage3_syntax.py`):** Local CPU `spaCy` (`en_core_web_sm`) phrase-boundary repair (with heuristic fallback) and optional `nltk` `cmudict` iambic/trochaic stress guards.
- **Multi-Syllable & Phrase Timing (`stage3_align.py`):** Ratio-based onset rebalancing (`journey`, `content`, `comfort`), 3-syllable middle-schwa capping (`paralyzed`), pinched-word borrowing (`washed up`), phrase-aware fallback pickup right-anchoring, and line-boundary breath carving.
- **Pitch & Stub Hardening:** Sub-harmonic / backing-harmony pitch-drop clamping, octave-fold protection, and sub-80 ms trailing `+` stub absorption.
- **Known Limitations:** Fast/dense rock choruses with heavy backing harmonies can still leave occasional low-confidence drift runs or require light manual phoneme tweaks in Synthesizer V.

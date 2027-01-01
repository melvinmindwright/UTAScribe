"""Stage 3B-Syntax: Local Syntactic Phrase-Boundary Cross-Reference (UTAScribe v3.9.4).

Uses local CPU spaCy (`en_core_web_sm`, ~15 ms/song, zero VRAM) with an automatic
zero-dependency English phrase-grammar fallback when spaCy is not installed.

Fixes acoustic phrase-boundary inversions where a held phrase-ending vowel before a
breath rest causes the forced aligner to dump the NEXT phrase's first word onto the
held tail (e.g., "could be a witch's curse | signed ... [830ms rest] ... in blood").
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from .config import PipelineConfig
from .stage2_tempo_pitch import RawNote

_SPACY_NLP = None
_SPACY_TRIED = False

_PREPOSITIONS = frozenset({
    "in", "on", "at", "by", "for", "with", "from", "to", "into", "onto",
    "of", "off", "out", "over", "under", "through", "about", "around",
    "without", "within", "between", "against", "across", "behind", "before", "after",
})

_DETERMINERS_AND_AUX = frozenset({
    "a", "an", "the", "my", "your", "his", "her", "its", "our", "their",
    "this", "that", "these", "those", "some", "any", "no", "every",
    "i", "you", "he", "she", "we", "they", "i'm", "you're", "we're", "they're",
    "i'll", "i've", "don't", "can't", "won't", "didn't", "couldn't", "wouldn't",
    "and", "but", "or", "so", "if", "when", "while", "because", "as",
})

_STRONG_RIGHT_DEPS = frozenset({
    "det", "poss", "aux", "auxpass", "neg", "mark", "cc", "prep", "amod", "compound", "nsubj", "nsubjpass",
})


def _get_spacy_nlp():
    """Lazy-load spaCy en_core_web_sm on CPU once; return None if unavailable."""
    global _SPACY_NLP, _SPACY_TRIED
    if not _SPACY_TRIED:
        _SPACY_TRIED = True
        try:
            import spacy  # type: ignore

            _SPACY_NLP = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
        except Exception:
            _SPACY_NLP = None
    return _SPACY_NLP


def _score_bonds_heuristic(tokens: List[str], line_indices: List[int]) -> List[Tuple[float, float]]:
    """Zero-dependency English syntactic bond estimator: returns (bond_left, bond_right) per word."""
    n = len(tokens)
    bonds: List[Tuple[float, float]] = [(0.0, 0.0)] * n
    for i in range(n):
        tok = tokens[i]
        prev_tok = tokens[i - 1] if i > 0 else ""
        next_tok = tokens[i + 1] if (i + 1) < n else ""
        same_prev_line = (i > 0) and (line_indices[i] == line_indices[i - 1])
        same_next_line = ((i + 1) < n) and (line_indices[i] == line_indices[i + 1])

        b_left = 0.25 if same_prev_line else 0.0
        b_right = 0.25 if same_next_line else 0.0

        # Determiners, auxiliaries, conjunctions, prepositions bind strongly to the right
        if tok in _DETERMINERS_AND_AUX or tok in _PREPOSITIONS:
            b_right += 0.55
        # Previous word is a determiner/preposition/possessive -> binds strongly to current word
        if prev_tok in _DETERMINERS_AND_AUX or prev_tok in _PREPOSITIONS or prev_tok.endswith("'s"):
            b_left += 0.55
        # Participial / verb + preposition onset (e.g., "signed in", "bound on", "lost in")
        if next_tok in _PREPOSITIONS and tok not in _PREPOSITIONS and tok not in _DETERMINERS_AND_AUX:
            if tok.endswith(("ed", "ing", "en", "nt", "nd")) or len(tok) >= 4:
                b_right += 0.55
                # If previous word wasn't a determiner/preposition/aux, left bond is weak (completed NP)
                if prev_tok not in _DETERMINERS_AND_AUX and prev_tok not in _PREPOSITIONS and not prev_tok.endswith("'s"):
                    b_left = min(b_left, 0.10)

        bonds[i] = (min(1.0, b_left), min(1.0, b_right))
    return bonds


def compute_syntactic_bond_scores(
    tokens: List[str],
    line_indices: List[int],
) -> Tuple[List[Tuple[float, float]], str]:
    """Compute (bond_left, bond_right) in [0, 1] for each word using spaCy or heuristic fallback."""
    if not tokens:
        return [], "none"

    nlp = _get_spacy_nlp()
    if nlp is None:
        return _score_bonds_heuristic(tokens, line_indices), "heuristic"

    try:
        from spacy.tokens import Doc  # type: ignore

        doc = Doc(nlp.vocab, words=tokens)
        for _name, proc in nlp.pipeline:
            doc = proc(doc)

        n = len(tokens)
        bonds: List[Tuple[float, float]] = []
        for i in range(n):
            tk = doc[i]
            b_left = 0.0
            b_right = 0.0

            if i > 0:
                prev_tk = doc[i - 1]
                if tk.head.i == prev_tk.i or prev_tk.head.i == tk.i:
                    dep = tk.dep_ if tk.head.i == prev_tk.i else prev_tk.dep_
                    # Direct dependency link between i-1 and i
                    if dep in ("acl", "advcl", "relcl", "appos", "parataxis"):
                        # Clause/participial modifier boundary (e.g., "curse <-acl- signed"):
                        # weak acoustic bond across a breath rest!
                        b_left = 0.15
                    elif dep in _STRONG_RIGHT_DEPS or dep in ("pobj", "dobj", "attr"):
                        b_left = 0.85
                    else:
                        b_left = 0.55
                elif line_indices[i] == line_indices[i - 1]:
                    # Recognize indirect shared-head NP/PP modifiers (e.g. "a heavy heart", "of a home")
                    if prev_tk.head.i == tk.head.i and prev_tk.dep_ in _STRONG_RIGHT_DEPS:
                        b_left = 0.75
                    elif (
                        tk.head.head.i == prev_tk.i
                        and prev_tk.dep_ in ("prep", "mark", "cc")
                        and tk.dep_ in _STRONG_RIGHT_DEPS
                    ):
                        b_left = 0.75
                    else:
                        b_left = 0.15

            if i + 1 < n:
                next_tk = doc[i + 1]
                if tk.head.i == next_tk.i or next_tk.head.i == tk.i:
                    dep = next_tk.dep_ if next_tk.head.i == tk.i else tk.dep_
                    if dep in ("acl", "advcl", "relcl", "appos", "parataxis"):
                        b_right = 0.15
                    elif dep in _STRONG_RIGHT_DEPS or dep in ("pobj", "dobj", "attr"):
                        b_right = 0.85
                    else:
                        b_right = 0.55
                elif line_indices[i] == line_indices[i + 1]:
                    b_right = 0.15

            bonds.append((b_left, b_right))
        return bonds, "spacy_en_core_web_sm"
    except Exception:
        return _score_bonds_heuristic(tokens, line_indices), "heuristic"


def fix_syntactic_phrase_boundaries(
    aligned_words: list,
    raw_notes: List[RawNote],
    cfg: PipelineConfig,
) -> Tuple[list, int]:
    """v3.9.4: Repair acoustic phrase-boundary inversions using line breaks + syntactic dependencies.

    Catches words glued to the held tail of the previous phrase before a real breath rest (>= 350 ms)
    when lyric line breaks or syntactic dependency bonds show the word belongs to the NEXT phrase
    (e.g., "witch's curse | signed ... [830ms rest] ... in blood" -> hands the held tail back to
    "curse" and moves "signed" across the rest onto "in blood").
    """
    if (
        not getattr(cfg, "enable_syntactic_boundary_guard", True)
        or len(aligned_words) < 3
    ):
        return list(aligned_words), 0

    from .stage3_align import AlignedWord

    out = list(aligned_words)
    tokens = [(aw.word.display or aw.word.align_token or "").strip().lower() for aw in out]
    line_indices = [getattr(aw.word, "line_index", 0) for aw in out]
    bonds, backend = compute_syntactic_bond_scores(tokens, line_indices)
    sorted_notes = sorted(raw_notes, key=lambda n: n.start_sec) if raw_notes else []

    rescued = 0
    for i in range(1, len(out) - 1):
        prev_aw = out[i - 1]
        cur_aw = out[i]
        next_aw = out[i + 1]

        prev_note_end = prev_aw.end_sec
        for n in sorted_notes:
            if n.start_sec <= prev_aw.end_sec + 0.12 and n.end_sec >= prev_aw.start_sec:
                if n.end_sec > prev_note_end and n.start_sec <= cur_aw.start_sec + 0.05:
                    prev_note_end = n.end_sec
        gap_prev = cur_aw.start_sec - prev_note_end
        gap_next = next_aw.start_sec - cur_aw.end_sec

        # Verify a genuine acoustic rest (>= 0.25s) in raw_notes between cur_aw.end_sec and next_aw.start_sec
        # so continuous sustained syllables (e.g. 'hea-vy' -> 'heart', 'pro-mi-sing' -> 'story') are never shifted.
        if sorted_notes and gap_next > 0.0:
            t0_g, t1_g = cur_aw.end_sec, next_aw.start_sec
            span_ns = [n for n in sorted_notes if n.end_sec >= t0_g - 0.04 and n.start_sec <= t1_g + 0.04]
            if not span_ns:
                acoustic_gap_next = gap_next
            else:
                max_g = max(0.0, span_ns[0].start_sec - t0_g)
                for k_g in range(len(span_ns) - 1):
                    max_g = max(max_g, span_ns[k_g + 1].start_sec - span_ns[k_g].end_sec)
                max_g = max(max_g, t1_g - span_ns[-1].end_sec)
                acoustic_gap_next = max_g
        else:
            acoustic_gap_next = gap_next

        # Case A: Word glued to previous phrase (or stranded on its held-vowel tail) before a real breath rest
        is_new_line = (line_indices[i] != line_indices[i - 1]) and (line_indices[i] == line_indices[i + 1])
        glued_to_prev = (gap_prev <= 0.18 and gap_next >= 0.35 and acoustic_gap_next >= 0.25)
        stranded_on_held_tail = (
            is_new_line
            and gap_next >= 0.80
            and acoustic_gap_next >= 0.25
            and gap_prev <= 0.45 * gap_next
        )
        if glued_to_prev or stranded_on_held_tail:
            b_left, b_right = bonds[i]
            strong_right_syntax = (line_indices[i] == line_indices[i + 1] and b_right >= 0.65 and (b_right - b_left) >= 0.45)

            if is_new_line or strong_right_syntax:
                # 1. Hand cur_aw's stolen held tail back to prev_aw
                prev_end_new = max(prev_aw.end_sec, cur_aw.end_sec)
                prev_syls = prev_aw.syllable_spans
                if prev_syls:
                    clamped = list(prev_syls)
                    clamped[-1] = (clamped[-1][0], max(clamped[-1][1], prev_end_new))
                    prev_syls = tuple(clamped)
                out[i - 1] = AlignedWord(
                    word=prev_aw.word,
                    start_sec=prev_aw.start_sec,
                    end_sec=float(prev_end_new),
                    confidence=prev_aw.confidence,
                    syllable_spans=prev_syls,
                )

                # 2. Place cur_aw across the breath rest right before next_aw
                target_start = None
                target_end = None
                for n in reversed(sorted_notes):
                    if n.end_sec <= next_aw.start_sec + 0.06 and n.start_sec >= cur_aw.end_sec + 0.18:
                        if next_aw.start_sec - n.end_sec <= 0.25:
                            target_start = n.start_sec
                            target_end = min(next_aw.start_sec, n.end_sec)
                            break

                if target_start is None or target_end is None:
                    # Never fabricate a word timestamp in empty silence when no unclaimed note exists across the rest.
                    continue

                if target_end - target_start >= 0.10:
                    out[i] = AlignedWord(
                        word=cur_aw.word,
                        start_sec=float(target_start),
                        end_sec=float(target_end),
                        confidence=cur_aw.confidence,
                        syllable_spans=(),
                    )
                    rescued += 1

    if rescued > 0:
        print(f"          [Stage 3B-Syntax] Syntactic phrase-boundary guard ({backend}) rescued {rescued} inverted word(s).")
    return out, rescued


_CMU_DICT = None
_CMU_TRIED = False


def get_word_stress_pattern(word: str) -> Optional[str]:
    """Return a compact stress pattern string (e.g. '01' for facade, '10' for never) or None.

    Uses NLTK cmudict if installed (zero VRAM, instant lookup); safely returns None if absent.
    """
    global _CMU_DICT, _CMU_TRIED
    clean = "".join(ch for ch in (word or "").lower() if ch.isalpha() or ch == "'")
    if not clean or len(clean) < 2:
        return None
    if not _CMU_TRIED:
        _CMU_TRIED = True
        try:
            from nltk.corpus import cmudict  # type: ignore

            _CMU_DICT = cmudict.dict()
        except Exception:
            _CMU_DICT = None
    if _CMU_DICT is None:
        return None
    entries = _CMU_DICT.get(clean)
    if not entries:
        return None
    phones = entries[0]
    digits = "".join(ph[-1] for ph in phones if ph and ph[-1] in ("0", "1", "2"))
    if not digits:
        return None
    # Collapse adjacent identical digits
    collapsed = digits[0]
    for d in digits[1:]:
        if d != collapsed[-1]:
            collapsed += d
    return collapsed

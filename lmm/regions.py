"""Bar-accurate region regeneration — "rewrite bars 5-8 of the bass part".

This is the feature that shows off the architecture, because it is not a new
model or even a new endpoint concept: it is `INFILL_SPAN` from masking.py,
pointed at a region the *user* chose instead of a random one.

Why it needs its own module
---------------------------
`masking.py` works in token indices, because during training a random span is
all we need. A user does not think in tokens; they drag across bars 5 to 8 of
one track. Translating between those two views is fiddly enough to deserve
isolating:

  1. Encode the score WITHOUT BPE, so `Bar_None` tokens are still visible and
     countable. After BPE, bar boundaries get merged into larger units and are
     no longer reliably findable.
  2. Find the token offsets of the requested bars in the target track.
  3. Split that track into pre / selected / post.
  4. BPE-encode each piece separately, then assemble in our layout.

One deliberate constraint: **the region must be within a single track.** During
training, `INFILL_SPAN` masks a contiguous span of the flattened body, which in
a multi-track layout almost always falls inside one track. Asking the model to
fill a bar range across every track at once would be a shape it has never seen,
and it would produce noticeably worse output. Restricting to one track keeps
inference matched to training — and it is the more natural UI anyway.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from miditok import TokSequence
from symusic import Score

from lmm.tokenizer import LMMTokenizer, program_to_family


@dataclass
class RegionPlan:
    """Everything needed to both prompt the model and rebuild the result."""
    prompt: list[int]
    prefix_len: int              # generated tokens start here
    head: list[int]              # ctrl + BOS + blocks before the generated span
    tail: list[int]              # blocks after it + EOS
    n_bars: int                  # total bars in the target track
    track_family: str


def _bar_offsets(tokens: list[str]) -> list[int]:
    return [i for i, t in enumerate(tokens) if t == "Bar_None"]


def _bpe(tok: LMMTokenizer, tokens: list[str]) -> list[int]:
    """Base tokens -> model-space ids (applies BPE when the tokenizer is trained)."""
    if not tokens:
        return []
    seq = TokSequence(tokens=list(tokens))
    tok.base.encode_token_ids(seq)
    return list(seq.ids)


def plan_region(
    tok: LMMTokenizer,
    score: Score | Path | str,
    track_index: int,
    start_bar: int,
    end_bar: int,
    tags: dict[str, str] | None = None,
    max_tracks: int = 6,
    max_len: int = 1024,
) -> RegionPlan:
    """Build the infill prompt for bars [start_bar, end_bar) of one track."""
    if not isinstance(score, Score):
        score = Score(str(score))

    # IMPORTANT: file order, NOT busiest-first.
    #
    # `encode_score` sorts tracks by note count, which is right for training.
    # Here it is actively wrong: the browser parses the same file in *file*
    # order, so a user clicking "strings" would silently regenerate whichever
    # track happened to be third-busiest. Same index, different instrument, no
    # error message — the worst kind of bug.
    #
    # The cost is a mild mismatch with the training distribution. Regenerating
    # the track the user actually pointed at is worth far more.
    tracks = [t for t in score.tracks if len(t.notes) > 0][:max_tracks]
    if not tracks:
        raise ValueError("that MIDI file has no notes")
    if not 0 <= track_index < len(tracks):
        raise ValueError(f"track {track_index} out of range (0-{len(tracks)-1})")

    trimmed = Score(score.ticks_per_quarter)
    trimmed.tempos = score.tempos
    trimmed.time_signatures = score.time_signatures
    trimmed.tracks = tracks

    # encode_ids=False keeps Bar_None visible so we can count bars.
    base = tok.base.encode(trimmed, encode_ids=False)
    if not isinstance(base, list):
        base = [base]

    target_tokens = list(base[track_index].tokens)
    bars = _bar_offsets(target_tokens)
    n_bars = len(bars)
    if n_bars == 0:
        raise ValueError("could not find bar boundaries in that track")

    start_bar = max(0, min(start_bar, n_bars - 1))
    end_bar = max(start_bar + 1, min(end_bar, n_bars))

    s = bars[start_bar]
    e = bars[end_bar] if end_bar < n_bars else len(target_tokens)

    pre_ids = _bpe(tok, target_tokens[:s])
    post_ids = _bpe(tok, target_tokens[e:])

    families = [program_to_family(t.program, t.is_drum) for t in tracks]

    head: list[int] = list(tok.control_ids(tags or {})) + [tok.bos_id]
    for i in range(track_index):
        head += [tok.track_id, tok.prog_id(families[i])] + _bpe(tok, list(base[i].tokens))
    head += [tok.track_id, tok.prog_id(families[track_index])] + pre_ids

    tail: list[int] = list(post_ids)
    for i in range(track_index + 1, len(tracks)):
        tail += [tok.track_id, tok.prog_id(families[i])] + _bpe(tok, list(base[i].tokens))
    tail += [tok.eos_id]

    # The prompt is the training-time INFILL_SPAN shape: context with the hole
    # marked by <FILL>, then <SEP>, then (at inference) nothing yet.
    #
    # Crucially, `head` and `tail` above stay COMPLETE — they are what we splice
    # the result back into. Only the *prompt* gets trimmed to fit the context
    # window. Trimming the reassembly halves would silently delete the user's
    # music, which is a much worse bug than a slightly under-informed model.
    ctrl_n = len(tok.control_ids(tags or {})) + 1        # controls + BOS
    fixed = head[:ctrl_n] + [tok.track_id, tok.prog_id(families[track_index])]
    budget = max_len - len(fixed) - 2                    # room for FILL and SEP

    pre_ctx, post_ctx = pre_ids, post_ids
    others_before = head[ctrl_n:-len(pre_ids)] if pre_ids else head[ctrl_n:]
    others_after = tail[len(post_ids):-1]

    if budget < 32:
        raise ValueError("context window is too small for this piece")

    # Priority order: the music immediately around the hole matters most, other
    # tracks least. Drop from the outside in.
    if len(pre_ctx) + len(post_ctx) + len(others_before) + len(others_after) > budget:
        others_before, others_after = [], []
    half = budget // 2
    if len(pre_ctx) + len(post_ctx) > budget - len(others_before) - len(others_after):
        room = budget - len(others_before) - len(others_after)
        pre_ctx = pre_ctx[-min(len(pre_ctx), max(half, room - len(post_ctx))):]
        post_ctx = post_ctx[: max(0, room - len(pre_ctx))]

    prompt = (
        head[:ctrl_n]
        + others_before
        + [tok.track_id, tok.prog_id(families[track_index])]
        + list(pre_ctx)
        + [tok.fill_id]
        + list(post_ctx)
        + others_after
        + [tok.sep_id]
    )[:max_len]

    return RegionPlan(
        prompt=prompt,
        prefix_len=len(prompt),
        head=head,
        tail=tail,
        n_bars=n_bars,
        track_family=families[track_index],
    )


def apply_region(plan: RegionPlan, generated: list[int]) -> list[int]:
    """Splice the model's output back into the piece, in the right place."""
    return plan.head + list(generated) + plan.tail


def region_to_midi(tok: LMMTokenizer, plan: RegionPlan, generated: list[int],
                   path: Path | str) -> None:
    tok.ids_to_midi(apply_region(plan, generated), path)

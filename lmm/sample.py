"""Sampling — including the classifier-free guidance that makes tags bite.

Two things happen here that are easy to get wrong and very visible when you do:

1. **Classifier-free guidance (CFG).** We run the model twice per step: once
   with the user's control tokens, once with them stripped. Then we extrapolate
   away from the unconditional prediction:

       logits = uncond + scale * (cond - uncond)

   With scale=1.0 this is ordinary conditional sampling. Push it to 2-3 and the
   tags visibly steer the output. This is only possible because masking.py
   randomly dropped control tokens during training, giving the model a real
   unconditional mode. It costs 2x compute per step; at 20M params on CPU that
   is still fast enough to be interactive.

2. **KV caching.** Without it, generating 500 tokens re-runs attention over the
   whole prefix 500 times. With it, each step is O(1) in the prefix. This is the
   difference between a demo that feels instant and one that feels broken.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from lmm.model import LMM
from lmm.tokenizer import LMMTokenizer


def _filter_logits(logits: torch.Tensor, temperature: float, top_k: int,
                   top_p: float) -> torch.Tensor:
    logits = logits / max(temperature, 1e-5)

    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.size(-1)))[0][..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = probs - F.softmax(sorted_logits, dim=-1) > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(
            -1, sorted_idx, sorted_logits
        )

    return logits




# ---------------------------------------------------------------------------
# Repetition control
# ---------------------------------------------------------------------------
# An undertrained model loops. It finds a phrase it is confident about and
# plays it forever, because at every step the highest-probability continuation
# is "the thing I just did". Four independent brakes, weakest to strongest:
#
#   repetition_penalty  down-weight ANY token seen recently        (soft, global)
#   no_repeat_ngram     forbid repeating an exact n-token sequence (hard, phrases)
#   max_note_repeat     cap how often one PITCH may sound in a window (hard, musical)
#   max_consecutive     cap identical tokens back to back           (hard, drones)
#
# These treat the symptom. The cure is more training — a well-trained model does
# not need them. But they turn "unlistenable" into "listenable" today, and at
# modest settings a trained model barely notices them.


def build_pitch_map(tok: LMMTokenizer) -> dict[int, tuple[int, ...]]:
    """token id -> the pitches it encodes. Cached on the tokenizer.

    A BPE token can expand to several base tokens, so one id may carry more
    than one note. Decoding the whole vocabulary once at startup is the only
    honest way to know which ids put which pitches on the page.
    """
    cached = getattr(tok, "_pitch_map", None)
    if cached is not None:
        return cached

    from miditok import TokSequence

    pmap: dict[int, tuple[int, ...]] = {}
    for tid in range(tok.base_size):
        seq = TokSequence(ids=[tid], are_ids_encoded=tok.base.is_trained)
        try:
            tok.base.decode_token_ids(seq)
            names = [str(t) for t in tok.base._ids_to_tokens(seq.ids)]
        except Exception:
            continue
        pitches = tuple(
            int(n.split("_")[1])
            for n in names
            if (n.startswith("Pitch_") or n.startswith("PitchDrum_"))
            and n.split("_")[1].isdigit()
        )
        if pitches:
            pmap[tid] = pitches

    tok._pitch_map = pmap
    return pmap


def _apply_repetition_penalty(logits, recent: list[int], penalty: float) -> None:
    """Standard CTRL-style penalty, in place.

    Dividing a positive logit and multiplying a negative one both push the token
    DOWN — the asymmetry matters, and getting it backwards quietly amplifies
    repetition instead of suppressing it.
    """
    if penalty == 1.0 or not recent:
        return
    ids = torch.tensor(sorted(set(recent)), device=logits.device, dtype=torch.long)
    vals = logits[0, ids]
    logits[0, ids] = torch.where(vals > 0, vals / penalty, vals * penalty)


def _banned_by_ngram(out: list[int], n: int) -> set[int]:
    """Tokens that would complete an n-gram already generated."""
    if n <= 0 or len(out) < n:
        return set()
    prefix = tuple(out[-(n - 1):]) if n > 1 else ()
    banned = set()
    for i in range(len(out) - n + 1):
        if tuple(out[i : i + n - 1]) == prefix:
            banned.add(out[i + n - 1])
    return banned


def _banned_by_note_budget(out: list[int], pmap: dict, window: int,
                           max_repeat: int) -> set[int]:
    """Pitches that have already had their turn in the recent window.

    This is the musical one: "no single note may sound more than N times in the
    last W tokens". It is what stops a hammered repeated note without also
    forbidding the ordinary repetition that real music is built from.
    """
    if max_repeat <= 0:
        return set()
    counts: dict[int, int] = {}
    for tid in out[-window:]:
        for pitch in pmap.get(tid, ()):
            counts[pitch] = counts.get(pitch, 0) + 1
    full = {p for p, c in counts.items() if c >= max_repeat}
    if not full:
        return set()
    return {tid for tid, ps in pmap.items() if any(p in full for p in ps)}


# Presets. Five independent knobs is a bad interface; "how hard should I push
# back on repetition" is the question people actually have. `note_repeat` is
# left as None here because the right value depends on the corpus — measure it
# with scripts/diagnose.py and pass it explicitly.
REPETITION_PRESETS = {
    "off":    dict(repetition_penalty=1.0,  no_repeat_ngram=0, max_consecutive=0),
    "mild":   dict(repetition_penalty=1.08, no_repeat_ngram=0, max_consecutive=8),
    "medium": dict(repetition_penalty=1.15, no_repeat_ngram=8, max_consecutive=5),
    "strong": dict(repetition_penalty=1.25, no_repeat_ngram=5, max_consecutive=3),
}


def preset_kwargs(name: str, note_repeat: int = 0, note_window: int = 96) -> dict:
    kw = dict(REPETITION_PRESETS.get(name, REPETITION_PRESETS["off"]))
    kw["max_note_repeat"] = note_repeat
    kw["note_window"] = note_window
    return kw


@torch.no_grad()
def generate(
    model: LMM,
    tok: LMMTokenizer,
    prompt_ids: list[int],
    max_new_tokens: int = 512,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.95,
    guidance: float = 1.0,
    device: str = "cpu",
    stop_at_eos: bool = True,
    forbid_ids: list[int] | None = None,
    soft_prefix=None,
    repetition_penalty: float = 1.0,
    repetition_window: int = 256,
    no_repeat_ngram: int = 0,
    max_note_repeat: int = 0,
    note_window: int = 96,
    max_consecutive: int = 0,
) -> list[int]:
    model.eval()

    use_cfg = guidance != 1.0
    # The unconditional branch is the same prompt with every control token removed.
    uncond_ids = [t for t in prompt_ids if t not in set(tok.control_ids_all())]

    def _prep(ids):
        return torch.tensor([ids], dtype=torch.long, device=device)

    x_cond = _prep(prompt_ids)
    x_uncond = _prep(uncond_ids) if use_cfg else None

    out = list(prompt_ids)
    cache_c = cache_u = None
    step_c, step_u = x_cond, x_uncond

    # A user-trained style is a soft prefix (see lmm/style.py). It goes in on
    # the FIRST forward only — after that it lives in the KV cache like any
    # other position. The unconditional branch deliberately omits it, so
    # classifier-free guidance steers toward the style exactly as it does for
    # built-in tags.
    first = True

    # The soft prefix occupies real positions 0..k-1, so it counts against the
    # context window. Forget this and generation runs past the end of the RoPE
    # table, which surfaces as a shape error inside attention rather than
    # anything resembling "your sequence got too long".
    n_soft = 0 if soft_prefix is None else int(soft_prefix.shape[-2])

    pmap = build_pitch_map(tok) if max_note_repeat > 0 else {}
    n_prompt = len(prompt_ids)

    for _ in range(max_new_tokens):
        sp = soft_prefix if (first and soft_prefix is not None) else None
        logits_c, _, cache_c = model(step_c, kv_caches=cache_c, soft_prefix=sp)
        next_logits = logits_c[:, -1, :]

        if use_cfg:
            logits_u, _, cache_u = model(step_u, kv_caches=cache_u)
            next_logits = logits_u[:, -1, :] + guidance * (
                next_logits - logits_u[:, -1, :]
            )

        # Never emit padding, and never emit a control token mid-piece: they
        # belong only in the prefix, and a stray one corrupts the decode.
        next_logits[:, tok.pad_id] = float("-inf")
        for cid in tok.control_ids_all():
            next_logits[:, cid] = float("-inf")

        # Caller-supplied bans. The infill modes use this to forbid <TRACK> and
        # PROG tokens: the model is filling in the body of ONE track, and a
        # stray <TRACK> mid-generation silently splits the result into two
        # instruments — a bug that renders as "why is there a second bass part?"
        for fid in forbid_ids or ():
            next_logits[:, fid] = float("-inf")

        # --- repetition control -------------------------------------------
        # Applied only to what has been GENERATED, never to the user's prompt:
        # penalising their own uploaded music would push the continuation away
        # from the very material it is supposed to continue.
        gen_so_far = out[n_prompt:]

        _apply_repetition_penalty(next_logits, gen_so_far[-repetition_window:],
                                  repetition_penalty)

        banned = _banned_by_ngram(gen_so_far, no_repeat_ngram)
        banned |= _banned_by_note_budget(gen_so_far, pmap, note_window,
                                         max_note_repeat)
        if max_consecutive > 0 and len(gen_so_far) >= max_consecutive:
            tail = gen_so_far[-max_consecutive:]
            if len(set(tail)) == 1:
                banned.add(tail[0])

        if banned:
            idx = torch.tensor(sorted(banned), device=next_logits.device,
                               dtype=torch.long)
            next_logits[0, idx] = float("-inf")

        # Never paint ourselves into a corner: if every option was banned, drop
        # the constraints for this one step rather than emitting NaNs.
        if torch.isinf(next_logits).all():
            next_logits = logits_c[:, -1, :].clone()
            next_logits[:, tok.pad_id] = float("-inf")

        filtered = _filter_logits(next_logits, temperature, top_k, top_p)
        nxt = torch.multinomial(F.softmax(filtered, dim=-1), num_samples=1)
        tid = int(nxt.item())

        if stop_at_eos and tid == tok.eos_id:
            break

        out.append(tid)
        first = False
        step_c = nxt
        if use_cfg:
            step_u = nxt

        if len(out) + n_soft >= model.cfg.max_seq_len:
            break

    return out


@torch.no_grad()
def generate_and_save(model, tok, prompt_ids, path, **kwargs) -> list[int]:
    ids = generate(model, tok, prompt_ids, **kwargs)
    tok.ids_to_midi(ids, path)
    return ids

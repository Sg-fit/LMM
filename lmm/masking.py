"""masking.py — the heart of the repo.

One model does three jobs. Not because it has three heads or three checkpoints,
but because we train it on three *masking patterns* over the same sequence. If
you only read one file in this project, read this one.

    mode            what is hidden                 what the user gets
    ------------------------------------------------------------------------
    CONTINUE        the suffix                     "finish my piece"
    INFILL_TRACK    one whole instrument track     "write a bass line for this"
    INFILL_SPAN     a chunk in the middle          "regenerate these bars"

The trick that makes infilling work in a *decoder-only* model (no encoder, no
bidirectional attention) is reordering. Instead of asking the model to predict
a hole in place — which causal attention cannot do, because it cannot see to
the right — we move the hole to the end:

    original:   A A A [ B B B ] C C C
    rewritten:  A A A <FILL> C C C <SEP> B B B <EOS>
                └──── visible context ────┘ └─ predict ─┘

The model reads all the surviving context left-to-right, hits <SEP>, and then
generates the missing material. At inference we build the identical shape,
stop at <SEP>, and sample. Same weights, same forward pass, no special casing.
This is how MMM and similar systems do fill-in-the-middle, and it is the single
reason this project needs one model instead of three.

Every example also carries a `loss_mask`: we only compute loss on tokens the
model is actually supposed to produce. Training it to "predict" context it was
handed for free wastes capacity and blurs the objective.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from lmm.tokenizer import LMMTokenizer

# Sampled per training example. Tune in configs/train.yaml.
DEFAULT_MODE_WEIGHTS = {
    "CONTINUE": 0.55,
    "INFILL_TRACK": 0.30,
    "INFILL_SPAN": 0.15,
}


@dataclass
class Example:
    input_ids: list[int]
    loss_mask: list[bool]     # True where the model must predict this token
    mode: str


# --------------------------------------------------------------------------
# Sequence surgery helpers
# --------------------------------------------------------------------------


def split_prefix(ids: list[int], tok: LMMTokenizer) -> tuple[list[int], list[int]]:
    """Separate the control prefix (+BOS) from the musical body."""
    try:
        b = ids.index(tok.bos_id)
    except ValueError:
        return [], ids
    return ids[: b + 1], ids[b + 1 :]


def track_spans(body: list[int], tok: LMMTokenizer) -> list[tuple[int, int]]:
    """Locate each <TRACK>...</next TRACK> block as (start, end) into `body`."""
    starts = [i for i, t in enumerate(body) if t == tok.track_id]
    if not starts:
        return []
    ends = starts[1:] + [len(body)]
    # Drop a trailing EOS from the final block so it does not get masked away.
    spans = []
    for s, e in zip(starts, ends):
        while e > s and body[e - 1] == tok.eos_id:
            e -= 1
        spans.append((s, e))
    return spans


UNCOND_PROB = 0.15


def drop_controls(prefix: list[int], tok: LMMTokenizer, rng: random.Random,
                  p: float, uncond_prob: float = UNCOND_PROB) -> list[int]:
    """Randomly remove control tokens.

    Why this matters more than it looks: dropping controls during training does
    two jobs at once.

      1. The model still works when the user selects no tags at all.
      2. It gives us a genuine *unconditional* distribution, which is what
         classifier-free guidance needs at inference. Sampling once with tags
         and once without, then pushing the logits apart, turns weak tag
         adherence into strong tag adherence — for free, at sampling time.

    Skip this and your tag selector will feel like it does nothing.

    TWO mechanisms, and the second one is not optional
    --------------------------------------------------
    Per-token dropout alone is a trap. With three tag namespaces at p=0.12, the
    chance that ALL of them get dropped is 0.12^3 = 0.17% — so the model
    effectively never sees a fully tag-free prompt. Then:

      * "Create" with no chips selected is a state the model has seen in 1 of
        every 500 examples. The output is out-of-distribution garbage.
      * Classifier-free guidance is built on a genuine unconditional
        distribution. If that mode was never trained, the `uncond` branch is
        also garbage, and steering computes a difference between two kinds of
        noise.

    So a fixed share of examples drop EVERY control token together. That share
    is the real unconditional mode, and it has to be trained deliberately.
    """
    if rng.random() < uncond_prob:
        return [t for t in prefix if t == tok.bos_id]

    out = []
    for t in prefix:
        if t == tok.bos_id:
            out.append(t)
        elif rng.random() >= p:
            out.append(t)
    return out


FROM_START_PROB = 0.3


def crop_body(body: list[int], budget: int, rng: random.Random,
              from_start_prob: float = FROM_START_PROB) -> tuple[list[int], bool]:
    """Window a piece that is longer than the context. Returns (body, at_start).

    Random cropping means the model sees middles and endings, not just
    openings — without it, it is great at bar 1 and hopeless at bar 40.

    But *purely* random cropping has the opposite failure, and it is worse
    because it is invisible until you try to use the model. On a corpus of long
    pieces (MAESTRO performances are thousands of tokens) every single training
    example starts mid-phrase, so the model NEVER sees how a piece begins.
    Then you ask it to generate from a bare `<TRACK><PROG>` and it is in a state
    it has never encountered — the output is token soup that decodes to almost
    no notes. Short-corpus testing hides this completely, because short pieces
    are never cropped at all.

    So a fixed share of crops start at position 0. The `at_start` flag tells the
    caller this example is a genuine opening, which is what makes it safe to
    train cold-start generation on it.
    """
    if len(body) <= budget:
        return body, True
    if rng.random() < from_start_prob:
        return body[:budget], True

    # `max_start` can be 1 when a piece is exactly one token longer than the
    # budget, and randrange(1, 1) is an empty range. Treat that as an opening.
    max_start = len(body) - budget
    if max_start <= 1:
        return body[:budget], True
    start = rng.randrange(1, max_start + 1)
    return body[start : start + budget], False


# --------------------------------------------------------------------------
# The three modes
# --------------------------------------------------------------------------


COLD_START_PROB = 0.35


def _continue(prefix, body, tok, rng, max_len) -> Example:
    body, at_start = crop_body(body, max_len - len(prefix) - 1, rng)
    ids = prefix + body + [tok.eos_id]

    # Normally we hand the model some context before scoring it — predicting
    # bar 1 from nothing is a different and harder task than continuing.
    #
    # But "harder task" is exactly the task the Create button performs. If we
    # never score it, the model never learns to open a piece, and generation
    # from scratch produces garbage no matter how low the loss gets. So when the
    # crop is a genuine opening, a third of the time we score from token zero.
    #
    # `at_start` matters: doing this on a mid-piece crop would teach the model
    # that pieces begin mid-phrase, which is worse than not training it at all.
    if at_start and rng.random() < COLD_START_PROB:
        ctx = len(prefix)
    else:
        ctx = len(prefix) + max(1, int(len(body) * rng.uniform(0.1, 0.5)))

    mask = [i >= ctx for i in range(len(ids))]
    return Example(ids, mask, "CONTINUE")


def _infill_track(prefix, body, tok, rng, max_len) -> Example:
    spans = track_spans(body, tok)
    if len(spans) < 2:
        return _continue(prefix, body, tok, rng, max_len)

    # Prefer masking a track that is not the busiest one: regenerating the lead
    # from only accompaniment is a much harder problem than the reverse, and a
    # steady diet of it early in training destabilises the model.
    pick = rng.randrange(len(spans))
    s, e = spans[pick]

    target = body[s:e]
    if len(target) < 4:
        return _continue(prefix, body, tok, rng, max_len)

    # The first two tokens of a block are <TRACK> <PROG=x>. Keep them visible:
    # they are how the user says "write me a *bass* part" rather than "write me
    # something". The model must predict only the musical content after them.
    header, content = target[:2], target[2:]
    context = body[:s] + [tok.fill_id] + body[e:]

    budget = max_len - len(prefix) - len(header) - 2
    if len(context) + len(content) > budget:
        keep = max(16, budget - len(context) - 1)
        content = content[:keep]
        if len(context) > budget - len(content) - 1:
            context = context[: max(1, budget - len(content) - 1)]

    ids = prefix + context + header + [tok.sep_id] + content + [tok.eos_id]
    start = len(prefix) + len(context) + len(header) + 1
    mask = [i >= start for i in range(len(ids))]
    return Example(ids, mask, "INFILL_TRACK")


def _infill_span(prefix, body, tok, rng, max_len) -> Example:
    body, _ = crop_body(body, max_len - len(prefix) - 8, rng)
    if len(body) < 32:
        return _continue(prefix, body, tok, rng, max_len)

    span_len = rng.randint(8, max(9, len(body) // 4))
    s = rng.randrange(1, max(2, len(body) - span_len))
    e = s + span_len

    content = body[s:e]
    context = body[:s] + [tok.fill_id] + body[e:]

    ids = prefix + context + [tok.sep_id] + content + [tok.eos_id]
    start = len(prefix) + len(context) + 1
    mask = [i >= start for i in range(len(ids))]
    return Example(ids, mask, "INFILL_SPAN")


_BUILDERS = {
    "CONTINUE": _continue,
    "INFILL_TRACK": _infill_track,
    "INFILL_SPAN": _infill_span,
}


def build_example(
    ids: list[int],
    tok: LMMTokenizer,
    rng: random.Random,
    max_len: int = 1024,
    mode_weights: dict[str, float] | None = None,
    control_dropout: float = 0.15,
    mode: str | None = None,
) -> Example:
    """Turn one stored sequence into one training example."""
    weights = mode_weights or DEFAULT_MODE_WEIGHTS
    if mode is None:
        modes = list(weights)
        mode = rng.choices(modes, weights=[weights[m] for m in modes])[0]

    prefix, body = split_prefix(ids, tok)
    prefix = drop_controls(prefix, tok, rng, control_dropout)
    body = [t for t in body if t != tok.eos_id]

    if not body:
        return Example(prefix + [tok.eos_id], [False] * (len(prefix) + 1), "CONTINUE")

    ex = _BUILDERS[mode](prefix, body, tok, rng, max_len)
    ex.input_ids = ex.input_ids[:max_len]
    ex.loss_mask = ex.loss_mask[:max_len]
    return ex


# --------------------------------------------------------------------------
# Inference-time prompt construction
# --------------------------------------------------------------------------
# These build the *same shapes* the model saw in training. Any mismatch between
# training layout and inference layout shows up as mysteriously bad samples, so
# they live next to the training code on purpose.


def prompt_continue(tok: LMMTokenizer, tags: dict[str, str],
                    body_ids: list[int] | None = None,
                    start_family: str | None = None) -> list[int]:
    ids = tok.control_ids(tags) + [tok.bos_id]
    if body_ids:
        ids += [t for t in body_ids if t not in (tok.bos_id, tok.eos_id)]
    elif start_family:
        # Generating from scratch: hand the model the opening <TRACK> <PROG=x>
        # rather than hoping it emits them. An undertrained model that fumbles
        # the very first token produces an empty file, which looks like a crash
        # to a user even though nothing is broken.
        ids += [tok.track_id, tok.prog_id(start_family)]
    return ids


def prompt_add_track(tok: LMMTokenizer, tags: dict[str, str],
                     existing_body: list[int], family: str) -> list[int]:
    """"Here is my piece — now write me a <family> part.\""""
    body = [t for t in existing_body if t not in (tok.bos_id, tok.eos_id)]
    return (
        tok.control_ids(tags)
        + [tok.bos_id]
        + body
        + [tok.fill_id, tok.track_id, tok.prog_id(family), tok.sep_id]
    )


def fit_prompt(tok: LMMTokenizer, prompt: list[int], max_len: int,
               keep_tail: int = 0) -> list[int]:
    """Trim a prompt to the model's context window.

    A user can upload a five-minute arrangement that tokenizes to thousands of
    tokens. Feeding that straight in raises a tensor-shape error from inside the
    attention layer — accurate, and completely unhelpful to the person who just
    dragged in a MIDI file.

    We keep the control prefix (tags must survive), keep `keep_tail` tokens at
    the end (the structural instruction, e.g. `<FILL><TRACK><PROG><SEP>`), and
    drop from the *front* of the music. Keeping the most recent material is the
    right call for continuation: the model should hear where the piece got to,
    not where it started.
    """
    if len(prompt) <= max_len:
        return prompt

    head_end = prompt.index(tok.bos_id) + 1 if tok.bos_id in prompt else 0
    head = prompt[:head_end]
    tail = prompt[len(prompt) - keep_tail:] if keep_tail else []
    middle = prompt[head_end: len(prompt) - keep_tail] if keep_tail else prompt[head_end:]

    budget = max_len - len(head) - len(tail)
    if budget <= 0:
        return (head + tail)[:max_len]
    return head + middle[-budget:] + tail


def prompt_regenerate_span(tok: LMMTokenizer, tags: dict[str, str],
                           body_ids: list[int], start: int, end: int) -> list[int]:
    body = [t for t in body_ids if t not in (tok.bos_id, tok.eos_id)]
    context = body[:start] + [tok.fill_id] + body[end:]
    return tok.control_ids(tags) + [tok.bos_id] + context + [tok.sep_id]

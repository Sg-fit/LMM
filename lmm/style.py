"""User-trained styles — teach the model a new *word*, not a new skill.

The technique is textual inversion, borrowed from image models. The insight:
a model trained on a few hundred hours of music already knows how to produce an
enormous range of styles. What it lacks is a name for *yours*. So we do not
retrain the model at all — we freeze all 35M weights and learn a handful of
input vectors that steer it toward the user's uploads.

    style = k vectors of d_model floats     (default k=4, so 4 x 512 = 2048 numbers)

Why this is the right shape for this project:

  * **~2 KB per style.** A per-user LoRA is ~2 MB; a per-user fine-tune is 140 MB.
    At 2 KB you can keep thousands in a SQLite column and never think about it.
  * **One model serves everyone.** No per-request adapter loading, no swapping
    weights. The free-tier CPU deployment survives intact.
  * **Trains on CPU.** A few hundred steps over 5-30 short pieces. Minutes, not
    hours — because only 2048 numbers receive gradients.
  * **It composes.** A learned style is injected exactly where control tokens
    live, so classifier-free guidance steers toward it with no extra work.

What it cannot do: change *how* the model writes. If a user's style needs
rhythmic or harmonic behaviour outside what the base model ever learned, no
amount of prompt tuning will find it — that is what LoRA is for. See
`LORA_NOTES` at the bottom for how that slots in.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from lmm.masking import build_example
from lmm.model import LMM
from lmm.tokenizer import LMMTokenizer

DEFAULT_K = 4                # number of soft vectors per style
MIN_FILES = 3                # below this, you are fitting noise, not a style
RECOMMENDED_FILES = 8


@dataclass
class StyleVector:
    name: str
    vectors: np.ndarray           # (k, d_model) float32
    n_files: int = 0
    steps: int = 0
    final_loss: float = 0.0
    method: str = "embedding"     # "embedding" today, "lora" later
    meta: dict = field(default_factory=dict)

    def to_bytes(self) -> bytes:
        return self.vectors.astype(np.float32).tobytes()

    @staticmethod
    def from_bytes(name: str, blob: bytes, d_model: int, **kw) -> "StyleVector":
        arr = np.frombuffer(blob, dtype=np.float32).reshape(-1, d_model).copy()
        return StyleVector(name=name, vectors=arr, **kw)

    def tensor(self, device="cpu") -> torch.Tensor:
        return torch.from_numpy(self.vectors).to(device)


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------


def _encode_corpus(tok: LMMTokenizer, paths: list[Path],
                   max_tracks: int = 6) -> list[list[int]]:
    seqs = []
    for p in paths:
        try:
            ids = tok.encode_score(p, {}, max_tracks=max_tracks)
        except Exception:
            continue
        if len(ids) >= 48:
            seqs.append(ids)
    return seqs


def train_style(
    model: LMM,
    tok: LMMTokenizer,
    midi_paths: list[Path],
    name: str,
    k: int = DEFAULT_K,
    steps: int = 400,
    lr: float = 0.05,
    batch_size: int = 2,
    max_len: int | None = None,
    device: str = "cpu",
    seed: int = 0,
    progress=None,
) -> StyleVector:
    """Learn `k` steering vectors from the user's MIDI. Model weights are frozen.

    `lr` looks enormous next to a normal training rate, and should. We are
    optimising a handful of raw input vectors, not a deep stack — at 3e-4 this
    would need tens of thousands of steps to move anywhere. 0.05 with Adam
    converges in a few hundred.
    """
    if len(midi_paths) < MIN_FILES:
        raise ValueError(
            f"need at least {MIN_FILES} MIDI files to learn a style "
            f"(got {len(midi_paths)}). Around {RECOMMENDED_FILES} works better — "
            "with fewer, the vectors memorise one piece instead of finding what "
            "the pieces have in common."
        )

    seqs = _encode_corpus(tok, midi_paths)
    if len(seqs) < MIN_FILES:
        raise ValueError(
            f"only {len(seqs)} of {len(midi_paths)} files were readable and long "
            "enough. Check they are valid MIDI with at least a few bars of notes."
        )

    max_len = max_len or min(model.cfg.max_seq_len, 1024)
    rng = random.Random(seed)
    torch.manual_seed(seed)

    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)          # the whole point: nothing here trains

    # Initialise from real token embeddings rather than random noise. Starting
    # inside the distribution the model already expects converges markedly
    # faster and avoids the early steps where output is pure garbage.
    with torch.no_grad():
        emb = model.embed.weight
        idx = torch.randint(0, emb.size(0), (k,), device=emb.device)
        init = emb[idx].detach().clone().float()
        init += torch.randn_like(init) * 0.01

    soft = torch.nn.Parameter(init.to(device))
    opt = torch.optim.Adam([soft], lr=lr)

    losses: list[float] = []
    for step in range(steps):
        batch = []
        for _ in range(batch_size):
            ids = seqs[rng.randrange(len(seqs))]
            ex = build_example(ids, tok, rng, max_len=max_len,
                               mode_weights={"CONTINUE": 1.0},
                               control_dropout=1.0)   # strip built-in tags: the
            batch.append(ex)                          # style must carry the signal

        n = max(len(b.input_ids) for b in batch)
        x = torch.full((len(batch), n), tok.pad_id, dtype=torch.long)
        m = torch.zeros((len(batch), n), dtype=torch.bool)
        for i, b in enumerate(batch):
            x[i, : len(b.input_ids)] = torch.tensor(b.input_ids)
            m[i, : len(b.loss_mask)] = torch.tensor(b.loss_mask)

        _, loss, _ = model(x.to(device), targets=x.to(device),
                           loss_mask=m.to(device), soft_prefix=soft)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([soft], 1.0)
        opt.step()

        losses.append(float(loss.detach()))
        if progress and (step % 20 == 0 or step == steps - 1):
            recent = sum(losses[-20:]) / len(losses[-20:])
            progress(step + 1, steps, recent)

    for p in model.parameters():
        p.requires_grad_(True)           # leave the model as we found it

    tail = losses[-20:] or losses
    return StyleVector(
        name=name,
        vectors=soft.detach().cpu().numpy().astype(np.float32),
        n_files=len(seqs),
        steps=steps,
        final_loss=sum(tail) / len(tail),
        method="embedding",
        meta={"k": k, "lr": lr, "first_loss": losses[0] if losses else None},
    )


def evaluate_style(model: LMM, tok: LMMTokenizer, style: StyleVector,
                   midi_paths: list[Path], device: str = "cpu",
                   n_batches: int = 12, seed: int = 1234) -> dict:
    """Did it actually learn anything? Loss with the style vs without it.

    A style that does not lower held-out loss is not a style — it is 2 KB of
    noise. Report the delta to the user rather than letting them wonder why
    their chip does nothing.
    """
    seqs = _encode_corpus(tok, midi_paths)
    if not seqs:
        return {"with": None, "without": None, "improvement": None}

    rng = random.Random(seed)
    model.to(device).eval()
    sp = style.tensor(device)
    max_len = min(model.cfg.max_seq_len, 1024)

    totals = {"with": 0.0, "without": 0.0}
    with torch.no_grad():
        for _ in range(n_batches):
            ids = seqs[rng.randrange(len(seqs))]
            ex = build_example(ids, tok, rng, max_len=max_len,
                               mode_weights={"CONTINUE": 1.0}, control_dropout=1.0)
            x = torch.tensor([ex.input_ids], device=device)
            m = torch.tensor([ex.loss_mask], device=device)
            for key, prefix in (("with", sp), ("without", None)):
                _, loss, _ = model(x, targets=x, loss_mask=m, soft_prefix=prefix)
                totals[key] += float(loss)

    w, wo = totals["with"] / n_batches, totals["without"] / n_batches
    return {
        "with": w,
        "without": wo,
        # Positive means the style helps. Below ~0.02 is noise; 0.1+ is a style
        # the listener will actually hear.
        "improvement": wo - w,
    }


# --------------------------------------------------------------------------
LORA_NOTES = """
Adding LoRA later (the 'stronger' tier)
---------------------------------------
Everything user-facing already carries a `method` field, so LoRA slots in
without an API change. What it needs:

1. A `LoRALinear` wrapper around `qkv`, `proj`, `w_gate`, `w_up`, `w_down`:
       y = base(x) + (x @ A @ B) * (alpha / rank)
   with `base` frozen and only A, B trainable. Rank 8 on a 35M model is ~500K
   parameters, ~2 MB in fp32.

2. `train_style(..., method="lora")` — the same loop, optimising A/B instead of
   the soft prefix. Needs a GPU for reasonable wall-clock; that is why the
   notebook path exists.

3. Serving: unlike a soft prefix, an adapter must be *loaded into the model*.
   Either merge it and cache a per-style model (memory-hungry), or keep the
   LoRA layers resident and swap the small A/B tensors per request (cheap, but
   serialises requests for different styles).

Point 3 is the real cost, and the reason embeddings ship first: a soft prefix
is just extra input, so one model instance serves every user concurrently.
"""

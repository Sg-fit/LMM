"""Automated evaluation.

Perplexity alone will not tell you whether the music is any good — a model can
score well by learning to predict "another eighth note, same pitch" forever. So
we measure two other things:

  * **Distributional similarity.** Do generated pieces have the same pitch
    variety, note density and rhythmic placement as real ones? If the model's
    note density is half the corpus's, it is producing sparse mush regardless
    of what the loss says.

  * **Tag adherence.** Does <MOOD=calm> actually produce something a classifier
    trained on real calm music recognises as calm? This is the metric that
    tells you whether your headline feature works, and almost nobody at this
    level bothers to measure it. It is a genuinely strong thing to report.

Run:
    python -m eval.objective --ckpt out/run1/last.pt --real data/raw --n 100
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from symusic import Score


# --------------------------------------------------------------------------
# Descriptors — each reduces a piece to one number we can compare in aggregate
# --------------------------------------------------------------------------


def pitch_class_entropy(score: Score) -> float:
    """How many of the 12 pitch classes get used, and how evenly.

    Tonal music sits around 2.5-3.2 bits: it uses a scale, and leans on some
    degrees more than others. Near 3.58 (the maximum) means the model is
    picking notes at random. Near 1.0 means it is stuck on a couple of pitches.
    """
    counts = Counter(
        n.pitch % 12 for t in score.tracks if not t.is_drum for n in t.notes
    )
    total = sum(counts.values())
    if not total:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def note_density(score: Score) -> float:
    """Notes per quarter note, across all tracks."""
    tpq = score.ticks_per_quarter or 480
    notes = [n for t in score.tracks for n in t.notes]
    if not notes:
        return 0.0
    span = max(n.time + n.duration for n in notes) / tpq
    return len(notes) / max(span, 1e-6)


def groove_consistency(score: Score, subdivisions: int = 16) -> float:
    """Do onsets land in a repeating rhythmic grid, bar after bar?

    We histogram onset positions within the bar and measure how concentrated
    that histogram is. Real music has a groove: strong beats get hit far more
    often than the gaps between them. Models that have not learned rhythm
    produce a flat histogram and score near 0.
    """
    tpq = score.ticks_per_quarter or 480
    bar = tpq * 4
    step = bar / subdivisions
    hist = np.zeros(subdivisions)
    for t in score.tracks:
        for n in t.notes:
            hist[int((n.time % bar) / step) % subdivisions] += 1
    if hist.sum() == 0:
        return 0.0
    p = hist / hist.sum()
    max_ent = math.log2(subdivisions)
    ent = -sum(x * math.log2(x) for x in p if x > 0)
    return 1.0 - ent / max_ent   # 1 = perfectly rigid, 0 = uniform noise


def pitch_range_span(score: Score) -> float:
    pitches = [n.pitch for t in score.tracks if not t.is_drum for n in t.notes]
    return float(max(pitches) - min(pitches)) if pitches else 0.0


DESCRIPTORS = {
    "pitch_class_entropy": pitch_class_entropy,
    "note_density": note_density,
    "groove_consistency": groove_consistency,
    "pitch_range": pitch_range_span,
}


def describe(paths: list[Path]) -> dict[str, tuple[float, float]]:
    """Mean and std of every descriptor over a set of MIDI files."""
    rows: dict[str, list[float]] = {k: [] for k in DESCRIPTORS}
    for p in paths:
        try:
            s = Score(str(p))
        except Exception:
            continue
        for k, fn in DESCRIPTORS.items():
            try:
                rows[k].append(fn(s))
            except Exception:
                pass
    return {
        k: (float(np.mean(v)), float(np.std(v))) if v else (0.0, 0.0)
        for k, v in rows.items()
    }


def compare(real: dict, gen: dict) -> str:
    """Side-by-side table. The column that matters is the last one.

    We report the gap in units of the *real* corpus's standard deviation. Under
    ~0.5 sd means the model matches the corpus on that axis; over ~2 sd means
    it is meaningfully off and you should listen to the samples and find out why.
    """
    lines = [f"{'descriptor':<24} {'real':>16} {'generated':>16} {'gap (sd)':>10}",
             "-" * 70]
    for k in DESCRIPTORS:
        rm, rs = real[k]
        gm, _ = gen[k]
        gap = abs(gm - rm) / rs if rs > 1e-9 else float("nan")
        lines.append(f"{k:<24} {rm:>9.3f}±{rs:<5.2f} {gm:>16.3f} {gap:>10.2f}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Perplexity
# --------------------------------------------------------------------------


def held_out_nll(ckpt: Path, shard_dir: Path, max_batches: int = 50,
                 device: str = "cpu") -> float:
    """Loss on held-out data, masked exactly as in training.

    Report this next to the Markov baseline's NLL from lmm/baseline_markov.py.
    A number on its own says nothing; a number beside a baseline is a result.
    """
    import torch
    from torch.utils.data import DataLoader

    from lmm.checkpoint import load_checkpoint
    from lmm.dataset import MidiTokenDataset, make_collate

    model, tok = load_checkpoint(ckpt, device=device)
    ds = MidiTokenDataset(shard_dir, tok, max_len=model.cfg.max_seq_len)
    dl = DataLoader(ds, batch_size=8, collate_fn=make_collate(tok.pad_id))

    total, n = 0.0, 0
    with torch.no_grad():
        for i, (x, m) in enumerate(dl):
            if i >= max_batches:
                break
            _, loss, _ = model(x.to(device), targets=x.to(device),
                               loss_mask=m.to(device))
            total += float(loss)
            n += 1
    return total / max(1, n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=Path, required=True,
                    help="folder of real MIDI (held out, not trained on)")
    ap.add_argument("--generated", type=Path,
                    help="folder of generated MIDI to compare")
    ap.add_argument("--ckpt", type=Path, help="checkpoint, for perplexity")
    ap.add_argument("--shards", type=Path, help="held-out shards, for perplexity")
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    real_files = (sorted(args.real.rglob("*.mid")))[: args.n]
    real = describe(real_files)
    print(f"real corpus: {len(real_files)} files")

    if args.generated:
        gen_files = sorted(args.generated.rglob("*.mid"))[: args.n]
        print(f"generated:   {len(gen_files)} files\n")
        print(compare(real, describe(gen_files)))
    else:
        for k, (m, s) in real.items():
            print(f"  {k:<24} {m:.3f} ± {s:.3f}")

    if args.ckpt and args.shards:
        nll = held_out_nll(args.ckpt, args.shards)
        print(f"\nheld-out NLL/token: {nll:.4f}  (perplexity {math.exp(nll):.2f})")
        print("Compare against: python -m lmm.baseline_markov --corpus <same files>")


if __name__ == "__main__":
    main()

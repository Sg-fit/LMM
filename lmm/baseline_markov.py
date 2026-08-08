"""An order-N Markov chain over note events.

Do not skip this file because it is "not deep learning". It earns its place
three times over:

  1. It proves the whole pipeline — parse, tokenize, generate, render, play —
     in an afternoon, so plumbing bugs surface in week 1 rather than week 6.
  2. It gives you a working demo immediately, which de-risks your deadline.
  3. It is your evaluation baseline. "My Transformer reached 2.1 perplexity"
     means nothing on its own. "My Transformer reached 2.1 against a Markov
     baseline's 3.4, and listeners preferred it 4:1" is a result.

It works directly on (pitch, duration) note events rather than on our token
layout, because the point is to be trivially understandable.

Usage:
    python -m lmm.baseline_markov --corpus data/raw_demo --out out/markov.mid
"""

from __future__ import annotations

import argparse
import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path

from symusic import Note, Score, Tempo, Track

Event = tuple[int, int]  # (pitch, duration in ticks)


class MarkovMelody:
    def __init__(self, order: int = 3):
        self.order = order
        self.table: dict[tuple[Event, ...], Counter] = defaultdict(Counter)
        self.starts: Counter = Counter()
        self.tpq = 480

    # -- training ----------------------------------------------------------

    def _events(self, track: Track, tpq: int) -> list[Event]:
        notes = sorted(track.notes, key=lambda n: (n.time, n.pitch))
        scale = 480 / tpq
        out = []
        for n in notes:
            dur = max(30, int(round(n.duration * scale / 30) * 30))  # snap to 32nds
            out.append((int(n.pitch), dur))
        return out

    def fit(self, midi_paths: list[Path]) -> "MarkovMelody":
        for path in midi_paths:
            try:
                score = Score(str(path))
            except Exception:
                continue
            for track in score.tracks:
                if track.is_drum or len(track.notes) < self.order + 2:
                    continue
                events = self._events(track, score.ticks_per_quarter)
                if len(events) <= self.order:
                    continue
                self.starts[tuple(events[: self.order])] += 1
                for i in range(len(events) - self.order):
                    ctx = tuple(events[i : i + self.order])
                    self.table[ctx][events[i + self.order]] += 1
        return self

    # -- generation --------------------------------------------------------

    def generate(self, n_events: int = 128, rng: random.Random | None = None,
                 temperature: float = 1.0) -> list[Event]:
        rng = rng or random.Random()
        if not self.starts:
            raise RuntimeError("model is empty — call fit() first")

        ctx = list(rng.choices(list(self.starts), weights=list(self.starts.values()))[0])
        out = list(ctx)

        for _ in range(n_events - self.order):
            counts = self.table.get(tuple(out[-self.order :]))
            if not counts:
                # Dead end: back off to a random known context rather than stop.
                # Real Markov models hit unseen states constantly.
                ctx = rng.choices(list(self.starts), weights=list(self.starts.values()))[0]
                out.extend(ctx)
                continue
            items = list(counts)
            weights = [c ** (1.0 / max(temperature, 1e-3)) for c in counts.values()]
            out.append(rng.choices(items, weights=weights)[0])

        return out[:n_events]

    # -- rendering ---------------------------------------------------------

    def to_midi(self, events: list[Event], path: Path, tempo: int = 100,
                program: int = 0) -> None:
        score = Score(self.tpq)
        score.tempos = [Tempo(time=0, qpm=tempo)]
        track = Track(name="markov", program=program, is_drum=False)
        t = 0
        notes = []
        for pitch, dur in events:
            notes.append(Note(time=t, duration=dur, pitch=pitch, velocity=80))
            t += dur
        track.notes = notes
        score.tracks = [track]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        score.dump_midi(str(path))

    # -- persistence -------------------------------------------------------

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"order": self.order, "table": dict(self.table),
                         "starts": self.starts}, f)

    @classmethod
    def load(cls, path: Path) -> "MarkovMelody":
        with open(path, "rb") as f:
            d = pickle.load(f)
        m = cls(d["order"])
        m.table = defaultdict(Counter, d["table"])
        m.starts = d["starts"]
        return m

    # -- evaluation --------------------------------------------------------

    def nll(self, midi_paths: list[Path]) -> float:
        """Average negative log-likelihood per event on held-out files.

        This is the number you compare against the Transformer's. Use the same
        held-out files for both or the comparison is meaningless.
        """
        import math

        total, n = 0.0, 0
        vocab_guess = max(1, sum(len(c) for c in self.table.values()))
        for path in midi_paths:
            try:
                score = Score(str(path))
            except Exception:
                continue
            for track in score.tracks:
                if track.is_drum:
                    continue
                events = self._events(track, score.ticks_per_quarter)
                for i in range(len(events) - self.order):
                    ctx = tuple(events[i : i + self.order])
                    nxt = events[i + self.order]
                    counts = self.table.get(ctx)
                    if counts and nxt in counts:
                        p = counts[nxt] / sum(counts.values())
                    else:
                        p = 1.0 / vocab_guess  # crude smoothing for unseen states
                    total += -math.log(p)
                    n += 1
        return total / max(1, n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("out/markov.mid"))
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--events", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = sorted(args.corpus.rglob("*.mid")) + sorted(args.corpus.rglob("*.midi"))
    if not files:
        raise SystemExit(f"no MIDI files under {args.corpus}")

    split = max(1, int(len(files) * 0.9))
    train_files, val_files = files[:split], files[split:] or files[:1]

    model = MarkovMelody(args.order).fit(train_files)
    print(f"trained on {len(train_files)} files, {len(model.table)} contexts")
    print(f"held-out NLL/event: {model.nll(val_files):.3f}")

    events = model.generate(args.events, random.Random(args.seed), args.temperature)
    model.to_midi(events, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

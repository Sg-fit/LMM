"""Generate a small synthetic multi-track MIDI corpus.

Purpose: let you exercise the entire pipeline (tokenize -> mask -> train -> sample
-> render) on day one, before you have downloaded a single real dataset. Nothing
here is musically interesting; it exists so that bugs in the plumbing surface
immediately instead of three weeks from now.

Usage:
    python scripts/make_demo_midi.py --out data/raw_demo --n 200
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from symusic import Note, Score, Tempo, Track

# Scale degrees (semitone offsets from the root) for a few modes.
SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "pentatonic": [0, 2, 4, 7, 9],
}

# (name, General MIDI program, is_drum)
ENSEMBLE = [
    ("piano", 0, False),
    ("bass", 33, False),
    ("strings", 48, False),
    ("drums", 0, True),
]

TPQ = 480  # ticks per quarter note


def _make_track(
    name: str,
    program: int,
    is_drum: bool,
    scale: list[int],
    root: int,
    n_bars: int,
    rng: random.Random,
) -> Track:
    """Build one instrument track of `n_bars` bars of 4/4."""
    track = Track(name=name, program=program, is_drum=is_drum)
    notes = []

    for bar in range(n_bars):
        bar_start = bar * 4 * TPQ

        if is_drum:
            # Kick on 1 and 3, snare on 2 and 4, closed hat on every eighth.
            for beat in range(4):
                t = bar_start + beat * TPQ
                pitch = 36 if beat % 2 == 0 else 38
                notes.append(Note(time=t, duration=TPQ // 4, pitch=pitch, velocity=90))
                notes.append(
                    Note(time=t + TPQ // 2, duration=TPQ // 4, pitch=42, velocity=60)
                )
            continue

        if name == "bass":
            # Root note on beats 1 and 3, one octave down.
            for beat in (0, 2):
                notes.append(
                    Note(
                        time=bar_start + beat * TPQ,
                        duration=TPQ * 2,
                        pitch=root - 12 + scale[0],
                        velocity=85,
                    )
                )
            continue

        # Melodic tracks: a random walk over the scale in eighth notes.
        degree = rng.randrange(len(scale))
        for step in range(8):
            degree = max(0, min(len(scale) - 1, degree + rng.choice([-1, 0, 1])))
            octave = 12 if name == "piano" else 0
            notes.append(
                Note(
                    time=bar_start + step * (TPQ // 2),
                    duration=TPQ // 2,
                    pitch=root + octave + scale[degree],
                    velocity=rng.randint(70, 100),
                )
            )

    track.notes = notes
    return track


def make_score(rng: random.Random, n_bars: int = 16) -> tuple[Score, dict[str, str]]:
    """Return a synthetic Score plus the tags that describe it."""
    scale_name = rng.choice(list(SCALES))
    scale = SCALES[scale_name]
    root = rng.choice([60, 62, 64, 65, 67])
    tempo = rng.choice([70, 90, 110, 130])

    score = Score(TPQ)
    score.tempos = [Tempo(time=0, qpm=tempo)]
    score.tracks = [
        _make_track(name, prog, drum, scale, root, n_bars, rng)
        for name, prog, drum in ENSEMBLE
    ]

    # Tags are derived from the generative parameters, so a model that learns
    # them is learning something real rather than memorising noise.
    tags = {
        "genre": "jazz" if scale_name == "dorian" else "pop",
        "mood": "calm" if tempo <= 90 else "energetic",
        "composer": f"synth_{scale_name}",
    }
    return score, tags


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/raw_demo"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--bars", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    rows = []
    for i in range(args.n):
        score, tags = make_score(rng, args.bars)
        path = args.out / f"demo_{i:04d}.mid"
        score.dump_midi(str(path))
        rows.append((path.name, tags))

    # A tags sidecar in exactly the format data/tags.py expects for real corpora.
    import json

    meta = {name: tags for name, tags in rows}
    (args.out / "tags.json").write_text(json.dumps(meta, indent=2))

    print(f"wrote {len(rows)} MIDI files + tags.json to {args.out}")


if __name__ == "__main__":
    main()

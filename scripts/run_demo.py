"""One command that exercises the entire project, start to finish.

    python scripts/run_demo.py

Run this first, before you download a single real dataset. It builds a
synthetic corpus, trains a tiny model on your CPU for ~2 minutes, and generates
one example of each of the three modes. The music will be bad — that is fine
and expected. What you are checking is that every stage connects to the next.

If this passes, every later problem is a data or model-quality problem, not a
plumbing problem. That distinction will save you days.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STEPS = [
    ("Generate synthetic MIDI",
     [sys.executable, "scripts/make_demo_midi.py", "--out", "data/raw_demo", "--n", "120"]),
    ("Build corpus (filter, BPE, tokenize, shard)",
     [sys.executable, "-m", "data.build_corpus", "--raw", "data/raw_demo",
      "--out", "data/processed_demo", "--bpe-vocab", "800", "--min-tag-count", "3"]),
    ("Train tiny model (CPU)",
     [sys.executable, "-m", "lmm.train", "--config", "configs/train_demo.yaml"]),
    ("Markov baseline",
     [sys.executable, "-m", "lmm.baseline_markov", "--corpus", "data/raw_demo",
      "--out", "out/demo/markov.mid"]),
    ("Generate: from scratch, tag-steered",
     [sys.executable, "scripts/generate.py", "--ckpt", "out/demo/last.pt",
      "--mode", "new", "--tags", "genre=jazz,mood=calm", "--guidance", "2.0",
      "--max-new", "250", "--out", "out/demo/new.mid"]),
    ("Generate: continue an unfinished piece",
     [sys.executable, "scripts/generate.py", "--ckpt", "out/demo/last.pt",
      "--mode", "continue", "--input", "data/raw_demo/demo_0000.mid",
      "--max-new", "200", "--out", "out/demo/continued.mid"]),
    ("Generate: add a bass part",
     [sys.executable, "scripts/generate.py", "--ckpt", "out/demo/last.pt",
      "--mode", "add-track", "--input", "data/raw_demo/demo_0001.mid",
      "--family", "bass", "--max-new", "200", "--out", "out/demo/with_bass.mid"]),
]


def main() -> None:
    t0 = time.time()
    for i, (name, cmd) in enumerate(STEPS, 1):
        print(f"\n{'='*70}\n[{i}/{len(STEPS)}] {name}\n{'='*70}")
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode != 0:
            print(f"\nFAILED at step {i}: {name}")
            sys.exit(r.returncode)

    print(f"\n{'='*70}")
    print(f"All {len(STEPS)} steps passed in {time.time()-t0:.0f}s.")
    print("MIDI files are in out/demo/ — open them in any DAW or MuseScore.")
    print("The music is meaningless; the pipeline is what you just verified.")


if __name__ == "__main__":
    main()

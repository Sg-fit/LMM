"""Corpus builder: raw MIDI folder -> tokenizer + tokenized shards.

Pipeline:

    raw *.mid  ->  dedupe  ->  filter  ->  attach tags  ->  train BPE
                                                              |
                                                              v
                                                      tokenize -> shards

Run:
    python -m data.build_corpus --raw data/raw_demo --out data/processed_demo

The tags sidecar is optional. Without it you still get a working model; you
just lose tag steering. `data/tags.py` documents how to produce one for the
real datasets (Lakh + Last.fm, GiantMIDI composer labels).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from data.filter import midi_is_usable
from lmm.dataset import save_shard
from lmm.tokenizer import LMMTokenizer, TagVocab


def dedupe(paths: list[Path]) -> list[Path]:
    """Drop byte-identical duplicates.

    Every scraped MIDI corpus is full of them, and duplicates silently reweight
    your training distribution toward whatever happened to be mirrored most.
    """
    seen: set[str] = set()
    out = []
    for p in paths:
        try:
            h = hashlib.md5(p.read_bytes()).hexdigest()
        except OSError:
            continue
        if h not in seen:
            seen.add(h)
            out.append(p)
    return out


def load_tags(raw_dir: Path) -> dict[str, dict[str, str]]:
    f = raw_dir / "tags.json"
    if not f.exists():
        return {}
    return json.loads(f.read_text())


def build_tag_vocab(tags: dict[str, dict[str, str]], min_count: int = 5) -> TagVocab:
    """Keep only tag values that appear often enough to be learnable.

    A `composer` value seen twice cannot teach the model anything, but it does
    take a vocabulary slot and add a token the UI will offer and the model will
    ignore. Threshold it.
    """
    counts: dict[str, defaultdict] = {}
    for entry in tags.values():
        for ns, val in entry.items():
            counts.setdefault(ns, defaultdict(int))[val] += 1

    namespaces = {
        ns: sorted(v for v, c in vals.items() if c >= min_count)
        for ns, vals in counts.items()
    }
    return TagVocab({ns: vals for ns, vals in namespaces.items() if vals})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bpe-vocab", type=int, default=2000)
    ap.add_argument("--bpe-train-files", type=int, default=1000)
    ap.add_argument("--shard-size", type=int, default=5000)
    ap.add_argument("--max-tracks", type=int, default=6)
    ap.add_argument("--min-tag-count", type=int, default=5)
    ap.add_argument("--no-bpe", action="store_true")
    ap.add_argument("--profile", default="general", choices=["general", "performance"],
                    help="'performance' for human-played corpora (MAESTRO, GiantMIDI): "
                         "finer timing, more velocity levels, sustain pedal kept")
    args = ap.parse_args()

    raw_files = sorted(args.raw.rglob("*.mid")) + sorted(args.raw.rglob("*.midi"))
    print(f"found {len(raw_files)} MIDI files")

    raw_files = dedupe(raw_files)
    print(f"after dedupe: {len(raw_files)}")

    usable = [p for p in raw_files if midi_is_usable(p)]
    print(f"after filter: {len(usable)}")
    if not usable:
        raise SystemExit("nothing usable — loosen data/filter.py thresholds")

    tags = load_tags(args.raw)
    tag_vocab = build_tag_vocab(tags, args.min_tag_count)
    print(f"tag namespaces: { {k: len(v) for k, v in tag_vocab.namespaces.items()} }")

    tok_dir = args.out / "tokenizer"
    tok = LMMTokenizer.build(
        tag_vocab,
        bpe_vocab_size=None if args.no_bpe else args.bpe_vocab,
        train_files=None if args.no_bpe else usable[: args.bpe_train_files],
        profile=args.profile,
    )
    tok.save(tok_dir)
    print(f"tokenizer[{args.profile}]: base={tok.base_size} "
          f"total={tok.vocab_size} -> {tok_dir}")

    shard_dir = args.out / "shards"
    buffer: list[list[int]] = []
    shard_i, n_seq, n_tokens, n_fail = 0, 0, 0, 0

    for i, path in enumerate(usable):
        try:
            ids = tok.encode_score(path, tags.get(path.name, {}),
                                   max_tracks=args.max_tracks)
        except Exception:
            n_fail += 1
            continue
        if len(ids) < 32:
            continue
        buffer.append(ids)
        n_seq += 1
        n_tokens += len(ids)

        if len(buffer) >= args.shard_size:
            save_shard(buffer, shard_dir / f"shard_{shard_i:04d}.npz")
            buffer, shard_i = [], shard_i + 1

        if (i + 1) % 500 == 0:
            print(f"  tokenized {i+1}/{len(usable)}")

    if buffer:
        save_shard(buffer, shard_dir / f"shard_{shard_i:04d}.npz")

    print(f"\n{n_seq} sequences, {n_tokens:,} tokens "
          f"({n_tokens / max(1, n_seq):.0f} avg), {n_fail} failed")
    print(f"shards -> {shard_dir}")


if __name__ == "__main__":
    main()

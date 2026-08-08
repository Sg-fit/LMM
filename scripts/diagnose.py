"""Why did generation produce no notes? Answer it with evidence, not guesses.

    python scripts/diagnose.py --ckpt out/run1/last.pt --shards data/processed/shards

"Generated 1200 tokens, decoded 0 notes" has three possible causes, and they
need completely different fixes:

  A. the CORPUS is broken   — stored sequences do not decode either
  B. the MODEL is broken    — it emits tokens that are not valid REMI grammar
  C. the DECODER is broken  — valid tokens, but our layout handling drops them

This script separates them by decoding a real training sequence, then dumping
what the model actually emits as human-readable token names. Whichever stage
produces no notes is the broken one.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from miditok import TokSequence

from lmm.checkpoint import load_checkpoint
from lmm.masking import prompt_continue
from lmm.sample import generate


def token_names(tok, ids: list[int]) -> list[str]:
    """Model-space ids -> readable names, undoing BPE and labelling our extras."""
    out: list[str] = []
    run: list[int] = []

    def flush():
        if not run:
            return
        seq = TokSequence(ids=list(run), are_ids_encoded=tok.base.is_trained)
        try:
            tok.base.decode_token_ids(seq)
            out.extend(str(t) for t in tok.base._ids_to_tokens(seq.ids))
        except Exception:
            out.extend(f"?{i}" for i in run)
        run.clear()

    for i in ids:
        if tok.is_extra(i):
            flush()
            out.append(f"<{tok.id_to_extra.get(i, i)}>")
        else:
            run.append(i)
    flush()
    return out


def summarise(names: list[str]) -> Counter:
    c = Counter()
    for n in names:
        c[n.split("_")[0] if "_" in n else n] += 1
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--shards", type=Path, help="to verify the corpus itself")
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model, tok = load_checkpoint(args.ckpt, args.tokenizer_dir, args.device)
    print(f"model      : {model.num_params():,} params, ctx {model.cfg.max_seq_len}")
    print(f"tokenizer  : base {tok.base_size}, total {tok.vocab_size}, "
          f"BPE {'yes' if tok.base.is_trained else 'no'}")
    print(f"tags       : { {k: len(v) for k, v in tok.tag_vocab.namespaces.items()} }")

    # ---- A: does the CORPUS decode? --------------------------------------
    if args.shards:
        shard = sorted(Path(args.shards).glob("*.npz"))
        if not shard:
            print(f"\n[A] CORPUS: no shards in {args.shards}")
        else:
            d = np.load(shard[0])
            toks, offs = d["tokens"], d["offsets"]
            real = toks[offs[0]:offs[1]].tolist()
            score = tok.decode_ids(real)
            n = sum(len(t.notes) for t in score.tracks)
            print(f"\n[A] CORPUS: first stored sequence is {len(real)} tokens "
                  f"-> {n} notes, tracks {[(t.name, len(t.notes)) for t in score.tracks]}")
            if n == 0:
                print("    ^^ THE CORPUS ITSELF DOES NOT DECODE. Rebuild it; the")
                print("       model is fine and is faithfully learning garbage.")
                return
            print("    corpus is healthy — so the tokenizer and decoder both work.")
            print("    first 20 stored tokens:", token_names(tok, real[:24]))

    # ---- B: what does the MODEL emit? ------------------------------------
    prompt = prompt_continue(tok, {}, start_family="piano")
    out = generate(model, tok, prompt, max_new_tokens=args.max_new,
                   temperature=args.temperature, top_p=args.top_p,
                   guidance=1.0, device=args.device)
    gen = out[len(prompt):]

    score = tok.decode_ids(out)
    n_notes = sum(len(t.notes) for t in score.tracks)
    print(f"\n[B] MODEL: generated {len(gen)} tokens -> {n_notes} notes")

    names = token_names(tok, gen)
    print(f"    first 40 tokens: {names[:40]}")

    hist = summarise(names)
    print("\n    token-type histogram (what the model is actually producing):")
    for k, v in hist.most_common(12):
        print(f"      {k:<16} {v:>5}  {100*v/max(1,len(names)):5.1f}%")

    # ---- verdict ---------------------------------------------------------
    print("\n--- verdict ---")
    pitch = hist.get("Pitch", 0) + hist.get("PitchDrum", 0)
    if n_notes > 0:
        print("Generation works. If it sounds bad, that is training time, not a bug.")
    elif pitch == 0:
        print("The model emits NO Pitch tokens at all — it has not learned the")
        print("note grammar yet. Almost always: not enough training steps.")
    elif hist.get("Velocity", 0) < pitch * 0.5 or hist.get("Duration", 0) < pitch * 0.5:
        print("Pitch tokens appear, but Velocity/Duration do not follow them.")
        print("REMI needs Pitch->Velocity->Duration in order; miditok silently")
        print("drops incomplete notes. The model has not learned the grammar —")
        print("more steps, or check sampling is not filtering too aggressively")
        print("(try --top-p 1.0 --temperature 1.0).")
    elif hist.get("Bar", 0) == 0 and hist.get("Position", 0) == 0:
        print("No Bar/Position tokens — nothing has a time to be placed at, so")
        print("every note is dropped. The model never learned to open a piece.")
    else:
        print("Tokens look structurally plausible but still decode to nothing.")
        print("Send this whole output to Claude — this is a decoder-layout bug.")


if __name__ == "__main__":
    main()

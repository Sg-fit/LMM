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

    # ---- A2: do the CHECKPOINT and the TOKENIZER agree? ------------------
    # Vocabulary *size* matching proves nothing — two tokenizers built with the
    # same settings but different BPE runs have identical sizes and completely
    # different id->token maps. Then every generated id decodes to the wrong
    # token and the output looks like structured nonsense.
    #
    # Teacher-forcing separates this cleanly. Feed a real stored sequence and
    # compute the loss: if it lands near the training loss, the two agree. If it
    # is near ln(vocab), the model is being read through the wrong dictionary.
    if args.shards:
        import math

        import torch

        x = torch.tensor([real[: min(len(real), model.cfg.max_seq_len)]],
                         dtype=torch.long, device=args.device)
        m = torch.ones_like(x, dtype=torch.bool)
        with torch.no_grad():
            _, loss, _ = model(x, targets=x, loss_mask=m)
        loss = float(loss)
        chance = math.log(tok.vocab_size)
        print(f"\n[A2] ALIGNMENT: teacher-forced loss on real corpus data = {loss:.3f}"
              f"   (random guessing would be {chance:.2f})")
        if loss > chance * 0.75:
            print("     ^^ MISMATCH. This checkpoint was NOT trained with this")
            print("        tokenizer. Same vocab size, different id mapping —")
            print("        rebuild the corpus and retrain, or restore the")
            print("        tokenizer directory that was saved with this run.")
            return
        print("     checkpoint and tokenizer agree — the model really has learned"
              " this data.")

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

    # ---- C: does a REAL tag rescue it? -----------------------------------
    # A tag-free prompt can be deeply out-of-distribution: with per-token
    # control dropout only, "all tags absent" is a state the model has barely
    # ever seen. If tagged generation works and untagged does not, that is the
    # cause — not the grammar.
    tagged_notes = None
    ns = tok.tag_vocab.namespaces
    if ns:
        first_ns = sorted(ns)[0]
        tag = {first_ns: ns[first_ns][0]}
        p2 = prompt_continue(tok, tag, start_family="piano")
        o2 = generate(model, tok, p2, max_new_tokens=args.max_new,
                      temperature=args.temperature, top_p=args.top_p,
                      guidance=1.0, device=args.device)
        s2 = tok.decode_ids(o2)
        tagged_notes = sum(len(t.notes) for t in s2.tracks)
        print(f"\n[C] WITH A REAL TAG {tag}: {len(o2)-len(p2)} tokens "
              f"-> {tagged_notes} notes")

    # ---- D: what repetition is NORMAL for this corpus? -------------------
    # A hard "one pitch may sound at most N times" limit only helps if N is
    # above what real music does. Pick it from the data, not from a guess:
    # too low and you outlaw trills, pedal points and ostinatos — the very
    # things that make piano music sound like piano music.
    if args.shards:
        from collections import Counter as _C

        from lmm.sample import build_pitch_map

        pmap = build_pitch_map(tok)
        W = 96
        peaks = []
        d2 = np.load(shard[0])
        t2, o2 = d2["tokens"], d2["offsets"]
        for i in range(min(60, len(o2) - 1)):
            seq = t2[o2[i]:o2[i + 1]].tolist()
            for st in range(0, max(1, len(seq) - W), W // 2):
                cnt = _C()
                for tid in seq[st:st + W]:
                    for pit in pmap.get(tid, ()):
                        cnt[pit] += 1
                if cnt:
                    peaks.append(max(cnt.values()))
        if peaks:
            a = np.array(peaks)
            p50, p95, p99 = (int(np.percentile(a, q)) for q in (50, 95, 99))
            suggested = max(4, p95 + 2)
            print(f"\n[D] REPETITION in your real corpus (per {W}-token window):")
            print(f"    one pitch sounds  median {p50}  p95 {p95}  p99 {p99}  "
                  f"max {int(a.max())} times")
            print(f"    -> suggested:  --max-note-repeat {suggested} "
                  f"--note-window {W}")
            print("    That sits just above normal writing, so it only bites when")
            print("    the model is genuinely stuck in a loop.")

    # ---- verdict ---------------------------------------------------------
    print("\n--- verdict ---")
    pitch = hist.get("Pitch", 0)
    drum = hist.get("PitchDrum", 0)

    if n_notes > 0:
        print("Generation works. If it sounds bad, that is training time, not a bug.")
    elif tagged_notes:
        print("Untagged generation fails but TAGGED generation works.")
        print("Cause: the fully-unconditional state was never really trained.")
        print("Fix: the updated masking.py drops ALL control tokens on 15% of")
        print("examples. Resume training and it corrects within a few thousand")
        print("steps. Meanwhile, always pass a real --tags value.")
    elif drum > pitch and drum > 0.2 * len(names):
        print("The model is emitting PitchDrum tokens on a corpus that has no")
        print("drums. That is not an unlearned grammar — it means the sampled")
        print("ids are being read against the wrong part of the vocabulary.")
        print("Check the [A2] alignment number above.")
    elif pitch == 0:
        print("No Pitch tokens at all — the note grammar is not learned yet.")
        print("Usually just not enough training steps.")
    elif hist.get("Velocity", 0) < pitch * 0.5 or hist.get("Duration", 0) < pitch * 0.5:
        print("Pitch appears but Velocity/Duration do not follow. REMI needs")
        print("Pitch->Velocity->Duration in order; miditok silently drops")
        print("incomplete notes. More steps, or try --top-p 1.0.")
    else:
        print("Tokens look plausible but decode to nothing. Send this whole")
        print("output to Claude — that would be a decoder-layout bug.")


if __name__ == "__main__":
    main()

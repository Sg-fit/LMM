"""Command-line generation — the three user-facing jobs, one flag apart.

    # write something from scratch, steered by tags
    python scripts/generate.py --ckpt out/run1/last.pt --mode new \
        --tags genre=jazz,mood=calm --guidance 2.0 --out out/new.mid

    # finish an unfinished piece
    python scripts/generate.py --ckpt out/run1/last.pt --mode continue \
        --input my_sketch.mid --out out/finished.mid

    # write a bass part for a finished piece
    python scripts/generate.py --ckpt out/run1/last.pt --mode add-track \
        --input my_song.mid --family bass --out out/with_bass.mid

Note that all three call the same `generate()` on the same weights. The only
difference is the shape of the prompt, built by masking.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere

from lmm.checkpoint import load_checkpoint
from lmm.masking import prompt_add_track, prompt_continue, split_prefix
from lmm.sample import generate, preset_kwargs
from lmm.tokenizer import FAMILIES


def parse_tags(s: str | None) -> dict[str, str]:
    if not s:
        return {}
    out = {}
    for part in s.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--mode", choices=["new", "continue", "add-track"], default="new")
    ap.add_argument("--input", type=Path, help="seed MIDI for continue / add-track")
    ap.add_argument("--family", default="piano", choices=list(FAMILIES),
                    help="instrument to write (add-track), or to open with (new)")
    ap.add_argument("--tags", default="", help='e.g. "genre=jazz,mood=calm"')
    ap.add_argument("--out", type=Path, default=Path("out/sample.mid"))
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.9,
                    help="below 1.0 tightens note choice; 1.0+ sounds searching")
    ap.add_argument("--top-p", type=float, default=0.92,
                    help="trims the improbable tail that produces wrong-key notes")
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--guidance", type=float, default=1.0,
                    help="classifier-free guidance; 1.0 = off, try 1.5-3.0")
    ap.add_argument("--repetition", default="mild",
                    choices=["off", "mild", "medium", "strong"],
                    help="how hard to push back on looping")
    ap.add_argument("--max-note-repeat", type=int, default=0,
                    help="max times ONE pitch may sound per window; 0 = off. "
                         "This is the control that actually works on music — "
                         "run scripts/diagnose.py to get a value suited to "
                         "your corpus")
    ap.add_argument("--note-window", type=int, default=96)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model, tok = load_checkpoint(args.ckpt, args.tokenizer_dir, args.device)
    tags = parse_tags(args.tags)

    if args.mode == "new":
        prompt = prompt_continue(tok, tags, start_family=args.family)
    else:
        if not args.input:
            raise SystemExit(f"--mode {args.mode} needs --input")
        seed_ids = tok.encode_score(args.input, tags)
        _, body = split_prefix(seed_ids, tok)
        if args.mode == "continue":
            prompt = prompt_continue(tok, tags, body)
        else:
            prompt = prompt_add_track(tok, tags, body, args.family)

    ids = generate(
        model, tok, prompt,
        max_new_tokens=args.max_new,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        guidance=args.guidance,
        device=args.device,
        **preset_kwargs(args.repetition, args.max_note_repeat, args.note_window),
    )

    if args.mode == "add-track":
        # The model produced only the new track's body. Splice it back onto the
        # original piece so the output is the *whole* arrangement, not a stem.
        new_body = ids[len(prompt):]
        _, orig_body = split_prefix(tok.encode_score(args.input, tags), tok)
        orig_body = [t for t in orig_body if t != tok.eos_id]
        ids = (tok.control_ids(tags) + [tok.bos_id] + orig_body
               + [tok.track_id, tok.prog_id(args.family)] + new_body + [tok.eos_id])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tok.ids_to_midi(ids, args.out)

    score = tok.decode_ids(ids)
    print(f"wrote {args.out}")
    print(f"  {len(ids)} tokens -> "
          f"{[(t.name, len(t.notes)) for t in score.tracks]}")


if __name__ == "__main__":
    main()

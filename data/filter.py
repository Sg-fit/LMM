"""Quality gate for raw MIDI.

Scraped MIDI corpora are ~20-40% junk: empty files, single sustained drones,
type-0 files with 400 instruments crammed onto one channel, drum-machine loops
with no melodic content, quantized-to-death game rips. Training on that junk
does not just waste compute — it teaches the model that junk is normal, and the
junk shows up in your samples.

Every threshold below is deliberately conservative and easy to loosen. If
build_corpus.py rejects almost everything, print the rejection reasons first
rather than guessing which rule is too tight.
"""

from __future__ import annotations

from pathlib import Path

from symusic import Score

MIN_NOTES = 50
MAX_NOTES = 60_000
MIN_TRACKS = 1
MIN_DURATION_BEATS = 16       # ~4 bars of 4/4
MAX_DURATION_BEATS = 4_000
MIN_DISTINCT_PITCHES = 5
ALLOWED_TIME_SIGS = {(4, 4), (3, 4), (2, 4), (6, 8)}
TEMPO_RANGE = (30, 300)


def inspect(path: Path) -> tuple[bool, str]:
    """Return (usable, reason). Reason is '' when usable."""
    try:
        score = Score(str(path))
    except Exception as e:
        return False, f"unreadable: {type(e).__name__}"

    tracks = [t for t in score.tracks if len(t.notes) > 0]
    if len(tracks) < MIN_TRACKS:
        return False, "no non-empty tracks"

    n_notes = sum(len(t.notes) for t in tracks)
    if n_notes < MIN_NOTES:
        return False, f"too few notes ({n_notes})"
    if n_notes > MAX_NOTES:
        return False, f"too many notes ({n_notes})"

    tpq = score.ticks_per_quarter or 480
    end = max((n.time + n.duration) for t in tracks for n in t.notes)
    beats = end / tpq
    if beats < MIN_DURATION_BEATS:
        return False, f"too short ({beats:.1f} beats)"
    if beats > MAX_DURATION_BEATS:
        return False, f"too long ({beats:.0f} beats)"

    pitched = [t for t in tracks if not t.is_drum]
    if pitched:
        distinct = len({n.pitch for t in pitched for n in t.notes})
        if distinct < MIN_DISTINCT_PITCHES:
            # A drone, a click track, or a broken export.
            return False, f"only {distinct} distinct pitches"

    if score.time_signatures:
        sigs = {(ts.numerator, ts.denominator) for ts in score.time_signatures}
        if not (sigs & ALLOWED_TIME_SIGS):
            return False, f"time signature {sorted(sigs)}"

    if score.tempos:
        qpms = [t.qpm for t in score.tempos if t.qpm > 0]
        if qpms and not (TEMPO_RANGE[0] <= sum(qpms) / len(qpms) <= TEMPO_RANGE[1]):
            return False, f"tempo {sum(qpms)/len(qpms):.0f} out of range"

    return True, ""


def midi_is_usable(path: Path) -> bool:
    return inspect(path)[0]


if __name__ == "__main__":
    # Diagnostic mode: shows you *why* files are being dropped.
    import argparse
    from collections import Counter

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=500)
    args = ap.parse_args()

    files = (sorted(args.raw.rglob("*.mid")) + sorted(args.raw.rglob("*.midi")))[: args.limit]
    reasons = Counter()
    for p in files:
        ok, why = inspect(p)
        reasons["OK" if ok else why.split("(")[0].strip()] += 1

    for reason, count in reasons.most_common():
        print(f"{count:>6}  {reason}")

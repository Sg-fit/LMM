"""Producing the tags.json sidecar that powers tag steering.

`build_corpus.py` reads `<raw_dir>/tags.json` in this shape:

    {
      "song_0001.mid": {"genre": "jazz", "mood": "calm", "composer": "ellington"},
      "song_0002.mid": {"genre": "rock"}
    }

Missing files and missing namespaces are fine — control tokens are optional by
construction, and masking.py drops them randomly during training anyway.

Where the real tags come from
-----------------------------
Lakh MIDI Dataset (LMD-matched)
    ~45k MIDI files matched to Million Song Dataset track ids. The MSD in turn
    links to Last.fm tags, which is where genre and mood actually come from.
    Chain: MIDI file -> md5 -> LMD match file -> MSD track id -> Last.fm tags.
    This is the dataset that makes "pick a genre or mood" possible at all.

GiantMIDI-Piano
    ~10k classical piano transcriptions with the composer in the filename,
    formatted "Surname, Firstname, Work Title, id.mid". That gives you the
    `composer` namespace essentially for free — see parse_giantmidi_name below.

MetaMIDI Dataset
    436k files with genre metadata. Largest option, heavier to work with.

Licensing — read this before you deploy publicly
------------------------------------------------
Lakh was scraped from the open web and its constituent files have no clear
license. That is accepted practice for academic research, and much murkier for
a publicly hosted app. Two honest options:

  * Train the public demo only on clearly-licensed material (GiantMIDI, MAESTRO,
    public-domain scores), and keep Lakh for private experiments.
  * Ship it, but document provenance openly and take down on request.

Whichever you choose, write down which you chose and why. Handling this
visibly is a strength, not a chore — it is the kind of thing a reader who knows
the field will notice.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

# Last.fm tags are freeform and enormous. Map the ones that actually appear
# often onto a small, learnable vocabulary. Anything unmapped is dropped.
GENRE_MAP = {
    "rock": "rock", "classic rock": "rock", "hard rock": "rock", "indie": "rock",
    "pop": "pop", "dance": "pop", "synthpop": "pop",
    "jazz": "jazz", "swing": "jazz", "bebop": "jazz",
    "classical": "classical", "baroque": "classical", "romantic": "classical",
    "folk": "folk", "country": "folk", "singer-songwriter": "folk",
    "electronic": "electronic", "techno": "electronic", "house": "electronic",
    "hip-hop": "hiphop", "rap": "hiphop",
    "blues": "blues", "soul": "soul", "funk": "funk", "metal": "metal",
}

# "Style" is the honest answer to "can it sound like Hans Zimmer?".
#
# Naming a living, commercially active composer as a tag requires a corpus of
# their music as MIDI — transcriptions of copyrighted work. That is a real
# takedown risk on a public app, and a weaker story than the alternative. These
# descriptors capture the *sound* people are usually reaching for when they name
# an artist, with none of that baggage, and they generalise better besides.
STYLE_MAP = {
    "cinematic": "cinematic", "soundtrack": "cinematic", "film score": "cinematic",
    "orchestral": "cinematic", "epic": "epic", "trailer": "epic", "heroic": "epic",
    "minimal": "minimal", "minimalism": "minimal", "ambient": "minimal",
    "driving": "driving", "motorik": "driving", "percussive": "driving",
    "lyrical": "lyrical", "melodic": "lyrical", "singable": "lyrical",
    "dissonant": "dissonant", "atonal": "dissonant", "experimental": "dissonant",
    "sparse": "sparse", "delicate": "sparse", "intimate": "sparse",
    "dense": "dense", "virtuosic": "dense", "busy": "dense",
}

MOOD_MAP = {
    "chill": "calm", "mellow": "calm", "relaxing": "calm", "ambient": "calm",
    "sad": "sad", "melancholy": "sad", "melancholic": "sad", "dark": "sad",
    "happy": "happy", "upbeat": "happy", "feel good": "happy",
    "energetic": "energetic", "driving": "energetic", "aggressive": "energetic",
    "romantic": "romantic", "dreamy": "dreamy", "epic": "epic",
}


def normalize_lastfm(raw_tags: list[str]) -> dict[str, str]:
    """Pick the best genre, mood and style from a list of Last.fm tags.

    Order matters: Last.fm returns tags roughly by popularity, so taking the
    first match is a decent proxy for "the most agreed-upon label".

    Each namespace is independent and every one is optional. A file tagged only
    with a genre still trains fine — `control_dropout` in masking.py means the
    model never assumes a tag is present.
    """
    out: dict[str, str] = {}
    for t in raw_tags:
        key = t.strip().lower()
        for ns, table in (("genre", GENRE_MAP), ("mood", MOOD_MAP), ("style", STYLE_MAP)):
            if ns not in out and key in table:
                out[ns] = table[key]
    return out


def style_from_features(score_path: Path) -> dict[str, str]:
    """Derive a style tag from the music itself, no metadata needed.

    Crude but genuinely useful: it works on ANY corpus, including one where you
    have nothing but MIDI files. Note density and pitch spread separate sparse
    from dense and minimal from driving well enough to be a usable chip.

    Combine with composer tags from MAESTRO and you have two working namespaces
    without touching a scraped dataset.
    """
    from symusic import Score

    try:
        s = Score(str(score_path))
    except Exception:
        return {}
    notes = [n for t in s.tracks for n in t.notes]
    if len(notes) < 20:
        return {}

    tpq = s.ticks_per_quarter or 480
    span = max(n.time + n.duration for n in notes) / tpq
    density = len(notes) / max(span, 1e-6)
    pitches = [n.pitch for t in s.tracks if not t.is_drum for n in t.notes]
    spread = (max(pitches) - min(pitches)) if pitches else 0

    if density < 1.5:
        return {"style": "sparse"}
    if density > 8 and spread > 40:
        return {"style": "dense"}
    if density > 8:
        return {"style": "driving"}
    if spread < 18:
        return {"style": "minimal"}
    return {"style": "lyrical"}


_GIANTMIDI = re.compile(r"^([^,]+),\s*([^,]+),")


def parse_giantmidi_name(filename: str) -> dict[str, str]:
    """'Chopin, Frederic, Nocturne Op.9 No.2, abc123.mid' -> composer tag."""
    m = _GIANTMIDI.match(filename)
    if not m:
        return {}
    surname, given = m.group(1).strip(), m.group(2).strip()
    slug = re.sub(r"[^a-z]+", "_", f"{surname}_{given}".lower()).strip("_")
    return {"composer": slug, "genre": "classical"}


def build_from_maestro(raw_dir: Path, csv_path: Path, out: Path | None = None,
                       with_style: bool = True) -> dict:
    """MAESTRO v3.0.0 -> composer tags. The recommended starting dataset.

    Why MAESTRO first:
      * one stable download URL, no metadata join, no scraping
      * clearly licensed (CC BY-NC-SA 4.0) — you can deploy it publicly and say so
      * ~1,270 virtuoso piano performances, very clean transcription
      * ships `maestro-v3.0.0.csv` with `canonical_composer` per file

    It is piano-only, so `add-track` has less to do — but it is by far the
    fastest honest path from "no data" to "a model that makes real music".
    """
    import csv as _csv

    rows = list(_csv.DictReader(csv_path.open(encoding="utf-8")))
    by_name: dict[str, str] = {}
    for r in rows:
        midi = r.get("midi_filename") or ""
        composer = (r.get("canonical_composer") or "").strip()
        if not midi or not composer:
            continue
        # Collaborations appear as "Bach / Busoni" — keep the first name only,
        # or you get dozens of one-file "composers" that teach the model nothing.
        composer = composer.split("/")[0].strip()
        slug = re.sub(r"[^a-z]+", "_", composer.lower()).strip("_")
        by_name[Path(midi).name] = slug

    tags = {}
    for p in sorted(raw_dir.rglob("*.mid*")):
        slug = by_name.get(p.name)
        if not slug:
            continue
        entry = {"composer": slug, "genre": "classical"}
        # Two namespaces from one dataset: the composer from the CSV, the style
        # derived from the notes. Gives the UI two independent chip rows without
        # touching a scraped corpus.
        if with_style:
            entry.update(style_from_features(p))
        tags[p.name] = entry

    if out:
        out.write_text(json.dumps(tags, indent=2))

    c = Counter(v["composer"] for v in tags.values())
    print(f"{len(tags)} files tagged, {len(c)} composers")
    print("top 10 composers:", dict(c.most_common(10)))
    if with_style:
        print("styles:", dict(Counter(v["style"] for v in tags.values() if "style" in v)))
    return tags


def build_from_giantmidi(raw_dir: Path, out: Path | None = None) -> dict:
    """Ready to run today — GiantMIDI needs no external metadata join."""
    tags = {}
    for p in sorted(raw_dir.rglob("*.mid")):
        t = parse_giantmidi_name(p.name)
        if t:
            tags[p.name] = t
    if out:
        out.write_text(json.dumps(tags, indent=2))
    print(f"{len(tags)} files tagged; "
          f"{len({v['composer'] for v in tags.values()})} composers")
    return tags


def build_from_lastfm(
    md5_to_msd: dict[str, str],
    msd_to_tags: dict[str, list[str]],
    raw_dir: Path,
    out: Path | None = None,
) -> dict:
    """Join Lakh MIDI files to Last.fm tags.

    You supply the two mappings (both ship with LMD / the Last.fm dataset); this
    just does the join and the normalisation, which is the fiddly part.
    """
    import hashlib

    tags = {}
    for p in sorted(raw_dir.rglob("*.mid")):
        h = hashlib.md5(p.read_bytes()).hexdigest()
        msd = md5_to_msd.get(h)
        if not msd:
            continue
        norm = normalize_lastfm(msd_to_tags.get(msd, []))
        if norm:
            tags[p.name] = norm

    if out:
        out.write_text(json.dumps(tags, indent=2))

    for ns in ("genre", "mood", "style"):
        c = Counter(v[ns] for v in tags.values() if ns in v)
        print(f"{ns}: {dict(c.most_common())}")
    return tags

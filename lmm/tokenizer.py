"""LMMTokenizer — turns a multi-track MIDI file into one flat sequence of ints.

Design
------
We do NOT re-implement music tokenization. `miditok` already does REMI, BPE,
preprocessing and MIDI round-tripping correctly, and it is battle-tested. What
miditok does not give us is the *layout* this project needs:

    [CTRL...] <BOS> <TRACK> <PROG=piano> ...piano... <TRACK> <PROG=bass> ...bass... <EOS>

That layout is what makes the model's three jobs expressible as one sequence:

  * continue a piece      -> predict the suffix
  * add an instrument     -> mask an entire <TRACK> ... block
  * steer with tags       -> condition on the [CTRL...] prefix

So this module is a thin wrapper. miditok owns the *inside* of each track block;
we own the scaffolding around it.

Vocabulary layout
-----------------
    [0 .. base_size)              miditok's vocabulary (incl. any BPE merges)
    [base_size .. total_size)     our extra tokens: structural, program, control

Anything at id >= base_size is ours and is stripped before handing the sequence
back to miditok for decoding. This keeps the two id spaces from ever colliding,
and means we can add a new tag namespace without retraining the tokenizer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from miditok import REMI, TokenizerConfig
from symusic import Score

# --------------------------------------------------------------------------
# Instrument families
# --------------------------------------------------------------------------
# General MIDI has 128 programs. With a small dataset, 128 distinct track types
# shatters the data into slivers, and the model learns none of them well. We
# collapse to 12 families. Each family maps to one representative program that
# we hand back to miditok at decode time.

FAMILIES: dict[str, tuple[int, bool]] = {
    "piano": (0, False),
    "chromatic": (8, False),
    "organ": (16, False),
    "guitar": (24, False),
    "bass": (33, False),
    "strings": (48, False),
    "brass": (56, False),
    "reed": (64, False),
    "pipe": (73, False),
    "synth_lead": (80, False),
    "synth_pad": (88, False),
    "drums": (0, True),
}

_FAMILY_ORDER = list(FAMILIES)


def program_to_family(program: int, is_drum: bool) -> str:
    """Map a General MIDI program number onto one of our 12 families."""
    if is_drum:
        return "drums"
    # GM groups instruments in blocks of 8, in the order our families are listed.
    idx = max(0, min(127, program)) // 8
    table = [
        "piano", "chromatic", "organ", "guitar",
        "bass", "strings", "strings", "brass",
        "reed", "pipe", "synth_lead", "synth_pad",
        "synth_pad", "synth_pad", "synth_pad", "drums",
    ]
    return table[idx]


# --------------------------------------------------------------------------
# Structural tokens
# --------------------------------------------------------------------------

STRUCTURAL = ["PAD", "BOS", "EOS", "TRACK", "FILL", "SEP"]


@dataclass
class TagVocab:
    """The set of control tags the model can be conditioned on.

    `namespaces` maps a tag namespace to its allowed values, e.g.

        {"genre": ["jazz", "pop"], "mood": ["calm", "energetic"]}

    Values are discovered from the corpus by data/build_corpus.py and saved
    alongside the tokenizer, so the model and the web UI always agree on which
    chips exist.
    """

    namespaces: dict[str, list[str]] = field(default_factory=dict)

    def tokens(self) -> list[str]:
        out = []
        for ns in sorted(self.namespaces):
            for val in sorted(self.namespaces[ns]):
                out.append(f"CTRL_{ns}_{val}")
        return out

    def to_json(self) -> str:
        return json.dumps(self.namespaces, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "TagVocab":
        return cls(namespaces=json.loads(text))


# --------------------------------------------------------------------------
# The tokenizer
# --------------------------------------------------------------------------


class LMMTokenizer:
    def __init__(self, base: REMI, tag_vocab: TagVocab):
        self.base = base
        self.tag_vocab = tag_vocab

        # len(base) accounts for BPE merges; len(base.vocab) does not. Use the
        # former, or trained ids will overlap our extra tokens.
        self.base_size = len(base)

        extra = STRUCTURAL + [f"PROG_{f}" for f in _FAMILY_ORDER] + tag_vocab.tokens()
        self._extra = extra
        self.extra_to_id = {t: self.base_size + i for i, t in enumerate(extra)}
        self.id_to_extra = {v: k for k, v in self.extra_to_id.items()}

        self.pad_id = self.extra_to_id["PAD"]
        self.bos_id = self.extra_to_id["BOS"]
        self.eos_id = self.extra_to_id["EOS"]
        self.track_id = self.extra_to_id["TRACK"]
        self.fill_id = self.extra_to_id["FILL"]
        self.sep_id = self.extra_to_id["SEP"]

    # -- construction ------------------------------------------------------

    @staticmethod
    def default_base_config() -> TokenizerConfig:
        """REMI settings tuned for a small model on a laptop budget.

        `use_programs=False` is deliberate: with programs on, miditok emits a
        Program token before *every single note*, inflating sequences ~20%. We
        carry the instrument once per track in our own PROG_ token instead, and
        pass programs back explicitly at decode time.
        """
        return TokenizerConfig(
            pitch_range=(21, 109),
            beat_res={(0, 4): 8, (4, 12): 4},
            num_velocities=16,   # 32 is overkill and doubles velocity vocab
            use_programs=False,
            use_tempos=True,
            num_tempos=32,
            tempo_range=(40, 250),
            use_time_signatures=True,
            use_chords=False,    # chord detection is slow and noisy on real MIDI
            use_rests=False,     # REMI's Position tokens already encode silence
            remove_duplicated_notes=True,
        )

    @staticmethod
    def performance_config() -> TokenizerConfig:
        """For *performance* corpora — MAESTRO, GiantMIDI, anything played by a human.

        This is the difference between output that sounds like a piano roll and
        output that sounds like playing. Four changes from the general profile,
        each targeting a specific way the default makes music sound mechanical:

        `beat_res` 8 -> 16 per beat.
            MAESTRO is unquantized: a human plays slightly ahead of or behind
            the beat, and that rubato *is* the expression. Quantising to 32nd
            notes flattens it into a drum machine. Doubling the resolution
            preserves the push and pull. It costs vocabulary and sequence
            length, and for expressive piano it is the single biggest win.

        `num_velocities` 16 -> 32.
            Dynamics are half of what makes piano sound human. 16 buckets
            across the whole range is about a 8-unit step — audibly terraced.

        `use_sustain_pedals=True`.
            The pedal is why a piano rings and blurs between harmonies. MAESTRO
            records it. Throw it away and every note stops dead when the key
            lifts, which reads as "robotic" more than any wrong note does.

        `use_time_signatures=False`.
            Performance MIDI often has no meaningful time signature, and
            miditok's inference on it produces noisy, near-random tokens the
            model then has to learn to ignore.
        """
        return TokenizerConfig(
            pitch_range=(21, 109),
            beat_res={(0, 4): 16, (4, 12): 8},
            num_velocities=32,
            use_programs=False,
            use_tempos=True,
            num_tempos=32,
            tempo_range=(40, 250),
            use_time_signatures=False,
            use_sustain_pedals=True,
            sustain_pedal_duration=True,
            use_chords=False,
            use_rests=False,
            remove_duplicated_notes=True,
        )

    PROFILES = {"general": "default_base_config", "performance": "performance_config"}

    @classmethod
    def build(
        cls,
        tag_vocab: TagVocab,
        bpe_vocab_size: int | None = None,
        train_files: list[Path] | None = None,
        profile: str = "general",
    ) -> "LMMTokenizer":
        if profile not in cls.PROFILES:
            raise ValueError(f"unknown profile {profile!r}; pick from {list(cls.PROFILES)}")
        base = REMI(getattr(cls, cls.PROFILES[profile])())
        if bpe_vocab_size and train_files:
            # BPE typically halves sequence length. At a 1024-token context that
            # is the difference between ~8 bars and ~20 bars of music in view.
            base.train(
                vocab_size=bpe_vocab_size, model="BPE", files_paths=list(train_files)
            )
        return cls(base, tag_vocab)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.base.save(directory / "base_tokenizer.json")
        (directory / "tag_vocab.json").write_text(self.tag_vocab.to_json())

    @classmethod
    def load(cls, directory: Path) -> "LMMTokenizer":
        base = REMI(params=directory / "base_tokenizer.json")
        tags = TagVocab.from_json((directory / "tag_vocab.json").read_text())
        return cls(base, tags)

    # -- size --------------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        return self.base_size + len(self._extra)

    def __len__(self) -> int:
        return self.vocab_size

    # -- helpers -----------------------------------------------------------

    def control_ids(self, tags: dict[str, str]) -> list[int]:
        """Turn {"genre": "jazz"} into control token ids, skipping unknown tags."""
        ids = []
        for ns in sorted(tags):
            tok = f"CTRL_{ns}_{tags[ns]}"
            if tok in self.extra_to_id:
                ids.append(self.extra_to_id[tok])
        return ids

    def control_ids_all(self) -> list[int]:
        """Every control-token id. Used by the sampler to (a) build the
        unconditional branch for classifier-free guidance and (b) forbid the
        model from emitting a tag token in the middle of a piece."""
        return [i for t, i in self.extra_to_id.items() if t.startswith("CTRL_")]

    def structural_ids(self) -> list[int]:
        """<TRACK> plus every PROG token — the things an infill must not emit,
        because it is filling the body of one specific instrument."""
        return [self.track_id] + [self.prog_id(f) for f in _FAMILY_ORDER]

    def prog_id(self, family: str) -> int:
        return self.extra_to_id[f"PROG_{family}"]

    def family_of_prog_id(self, tid: int) -> str | None:
        name = self.id_to_extra.get(tid)
        if name and name.startswith("PROG_"):
            return name[len("PROG_") :]
        return None

    def is_extra(self, tid: int) -> bool:
        return tid >= self.base_size

    # -- encode ------------------------------------------------------------

    def encode_score(
        self,
        score: Score | Path | str,
        tags: dict[str, str] | None = None,
        max_tracks: int = 6,
    ) -> list[int]:
        """MIDI -> flat id sequence in our layout."""
        if not isinstance(score, Score):
            score = Score(str(score))

        # Busiest tracks first: if we truncate, we keep the musically important
        # material, and the model always sees a lead part before an accompaniment.
        tracks = sorted(score.tracks, key=lambda t: -len(t.notes))[:max_tracks]
        tracks = [t for t in tracks if len(t.notes) > 0]
        if not tracks:
            return []

        trimmed = Score(score.ticks_per_quarter)
        trimmed.tempos = score.tempos
        trimmed.time_signatures = score.time_signatures
        trimmed.tracks = tracks

        encoded = self.base.encode(trimmed)
        if not isinstance(encoded, list):
            encoded = [encoded]

        ids: list[int] = list(self.control_ids(tags or {}))
        ids.append(self.bos_id)
        for track, seq in zip(tracks, encoded):
            fam = program_to_family(track.program, track.is_drum)
            ids.append(self.track_id)
            ids.append(self.prog_id(fam))
            ids.extend(seq.ids)
        ids.append(self.eos_id)
        return ids

    # -- decode ------------------------------------------------------------

    def split_tracks(self, ids: list[int]) -> list[tuple[str, list[int]]]:
        """Split a flat sequence back into [(family, base_ids), ...].

        Tolerant by design: generated sequences are frequently malformed, and a
        demo that throws on a slightly-off sample is a demo that never runs.
        """
        tracks: list[tuple[str, list[int]]] = []
        cur_fam: str | None = None
        cur: list[int] = []

        for tid in ids:
            if tid == self.track_id:
                if cur_fam is not None:
                    tracks.append((cur_fam, cur))
                cur_fam, cur = "piano", []   # default until a PROG token arrives
                continue
            if tid in (self.bos_id, self.eos_id, self.pad_id, self.fill_id, self.sep_id):
                continue
            fam = self.family_of_prog_id(tid)
            if fam is not None:
                # A PROG token is only meaningful as a track HEADER, i.e.
                # immediately after <TRACK>. Accepting one mid-track lets a
                # single stray token from an undertrained model silently
                # relabel the whole part — you ask for piano and get "guitar"
                # with most of the notes gone. Ignore it instead.
                if cur_fam is not None and not cur:
                    cur_fam = fam
                continue
            if self.is_extra(tid):
                continue  # a control token that drifted into the body; ignore
            if cur_fam is not None:
                cur.append(tid)

        if cur_fam is not None and cur:
            tracks.append((cur_fam, cur))
        return tracks

    def decode_ids(self, ids: list[int]) -> Score:
        """Flat id sequence -> playable Score."""
        tracks = self.split_tracks(ids)
        if not tracks:
            return Score(480)

        seqs = [t[1] for t in tracks]
        programs = [FAMILIES[f] for f, _ in tracks]
        score = self.base.decode(seqs, programs=programs)
        for track, (fam, _) in zip(score.tracks, tracks):
            track.name = fam
        return score

    def ids_to_midi(self, ids: list[int], path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.decode_ids(ids).dump_midi(str(path))

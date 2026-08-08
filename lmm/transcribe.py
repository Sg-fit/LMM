"""Audio -> MIDI, so people who *play* can train a style without sequencing.

This matters more than it looks for a workshop. Asking a pianist or guitarist
for "8 MIDI files" excludes most musicians; asking for "8 recordings" excludes
almost nobody. Phone voice-memo quality is fine.

We use Spotify's `basic-pitch`, which is the best openly available polyphonic
transcriber and runs on CPU. It is an optional dependency — nothing else in the
project needs it, and it is a large install — so this module degrades to a clear
message rather than an ImportError deep in a request handler.

    pip install basic-pitch

Honest limitations, worth repeating to users:
  * Solo instruments transcribe well. Full mixes do not — drums and vocals turn
    into nonsense notes.
  * Onsets are accurate; note *durations* are approximate.
  * Very reverberant recordings smear into held chords.

For style learning specifically this is fine: we are extracting a musical
fingerprint, not a faithful score.
"""

from __future__ import annotations

from pathlib import Path

AUDIO_SUFFIXES = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aiff", ".aif"}
MIDI_SUFFIXES = {".mid", ".midi"}

_UNAVAILABLE = (
    "Audio transcription needs the optional `basic-pitch` package:\n"
    "    pip install basic-pitch\n"
    "Until then, upload MIDI files instead."
)


def is_audio(path: Path) -> bool:
    return path.suffix.lower() in AUDIO_SUFFIXES


def is_midi(path: Path) -> bool:
    return path.suffix.lower() in MIDI_SUFFIXES


def available() -> bool:
    try:
        import basic_pitch  # noqa: F401
        return True
    except Exception:
        return False


def transcribe(audio_path: Path, out_dir: Path) -> Path:
    """Transcribe one audio file to MIDI. Returns the written .mid path."""
    try:
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import predict
    except Exception as e:
        raise RuntimeError(f"{_UNAVAILABLE}\n(import failed: {e})")

    out_dir.mkdir(parents=True, exist_ok=True)
    _, midi_data, _ = predict(str(audio_path), ICASSP_2022_MODEL_PATH)

    out = out_dir / (audio_path.stem + ".mid")
    midi_data.write(str(out))
    return out


def prepare_files(paths: list[Path], work_dir: Path) -> tuple[list[Path], list[str]]:
    """Normalise a mixed upload into MIDI paths.

    Returns (midi_paths, notes). `notes` carries per-file messages — which files
    were transcribed, which were skipped and why — so the UI can tell the user
    what actually happened instead of silently dropping half their upload.
    """
    midis: list[Path] = []
    notes: list[str] = []

    audio = [p for p in paths if is_audio(p)]
    if audio and not available():
        notes.append(
            f"{len(audio)} audio file(s) skipped — basic-pitch is not installed "
            "on this server."
        )

    for p in paths:
        if is_midi(p):
            midis.append(p)
        elif is_audio(p):
            if not available():
                continue
            try:
                midis.append(transcribe(p, work_dir))
                notes.append(f"transcribed {p.name}")
            except Exception as e:
                notes.append(f"could not transcribe {p.name}: {e}")
        else:
            notes.append(f"ignored {p.name} (not MIDI or audio)")

    return midis, notes

"""Cohere Transcribe specifics for cohere-asr-service (no torch or transformers at import).

Two generations of the model are served, told apart by the ``model_type`` of their
config.json (``COHERE_ASR_MODEL`` picks one):

* ``transcribe-2`` (``cohere_asr_v2``): ``CohereLabs/cohere-transcribe-2.0`` (2B, the
  default) and ``CohereLabs/cohere-transcribe-2.0-nano`` (450M), Apache-2.0, not gated.
  They detect the language when none is given (without reporting which), time every
  word themselves (two small heads on the encoder: 80 ms CTC, refined to 10 ms by a
  word boundary head) and write ``verbatim`` or ``clean`` transcripts.
* ``transcribe-1`` (``cohere_asr``): ``cohere-transcribe-03-2026`` (2B, Apache-2.0).
  No language identification (the language is part of its decoder prompt), no
  timestamps, no transcript modes.

Where the 03-2026 weights come from, and why from a mirror by default:

``CohereLabs/cohere-transcribe-03-2026`` is Apache-2.0 but gated on Hugging Face: an
anonymous download answers 401, so every install would need a personal access token
first. ``evewashere/cohere-transcribe-03-2026-ungated`` republishes the same files
without the gate. The pin is to one commit, in which every file has the same git
blob id as in the official repository except README.md, and ``model.safetensors`` has
the official LFS SHA-256 and size below. The service hashes the weights before
loading them and refuses to load anything else (``COHERE_ASR_SHA256``), so a mirror
that changed its files could not change what runs here. With a token (``HF_TOKEN``)
the official repository can be used instead:
``COHERE_ASR_MODEL=CohereLabs/cohere-transcribe-03-2026``.

The Transcribe 2 repositories are Cohere's own and public, so they are pinned to a
commit and not held to a digest (set ``COHERE_ASR_SHA256`` to require one).
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

FAMILY_V1 = "transcribe-1"
FAMILY_V2 = "transcribe-2"
MODEL_TYPES = {"cohere_asr": FAMILY_V1, "cohere_asr_v2": FAMILY_V2}

TRANSCRIBE_2 = "CohereLabs/cohere-transcribe-2.0"
TRANSCRIBE_2_NANO = "CohereLabs/cohere-transcribe-2.0-nano"
MIRROR_MODEL = "evewashere/cohere-transcribe-03-2026-ungated"
MIRROR_REVISION = "29b9036c65620e1a148127c6147543b52358da6a"
OFFICIAL_MODEL = "CohereLabs/cohere-transcribe-03-2026"
# The LFS pointer of model.safetensors in the official 03-2026 repository.
OFFICIAL_WEIGHTS_SHA256 = "987bd3e141c7bfdb5a78f5db11397ee7737308357e6cc0a3f36a4979b158137a"
OFFICIAL_WEIGHTS_SIZE = 4131862976

DEFAULT_MODEL = TRANSCRIBE_2

# Each known checkpoint, pinned to the commit the service was written and checked
# against (the Transcribe 2 repositories as released on 2026-12-07). Anything else is
# served by the kind of model its config.json names, from ``main``.
KNOWN_MODELS = {
    TRANSCRIBE_2: {"revision": "48365bd792a8542f8a833ee468c261106a9dc80d", "family": FAMILY_V2},
    TRANSCRIBE_2_NANO: {"revision": "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8", "family": FAMILY_V2},
    MIRROR_MODEL: {"revision": MIRROR_REVISION, "family": FAMILY_V1},
    OFFICIAL_MODEL: {"revision": "main", "family": FAMILY_V1},
}
# Shown in /status; the TrueNAS form offers exactly these.
OFFERED_MODELS = (TRANSCRIBE_2, TRANSCRIBE_2_NANO, MIRROR_MODEL)

# The 14 languages of both generations' model cards (and of transformers' processors,
# which raise ValueError for anything else).
SUPPORTED_LANGUAGES = frozenset({
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
})

# Transcribe 2's transcript styles: "verbatim" keeps fillers and repetitions (the
# model's own default), "clean" leaves them out.
TRANSCRIPT_MODES = ("verbatim", "clean")
DEFAULT_TRANSCRIPT_MODE = "verbatim"

# Transcribe 2's word times: "10ms" refines the CTC head's 80 ms frames with the word
# boundary head (transformers only; vLLM serves 80 ms), "80ms" uses the CTC head alone,
# "off" skips both heads.
WORD_TIMESTAMP_MODES = ("10ms", "80ms", "off")
DEFAULT_WORD_TIMESTAMPS = "10ms"

# With the language left to the model, the model card measures more errors on clips
# under 4 s (a word or two in another language); from 4 s on, auto matches an
# explicit language.
SHORT_FOR_DETECTION_S = 4.0

# The feature extractor splits anything longer than max_audio_clip_s minus
# overlap_chunk_second (35 - 5 s) itself, at its own energy minima, and returns the
# pieces' text joined; the service cuts first so that every chunk, and so every
# segment, keeps the start and end it was cut at. Both generations use the same one.
MAX_CHUNK_S = 30.0


def default_revision(model: str) -> str:
    """The pinned commit of a known checkpoint; ``main`` for anything else."""
    known = KNOWN_MODELS.get(model)
    return known["revision"] if known else "main"


def known_family(model: str) -> Optional[str]:
    """The generation of a known checkpoint, None for one whose config.json has to say."""
    known = KNOWN_MODELS.get(model)
    return known["family"] if known else None


def family_for(model_type: Optional[str]) -> str:
    """The generation a config.json ``model_type`` names; ValueError for one this service cannot run."""
    family = MODEL_TYPES.get((model_type or "").strip())
    if family is None:
        raise ValueError(
            f"model_type {model_type!r} is not a Cohere Transcribe checkpoint this service can run "
            f"(supported: {', '.join(sorted(MODEL_TYPES))})")
    return family


def default_sha256(model: str) -> Optional[str]:
    """The digest the weights must have when ``COHERE_ASR_SHA256`` says nothing.

    Only the mirror is held to the official digest by default: the official
    repositories are the source of truth themselves, and a local directory or another
    repository has no known digest (set ``COHERE_ASR_SHA256`` for those).
    """
    return OFFICIAL_WEIGHTS_SHA256 if model == MIRROR_MODEL else None


def expected_size(sha256: Optional[str]) -> Optional[int]:
    """The official file size, when the official digest is the one expected."""
    return OFFICIAL_WEIGHTS_SIZE if sha256 == OFFICIAL_WEIGHTS_SHA256 else None


def generated_lengths(sequences, prompt_length: int, pad_token_id: Optional[int],
                      eos_token_id: Optional[int]) -> list[int]:
    """New tokens per row of ``generate()``'s output (prompt, padding and end token not counted).

    A row whose count reaches ``max_new_tokens`` stopped on the cap, not on the end
    token: its text is probably cut off.
    """
    lengths = []
    for row in sequences:
        tokens = [int(t) for t in list(row)[prompt_length:]]
        count = 0
        for token in tokens:
            if token == eos_token_id or token == pad_token_id:
                break
            count += 1
        lengths.append(count)
    return lengths


def rows_by_audio(audio_chunk_index: Sequence) -> dict[int, list[int]]:
    """The batch rows of each audio, in the order of its chunks.

    ``audio_chunk_index`` is what Transcribe 2's processor returns: ``(audio, chunk)``
    per row, ``chunk`` None for audio short enough to be one row.
    """
    audios: dict[int, list[tuple[int, int]]] = {}
    for row, (sample, chunk) in enumerate(audio_chunk_index):
        audios.setdefault(int(sample), []).append((chunk if chunk is not None else 0, row))
    return {sample: [row for _, row in sorted(rows)] for sample, rows in sorted(audios.items())}


def timed_words(alignment: dict, offset_s: float) -> list[dict]:
    """``{word, start, end}`` per timed word of one ``align_word_timestamps`` result, shifted by *offset_s*.

    The processor gives each word as ``{"text", "timestamp": (start, end)}`` in seconds
    from the start of the audio it was given; the service gives it a chunk, so the
    chunk's start in the file is added. The names are OpenAI's (``verbose_json``
    ``words``). A word whose times are missing or not numbers is left out.
    """
    words = []
    for item in alignment.get("chunks") or []:
        text = str(item.get("text") or "").strip()
        stamp = item.get("timestamp") or ()
        if not text or len(stamp) != 2:
            continue
        try:
            start, end = float(stamp[0]), float(stamp[1])
        except (TypeError, ValueError):
            continue
        if start != start or end != end:   # NaN
            continue
        words.append({"word": text, "start": round(offset_s + start, 3),
                      "end": round(offset_s + max(start, end), 3)})
    return words


def short_chunks(durations: Iterable[float], limit: float = SHORT_FOR_DETECTION_S) -> int:
    """How many of the chunk *durations* (seconds) are too short for reliable language detection."""
    return sum(1 for seconds in durations if seconds < limit)

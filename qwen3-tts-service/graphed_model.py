"""CUDA-graph decoding (faster-qwen3-tts) behind the stock ``Qwen3TTSModel`` interface.

The stock wrapper decodes one codec frame at a time with hundreds of small
kernel launches per frame, so it is bound by Python and launch overhead, not by
the GPU. Measured with a saved 0.6B Base voice: 0.5x real time on an RTX 5060 Ti.
faster-qwen3-tts captures the decode step as CUDA graphs and replays it:

    0.6B Base   1.7-1.8x on an RTX 3050, 2.7-2.9x on an RTX 5060 Ti
    1.7B Base   1.3-1.4x on an RTX 3050, 2.2-2.5x on an RTX 5060 Ti

``GraphedModel`` answers to every call app.py makes on a ``Qwen3TTSModel``:

- ``generate_voice_clone`` / ``generate_custom_voice`` / ``generate_voice_design``
  run through the graphs, one text per run (the 0.3 line has no batching, so a
  list of texts is spoken item by item);
- ``stream_voice_clone``, which the stock model does not have, hands a text's
  sound over while it is still being generated;
- everything else (prompts from a reference clip, the speaker list, the
  checkpoint itself) is the stock model the graphs were built on;
- the stock model speaks whatever the graphs should not: a text longer than
  ``GRAPH_MAX_CHARS``, a call with arguments outside ``SHARED_KWARGS``, and,
  once a graph run has failed on something the stock model then spoke, every
  later call (``broken`` says why).

The graphs hold one static KV cache, so runs are serialised here whatever
TTS_MAX_CONCURRENCY says.
"""

from __future__ import annotations

import logging
import threading
from typing import Iterator, Optional

logger = logging.getLogger(__name__)

# Longer texts go to the stock model. The talker's static cache holds 2048
# positions for the prompt and the generated frames together, and the library
# stops generating, without an error, when it is full: the end of a long text
# would just be missing. 1000 characters are about 70 s of speech, 850 frames
# at 12 Hz, well inside. app.py speaks saved voices sentence by sentence, so
# only an unpunctuated wall of text or a long /tts request reaches this.
GRAPH_MAX_CHARS = 1000

# Keyword arguments both decoders take with the same meaning. Anything else
# (`ref_audio`, sampling settings the graphs were not captured with) goes to the
# stock model.
SHARED_KWARGS = frozenset({"max_new_tokens"})


# How long the pieces of a stream are, in codec frames of 80 ms; the last one
# repeats. A piece costs a decode of the 25 frames before it as well: pieces of 6
# frames alone took an eighth longer than these (0.6B Base, RTX 4080), and a card
# that is barely faster than speech has none of that to spare. The first ones are
# short because nothing is heard before them: the voice begins with a third to
# half a second of silence, so what is audible comes with the second piece.
STREAM_PIECES = (6, 6, 8, 10, 13, 17, 24)


class PieceLength(int):
    """A ``chunk_size`` for faster-qwen3-tts that grows with every piece handed over.

    The library takes one number and asks ``gathered >= chunk_size`` after every
    frame. Python puts that question to the right-hand side when it is a subclass
    of ``int``, so this answers for the piece under way and moves on to the next
    length. To anything else it is a plain ``int``, the first length: a library
    that asked differently would cut even pieces, not wrong ones.
    """

    def __new__(cls, lengths):
        self = super().__new__(cls, lengths[0])
        self._lengths = list(lengths)
        return self

    def __le__(self, gathered) -> bool:
        if gathered < self._lengths[0]:
            return False
        if len(self._lengths) > 1:
            self._lengths.pop(0)
        return True


class GraphedModel:
    """A faster-qwen3-tts model that looks like the ``Qwen3TTSModel`` it wraps."""

    def __init__(self, fast) -> None:
        self._fast = fast
        # The library keeps the stock wrapper it loaded; prompts, speakers and the
        # fallback all use it, so no second copy of the weights is ever loaded.
        self.stock = fast.model
        self._lock = threading.Lock()
        self.broken: Optional[str] = None

    def __getattr__(self, name):
        # Only reached for names this class does not define. `stock` is looked up
        # in __dict__ so a half-built instance cannot recurse.
        stock = self.__dict__.get("stock")
        if stock is None:
            raise AttributeError(name)
        return getattr(stock, name)

    def warmup(self) -> None:
        """Capture the graphs now (about 7 s) instead of inside the first request."""
        with self._lock:
            try:
                self._fast.warmup()
            except Exception as e:
                self._give_up(e, "capturing the CUDA graphs")

    @property
    def one_by_one(self) -> bool:
        """Whether a list of texts is spoken item by item, so that a batch gains nothing."""
        return self.broken is None

    def _give_up(self, error: Exception, during: str) -> None:
        self.broken = f"{type(error).__name__}: {error}"[:300]
        logger.error("CUDA graphs failed while %s; the stock decoder speaks from now on: %s",
                     during, self.broken)

    def _speak(self, graphed, stock, texts) -> tuple:
        """``graphed()`` when the graphs can take *texts*, else ``stock()``.

        A graph run that raises is answered by the stock model. If that fails as
        well, the input was at fault (an unknown speaker, say), the graphs stay
        in use and the stock error is what the caller sees; if it succeeds, the
        graphs failed on something speakable and are given up for this model.
        """
        with self._lock:
            if self.broken is not None or max(len(t) for t in texts) > GRAPH_MAX_CHARS:
                return stock()
            try:
                return graphed()
            except Exception as graph_error:
                result = stock()
                self._give_up(graph_error, "generating")
                return result

    def generate_voice_clone(self, text, language=None, voice_clone_prompt=None, **kwargs):
        texts = text if isinstance(text, list) else [text]
        languages = language if isinstance(language, list) else [language] * len(texts)
        prompts = list(voice_clone_prompt or [])
        if len(prompts) == 1:
            prompts *= len(texts)

        def stock():
            return self.stock.generate_voice_clone(
                text=text, language=language, voice_clone_prompt=voice_clone_prompt, **kwargs)

        # A reference clip (`ref_audio`) or anything else beyond a ready prompt is
        # the stock model's job, and so is a prompt list that does not match the texts.
        if not SHARED_KWARGS.issuperset(kwargs) or len(prompts) != len(texts) or len(languages) != len(texts):
            return stock()

        def graphed():
            wavs, sr = [], None
            for one_text, one_language, prompt in zip(texts, languages, prompts):
                out, sr = self._fast.generate_voice_clone(
                    text=one_text, language=one_language or "Auto", voice_clone_prompt=[prompt], **kwargs)
                wavs.extend(out)
            return wavs, sr

        return self._speak(graphed, stock, texts)

    def stream_voice_clone(self, text: str, language, voice_clone_prompt) -> Iterator[tuple]:
        """``(audio, sample_rate)`` of one text in pieces of ``STREAM_PIECES``, as they are generated.

        What the graphs should not speak comes from the stock model as one piece.
        Graphs that fail before their first piece are answered for by the stock
        model as in ``_speak``. Later than that the beginning has been handed over
        already and cannot be said again: the error goes to the caller. The text
        was speakable, so the graphs are given up either way.

        Iterate and close it on one thread: the graphs are held until then.
        """
        with self._lock:
            graph_error = None
            if self.broken is None and len(text) <= GRAPH_MAX_CHARS:
                begun = False
                try:
                    for audio, sr, _timing in self._fast.generate_voice_clone_streaming(
                            text=text, language=language or "Auto", voice_clone_prompt=voice_clone_prompt,
                            chunk_size=PieceLength(STREAM_PIECES)):
                        begun = True
                        yield audio, sr
                    return
                except Exception as e:
                    if begun:
                        self._give_up(e, "streaming")
                        raise
                    graph_error = e
            wavs, sr = self.stock.generate_voice_clone(
                text=text, language=language, voice_clone_prompt=voice_clone_prompt)
            if graph_error is not None:
                self._give_up(graph_error, "generating")
            yield wavs[0], sr

    def generate_custom_voice(self, text, speaker, language=None, instruct=None, **kwargs):
        def stock():
            return self.stock.generate_custom_voice(
                text=text, speaker=speaker, language=language, instruct=instruct, **kwargs)

        if not SHARED_KWARGS.issuperset(kwargs) or isinstance(text, list):
            return stock()
        return self._speak(
            lambda: self._fast.generate_custom_voice(
                text=text, speaker=speaker, language=language or "Auto", instruct=instruct, **kwargs),
            stock, [text])

    def generate_voice_design(self, text, instruct, language=None, **kwargs):
        def stock():
            return self.stock.generate_voice_design(
                text=text, instruct=instruct, language=language, **kwargs)

        if not SHARED_KWARGS.issuperset(kwargs) or isinstance(text, list):
            return stock()
        return self._speak(
            lambda: self._fast.generate_voice_design(
                text=text, instruct=instruct, language=language or "Auto", **kwargs),
            stock, [text])

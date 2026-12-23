"""A saved voice as a stream, and a listener who hangs up (qwen3-tts-service).

Two things made a spoken conversation with a saved voice slow:

* `/voices/{id}/tts` answered when the whole text was spoken, so the first sound
  took as long as the last one. With the form field ``stream`` the WAV is sent
  while it is generated.
* A generation went on after its listener had gone. `_gen` keeps the worker
  thread's model safe by letting it finish, and nothing told the thread that
  nobody waits any more: what is said next queued behind what was cut off.

The fake library speaks a sentence in pieces and can be held before any of them,
which is where a worker thread spends its time in the real one.
"""

from __future__ import annotations

import asyncio
import socket
import struct
import threading
from urllib.parse import urlencode

import numpy as np
import pytest

pytest.importorskip("numpy", reason="qwen3-tts app.py requires numpy")

from qwen3_tts_loader import (  # noqa: E402
    BASE_06, CUSTOM_17, FakeQwenModel, VoiceClonePromptItem, capture_wav, client, install_model, install_qwen_tts,
    load_app, make_tensor,
)

SR = 24000
PIECE = 480         # samples of one piece a graph run hands over
HEADER = 44
GAP = bytes(2 * int(SR * 0.15))
TWO = "Guten Tag, Anna hier. Wie geht es dir heute?"
FIRST, SECOND = "Guten Tag, Anna hier.", "Wie geht es dir heute?"


class StreamingFast:
    """Follows the parts of the faster-qwen3-tts 0.3 contract a saved voice is spoken with.

    Every sentence is `pieces` pieces; the n-th piece of a run has the value n/10.
    `hold_at` makes the run wait for `gate` before that piece (counted over all runs).
    """

    def __init__(self, pieces=3):
        self.model = FakeQwenModel("base")
        self.pieces = pieces
        self.streams: list[dict] = []
        self.wholes: list[dict] = []
        self.made = 0
        self.closed = 0
        self.hold_at = None
        self.held = threading.Event()
        self.gate = threading.Event()
        self.fail_at = None         # this piece, counted over all runs, raises

    def _piece(self):
        if self.made == self.hold_at:
            self.held.set()
            assert self.gate.wait(10), "nobody let the generation go on"
        if self.made == self.fail_at:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        self.made += 1

    def generate_voice_clone_streaming(self, text, language, voice_clone_prompt, chunk_size):
        self.streams.append(dict(text=text, language=language, prompt=voice_clone_prompt, chunk_size=chunk_size,
                                 thread=threading.get_ident()))
        try:
            for n in range(self.pieces):
                self._piece()
                yield np.full(PIECE, (n + 1) / 10, dtype=np.float32), SR, {}
        finally:
            self.closed += 1

    def generate_voice_clone(self, text, language, voice_clone_prompt):
        self._piece()
        self.wholes.append(dict(text=text))
        return [np.full(PIECE, 0.5, dtype=np.float32)], SR


def pcm(*values) -> bytes:
    return b"".join(np.full(PIECE, int(value * 32767), dtype="<i2").tobytes() for value in values)


STOCK = np.full(240, int(0.25 * 32767), dtype="<i2").tobytes()      # what FakeQwenModel says


@pytest.fixture
def svc(monkeypatch):
    """An app whose one saved voice, `anna`, is spoken by a StreamingFast."""
    def make(pieces=3, stock=False, **env):
        m = load_app(**env)
        capture_wav(monkeypatch, m)
        prompt = VoiceClonePromptItem(None, make_tensor([0.5]), True, False)
        monkeypatch.setattr(m, "_load_voice_prompt", lambda voice_id: prompt if voice_id == "anna" else None)
        monkeypatch.setattr(m, "_load_voice_metadata", lambda voice_id: {"model_used": BASE_06})
        monkeypatch.setattr(m, "_require_voice_fits_model", lambda *a: None)
        fast = StreamingFast(pieces)
        install_model(m, fast.model if stock else m.GraphedModel(fast), BASE_06)
        m.prompt = prompt
        return m, fast
    return make


class Caller:
    """A client of the ASGI app that reads as it is sent to, and hangs up when told to."""

    def __init__(self, app, stream=True, text=TWO, voice="anna"):
        form = {"text": text, "lang": "de"}
        if stream:
            form["stream"] = "true"
        self._body = urlencode(form).encode()
        self._path = f"/voices/{voice}/tts"
        self._app = app
        self._gone = asyncio.Event()
        self._delivered = False
        self.status = None
        self.headers: dict = {}
        self.body = b""
        self.ended = False
        self.arrived = asyncio.Condition()
        self.task = asyncio.ensure_future(app(self._scope(), self._receive, self._send))

    def _scope(self):
        return {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
            "method": "POST", "scheme": "http", "path": self._path, "raw_path": self._path.encode(),
            "query_string": b"", "root_path": "", "client": ("127.0.0.1", 50000), "server": ("testserver", 80),
            "headers": [(b"host", b"testserver"), (b"content-type", b"application/x-www-form-urlencoded"),
                        (b"content-length", str(len(self._body)).encode())],
        }

    async def _receive(self):
        if not self._delivered:
            self._delivered = True
            return {"type": "http.request", "body": self._body, "more_body": False}
        await self._gone.wait()
        return {"type": "http.disconnect"}

    async def _send(self, message):
        async with self.arrived:
            if message["type"] == "http.response.start":
                self.status = message["status"]
                self.headers = {k.decode(): v.decode() for k, v in message["headers"]}
            else:
                self.body += message.get("body", b"")
                self.ended = not message.get("more_body", False)
            self.arrived.notify_all()

    async def until(self, count):
        """Wait for *count* bytes of audio."""
        async with self.arrived:
            await asyncio.wait_for(self.arrived.wait_for(lambda: len(self.body) >= HEADER + count), 5)
        return self.body[HEADER:]

    async def hang_up(self):
        self._gone.set()
        await asyncio.wait_for(self.task, 5)


async def until(predicate, what):
    for _ in range(1000):
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError(what)


def _idle(m) -> bool:
    """Nothing is held any more: no request, no worker thread, no permit, no graphs."""
    lock = getattr(m.tts_model, "_lock", None)
    return m._inflight == 0 and m._active_requests == 0 and m._admitted == 0 and not m._GEN_SEM.locked() \
        and not (lock is not None and lock.locked())


# --- what is streamed -----------------------------------------------------------------


def test_a_stream_is_a_wav_without_a_length_with_every_sentence_in_order(svc):
    m, fast = svc()

    r = client(m).post("/voices/anna/tts", data={"text": TWO, "lang": "de", "stream": "true"})

    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "audio/wav" and "content-length" not in r.headers
    assert r.headers["x-sample-rate"] == str(SR) and r.headers["x-voice-id"] == "anna"
    assert r.headers["x-accel-buffering"] == "no", "a proxy on the way may collect the whole body"
    assert float(r.headers["x-time-to-first-audio"]) >= 0
    riff, _, wave, fmt, size, kind, channels, rate, byte_rate, align, bits, data, length = struct.unpack(
        "<4sI4s4sIHHIIHH4sI", r.content[:HEADER])
    assert (riff, wave, fmt, size, data) == (b"RIFF", b"WAVE", b"fmt ", 16, b"data")
    assert (kind, channels, rate, byte_rate, align, bits) == (1, 1, SR, 2 * SR, 2, 16)
    assert length == 0xFFFFFFFF
    assert r.content[HEADER:] == pcm(0.1, 0.2, 0.3) + GAP + pcm(0.1, 0.2, 0.3)
    assert [s["text"] for s in fast.streams] == [FIRST, SECOND]
    assert all(s["language"] == "German" and s["prompt"] == [m.prompt]
               for s in fast.streams)
    assert _idle(m)


def test_the_pieces_grow_the_way_the_library_counts_them(svc):
    """`streaming.py` of faster-qwen3-tts 0.3.2 gathers frames until `len(chunk_buffer) >= chunk_size`."""
    m, fast = svc()
    client(m).post("/voices/anna/tts", data={"text": TWO, "lang": "de", "stream": "true"})

    def cut(chunk_size, frames):
        lengths, gathered = [], []
        for frame in range(frames):
            gathered.append(frame)
            if len(gathered) >= chunk_size:
                lengths.append(len(gathered))
                gathered = []
        return lengths

    sizes = [s["chunk_size"] for s in fast.streams]
    assert [cut(size, 120) for size in sizes] == [[6, 6, 8, 10, 13, 17, 24, 24]] * 2, "a sentence begins with long pieces"
    assert sizes[0] == 6 and max(25, sizes[0]) == 25, "the library also takes the size for a plain number"


def test_the_first_piece_is_sent_while_the_rest_is_still_generated(svc):
    m, fast = svc()
    fast.hold_at = 1

    async def main():
        caller = Caller(m.app)
        audio = await caller.until(len(pcm(0.1)))
        held, ended = fast.held.wait(5), caller.ended
        fast.gate.set()
        await asyncio.wait_for(caller.task, 5)
        return audio, held, ended, caller

    audio, held, ended, caller = asyncio.run(main())

    assert audio == pcm(0.1) and held and not ended
    assert caller.status == 200 and caller.ended
    assert caller.body[HEADER:] == pcm(0.1, 0.2, 0.3) + GAP + pcm(0.1, 0.2, 0.3)


def test_without_the_field_the_answer_is_a_whole_clip_as_before(svc):
    m, fast = svc()

    r = client(m).post("/voices/anna/tts", data={"text": TWO, "lang": "de"})

    assert r.status_code == 200, r.text
    assert int(r.headers["content-length"]) == len(r.content)
    assert "x-generation-time" in r.headers and "x-audio-duration" in r.headers
    assert [s["text"] for s in fast.wholes] == [FIRST, SECOND] and fast.streams == []


def test_the_stock_model_is_heard_whole_not_with_a_silence_after_every_sentence(svc):
    """It is slower than speech, and faster in batches: streamed, it left the listener waiting mid-text."""
    m, fast = svc(stock=True)

    r = client(m).post("/voices/anna/tts", data={"text": TWO, "lang": "de", "stream": "true"})

    assert r.content[:HEADER] == m._streaming_wav_header(SR)
    assert r.content[HEADER:] == STOCK + GAP + STOCK
    assert [call["text"] for _, call in fast.model.calls] == [[FIRST, SECOND]], "one batch"
    assert _idle(m)


def test_graphs_given_up_between_two_sentences_leave_the_rest_to_the_stock_model(svc):
    m, fast = svc()
    fast.fail_at = 3        # the first piece of the second sentence

    r = client(m).post("/voices/anna/tts", data={"text": TWO, "lang": "de", "stream": "true"})

    assert r.content[HEADER:] == pcm(0.1, 0.2, 0.3) + GAP + STOCK
    assert m.tts_model.broken and _idle(m)


def test_a_sentence_too_long_for_the_graphs_is_one_piece_of_the_stock_model(svc):
    m, fast = svc()
    long_sentence = "a" * 1001

    r = client(m).post("/voices/anna/tts", data={"text": f"{FIRST} {long_sentence}", "lang": "de", "stream": "true"})

    assert r.content[HEADER:] == pcm(0.1, 0.2, 0.3) + GAP + STOCK
    assert [s["text"] for s in fast.streams] == [FIRST]
    assert m.tts_model.broken is None


def test_loud_samples_are_clipped_not_wrapped(svc):
    m, _ = svc()

    assert np.frombuffer(m._pcm16([1.7, -1.7, 0.0]), dtype="<i2").tolist() == [32767, -32767, 0]


def test_a_text_that_makes_no_sound_is_an_empty_wav(svc):
    m, _ = svc(pieces=0)

    r = client(m).post("/voices/anna/tts", data={"text": TWO, "lang": "de", "stream": "true"})

    assert r.status_code == 200 and len(r.content) == HEADER
    assert _idle(m)


# --- what goes wrong -------------------------------------------------------------------


@pytest.mark.parametrize("voice,model_name,status", [("nobody", BASE_06, 404), ("anna", CUSTOM_17, 400)])
def test_a_refusal_is_an_http_error_not_a_stream(svc, voice, model_name, status):
    m, fast = svc()
    m.current_model_name = model_name

    r = client(m).post(f"/voices/{voice}/tts", data={"text": TWO, "lang": "de", "stream": "true"})
    whole = client(m).post(f"/voices/{voice}/tts", data={"text": TWO, "lang": "de"})

    assert r.status_code == whole.status_code == status
    assert r.json() == whole.json() and fast.streams == []
    assert _idle(m)


def test_a_full_queue_is_a_503_before_anything_is_sent(svc):
    m, fast = svc(TTS_MAX_QUEUE="0")
    fast.hold_at = 0

    async def main():
        busy = Caller(m.app)
        await asyncio.to_thread(fast.held.wait, 5)
        refused = Caller(m.app)
        await asyncio.wait_for(refused.task, 5)
        fast.gate.set()
        await asyncio.wait_for(busy.task, 5)
        return busy, refused

    busy, refused = asyncio.run(main())

    assert refused.status == 503 and "retry-after" in refused.headers
    assert busy.status == 200 and busy.ended


def test_graphs_that_fail_before_their_first_piece_are_answered_for_by_the_stock_model(svc):
    m, fast = svc()
    fast.fail_at = 0

    r = client(m).post("/voices/anna/tts", data={"text": TWO, "lang": "de", "stream": "true"})

    assert r.status_code == 200 and r.content[HEADER:] == STOCK + GAP + STOCK
    assert "illegal memory access" in m.tts_model.broken and len(fast.streams) == 1
    assert _idle(m)


def test_a_text_neither_model_can_speak_is_a_500_and_keeps_the_graphs(svc):
    m, fast = svc()
    fast.fail_at = 0
    fast.model.fail_with = ValueError("Unsupported languages")

    r = client(m).post("/voices/anna/tts", data={"text": TWO, "lang": "de", "stream": "true"})

    assert r.status_code == 500 and "Unsupported" not in r.text
    assert m.tts_model.broken is None, "a text at fault switched the graphs off"
    assert _idle(m)


def test_a_failure_in_the_middle_breaks_the_transfer_off(svc):
    """A clean end would pass for the whole text: the header names no length."""
    m, fast = svc()
    fast.fail_at = 4        # the second sentence's second piece

    async def main():
        caller = Caller(m.app)
        with pytest.raises(BaseException) as caught:
            await asyncio.wait_for(caller.task, 5)
        await until(lambda: _idle(m), "the failed stream kept something")
        return caller, caught.value

    caller, error = asyncio.run(main())

    assert "illegal memory access" in repr(getattr(error, "exceptions", None) or error)
    assert caller.status == 200 and not caller.ended, "the client was told the speech is complete"
    assert caller.body[HEADER:] == pcm(0.1, 0.2, 0.3) + GAP + pcm(0.1)
    assert "illegal memory access" in m.tts_model.broken, "the graphs failed on speakable text and stay in use"
    assert fast.model.calls == [], "the beginning of the sentence was said twice"


# --- a listener who hangs up ----------------------------------------------------------


def test_hanging_up_ends_a_stream_at_its_next_piece(svc):
    m, fast = svc()
    fast.hold_at = 1

    async def main():
        caller = Caller(m.app)
        await caller.until(len(pcm(0.1)))
        await asyncio.to_thread(fast.held.wait, 5)
        await caller.hang_up()
        still_generating = not _idle(m)
        fast.gate.set()
        await until(lambda: _idle(m), "the generation outlived its listener")
        return still_generating

    still_generating = asyncio.run(main())

    assert still_generating, "the model was given back while the worker thread was still reading it"
    assert fast.made == 2 and fast.closed == 1, "more was generated than the piece under way"
    assert [s["text"] for s in fast.streams] == [FIRST]
    assert m.tts_model.broken is None

    r = client(m).post("/voices/anna/tts", data={"text": FIRST, "lang": "de", "stream": "true"})
    assert r.content[HEADER:] == pcm(0.1, 0.2, 0.3), "the graphs did not speak again after a hang-up"


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "whole"])
def test_hanging_up_before_the_first_sound_gives_the_request_up(svc, stream):
    m, fast = svc()
    fast.hold_at = 0

    async def main():
        caller = Caller(m.app, stream=stream)
        await asyncio.to_thread(fast.held.wait, 5)
        await caller.hang_up()
        fast.gate.set()
        await until(lambda: _idle(m), "the generation outlived its listener")
        return caller

    caller = asyncio.run(main())

    assert caller.status == 499
    assert fast.made == 1, "the second sentence was generated for nobody"


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "whole"])
def test_a_client_who_left_before_the_work_began_is_not_spoken_to(svc, stream):
    """While the voice was read from disk, say: a sentence that has begun is spoken to its end."""
    m, fast = svc()

    async def main():
        caller = Caller(m.app, stream=stream, text=FIRST)
        await caller.hang_up()
        await until(lambda: _idle(m), "something was kept")
        return caller

    assert asyncio.run(main()).status == 499
    assert fast.streams == [] and fast.wholes == [] and fast.model.calls == []


def test_a_wait_that_is_cancelled_holds_nothing_whenever_that_happens(svc):
    """Python 3.11's wait_for forgets a cancellation that arrives while the lock is handed over."""
    m, _ = svc()

    async def cancelled_after(steps):
        lock = asyncio.Lock()
        await lock.acquire()
        waiting = asyncio.ensure_future(m._bounded_wait(lock.acquire(), "The lock"))
        for _ in range(5):
            await asyncio.sleep(0)
        lock.release()
        for _ in range(steps):
            await asyncio.sleep(0)
        if not waiting.cancel():
            return "too late"
        await asyncio.gather(waiting, return_exceptions=True)
        assert waiting.cancelled(), f"forgotten, {steps} steps after the lock was free"
        assert not lock.locked()
        return "cancelled"

    async def main():
        return [await cancelled_after(steps) for steps in range(6)]

    outcomes = asyncio.run(main())
    assert outcomes[0] == "cancelled" and outcomes[-1] == "too late"


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "whole"])
def test_hanging_up_leaves_the_queue(svc, stream):
    m, fast = svc()
    fast.hold_at = 0

    async def main():
        busy = Caller(m.app, text=FIRST)
        await asyncio.to_thread(fast.held.wait, 5)
        waiting = Caller(m.app, stream=stream, text=SECOND)
        await until(lambda: m._active_requests == 2, "the second request never queued")
        await waiting.hang_up()
        left = m._active_requests
        fast.gate.set()
        await asyncio.wait_for(busy.task, 5)
        await until(lambda: _idle(m), "something was kept")
        return busy, waiting, left

    busy, waiting, left = asyncio.run(main())

    assert left == 1, "the queue still holds a place for a caller who has gone"
    assert waiting.status == 499 and busy.body[HEADER:] == pcm(0.1, 0.2, 0.3)
    assert [s["text"] for s in fast.streams] == [FIRST] and fast.wholes == []


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "whole"])
@pytest.mark.parametrize("during", ["weights", "warm-up"])
def test_hanging_up_leaves_the_lock_to_a_load_that_cannot_be_stopped(svc, monkeypatch, during, stream):
    """The next request waited for no lock: it loaded a second model beside the first, or met one without a name."""
    m, _ = svc(TTS_MODEL_TTL="300")
    m.tts_model, m.current_model_name = None, ""
    loads, at_once = [], []
    loading, gate = threading.Event(), threading.Event()

    def hold():
        loading.set()
        assert gate.wait(10), "nobody let the load go on"

    def from_pretrained(name, **_):
        at_once.append(name)
        loads.append(len(at_once))
        if during == "weights":
            hold()
        at_once.pop()
        return FakeQwenModel("base")

    install_qwen_tts(monkeypatch, from_pretrained)
    monkeypatch.setattr(m, "_warm_up", lambda *_: hold() if during == "warm-up" else None)
    m._last_used -= 1000        # nothing was said for a while

    async def main():
        first = Caller(m.app, stream=stream)
        await asyncio.to_thread(loading.wait, 5)
        await first.hang_up()
        assert m._LOAD_LOCK.locked(), "the reaper, /unload and the next request can get at a model that is loading"
        second = Caller(m.app, stream=stream)
        await asyncio.sleep(0.1)
        gate.set()
        await asyncio.wait_for(second.task, 5)
        await until(lambda: _idle(m) and not m._LOAD_LOCK.locked(), "something was kept")
        return first, second

    first, second = asyncio.run(main())

    assert first.status == 499
    assert (second.status, loads) == (200, [1]), second.body


def test_a_load_nobody_waited_for_counts_as_use_and_may_fail(svc, monkeypatch):
    for fails in (False, True):
        m, _ = svc(TTS_MODEL_TTL="300")
        m.tts_model, m.current_model_name = None, ""
        loading, gate = threading.Event(), threading.Event()

        def from_pretrained(name, **_):
            loading.set()
            assert gate.wait(10)
            if fails:
                raise RuntimeError("no such checkpoint")
            return FakeQwenModel("base")

        install_qwen_tts(monkeypatch, from_pretrained)

        async def main():
            caller = Caller(m.app)
            await asyncio.to_thread(loading.wait, 5)
            await caller.hang_up()
            m._last_used -= 1000
            gate.set()
            await until(lambda: not m._LOAD_LOCK.locked(), "the lock was never given back")

        asyncio.run(main())
        assert (m.tts_model is None) is fails
        assert not m._should_unload(), "the reaper takes a model that was loaded a moment ago"


def test_a_listener_who_stays_is_not_taken_for_one_who_left(svc):
    m, fast = svc()
    fast.hold_at = 0

    async def main():
        caller = Caller(m.app, stream=False)
        await asyncio.to_thread(fast.held.wait, 5)
        await asyncio.sleep(0.05)
        waiting = caller.status is None
        fast.gate.set()
        await asyncio.wait_for(caller.task, 5)
        return caller, waiting

    caller, waiting = asyncio.run(main())

    assert waiting and caller.status == 200 and len(fast.wholes) == 2


def test_a_response_that_is_never_sent_holds_nothing(svc):
    m, fast = svc()

    async def main():
        await m.tts_with_saved_voice("anna", text=TWO, lang="de", stream=True)
        await until(lambda: _idle(m), "a dropped response pinned the model")

    asyncio.run(main())


def test_a_listener_who_leaves_between_two_sentences_is_not_begun_the_next_one(svc):
    m, fast = svc()
    cancel, heard = threading.Event(), []

    def emit(piece):
        heard.append(piece)
        if len(heard) == 3:
            cancel.set()

    with pytest.raises(m._Abandoned):
        m._speak_pieces(m.tts_model, [FIRST, SECOND], "German", m.prompt, emit, cancel)

    assert len(heard) == 3 and [s["text"] for s in fast.streams] == [FIRST]


def test_a_listener_of_the_stock_model_who_leaves_is_not_made_the_next_batch(svc, monkeypatch):
    m, fast = svc(stock=True)
    monkeypatch.setattr(m, "TTS_MAX_BATCH", 1)
    cancel, heard, speak = threading.Event(), [], fast.model.generate_voice_clone
    monkeypatch.setattr(fast.model, "generate_voice_clone", lambda *a, **k: (cancel.set(), speak(*a, **k))[1])

    with pytest.raises(m._Abandoned):
        m._speak_pieces(m.tts_model, [FIRST, SECOND], "German", m.prompt, heard.append, cancel)

    assert heard == [] and [call["text"] for _, call in fast.model.calls] == [[FIRST]]


@pytest.mark.parametrize("how", ["the body is closed", "the response ends before its body begins"])
def test_either_end_of_a_response_ends_its_generation(svc, how):
    """Starlette does one or the other, depending on where the client left and on the server."""
    m, fast = svc()
    fast.hold_at = 1

    async def main():
        response = await m.tts_with_saved_voice("anna", text=TWO, lang="de", stream=True)
        await asyncio.to_thread(fast.held.wait, 5)
        if how == "the body is closed":
            body = response.body_iterator
            await body.__anext__()
            await body.aclose()
        else:
            await response.background()
        fast.gate.set()
        await until(lambda: _idle(m), "the generation outlived its listener")

    asyncio.run(main())

    assert fast.made == 2, "the rest was generated for nobody"


def test_under_uvicorn_a_closed_connection_ends_the_generation(svc):
    """The tests above say http.disconnect themselves; here uvicorn's h11 server does."""
    uvicorn = pytest.importorskip("uvicorn")
    if not hasattr(uvicorn, "Server"):
        pytest.skip("uvicorn is a stand-in here")
    m, fast = svc()
    fast.hold_at = 1
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()  # now, not when uvicorn gets to it: Linux refuses a caller who is earlier
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(
        m.app, lifespan="off", http="h11", ws="none", log_config=None, log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    try:
        body = urlencode({"text": TWO, "lang": "de", "stream": "true"}).encode()
        with socket.create_connection(("127.0.0.1", port), timeout=10) as caller:
            caller.sendall(
                b"POST /voices/anna/tts HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Type: application/x-www-form-urlencoded\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
            got = b""
            while pcm(0.1) not in got:
                got += caller.recv(65536)
            assert fast.held.wait(5)
        deadline = threading.Event()
        for _ in range(1000):
            if m._active_requests == 0:
                break
            deadline.wait(0.005)
        assert m._active_requests == 0, "the service never learned that the client left"
        fast.gate.set()
        for _ in range(1000):
            if _idle(m):
                break
            deadline.wait(0.005)
        assert _idle(m) and fast.made == 2
    finally:
        fast.gate.set()
        server.should_exit = True
        thread.join(10)
        listener.close()

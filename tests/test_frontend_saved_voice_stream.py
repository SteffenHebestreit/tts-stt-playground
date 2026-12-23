"""A saved voice through the gateway: passed on while it is generated, ended when the caller hangs up.

`POST /api/providers/qwen3/saved-voices/{id}/tts` read the backend's whole answer before it
sent the first byte, and noticed nothing of a caller who left meanwhile, so the backend went
on speaking for nobody while the next request waited behind it.
"""

import asyncio
from urllib.parse import urlencode

import httpx
import pytest

from frontend_loader import install_stub, load_frontend_app

PATH = "/api/providers/qwen3/saved-voices/anna/tts"
BACKEND = "http://qwen3-tts-service:5004/voices/anna/tts"


class Upstream(httpx.Response):
    """A backend answer whose second half waits until `more` is set; knows when it was closed."""

    def __init__(self, *args, **kwargs):
        super().__init__(200, headers={
            "content-type": "audio/wav", "x-sample-rate": "24000", "x-voice-id": "anna", "server": "uvicorn"})
        self.more = asyncio.Event()
        self.shut = False
        self.breaks = False

    async def aiter_raw(self, chunk_size=None):
        yield b"RIFF-first"
        await self.more.wait()
        if self.breaks:
            raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")
        yield b"-second"

    async def aclose(self):
        self.shut = True


class StreamingStub:
    """An `httpx.AsyncClient` stand-in that hands out `answer` as it is, unread."""

    answer: Upstream
    sent: list

    def __init__(self, *args, **kwargs):
        pass

    def build_request(self, method, url, **kwargs):
        return method, url, kwargs

    async def send(self, request, stream=False):
        type(self).sent.append((*request, stream))
        return type(self).answer


def _scope(body: bytes) -> dict:
    return {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": "POST",
        "scheme": "http", "path": PATH, "raw_path": PATH.encode(), "query_string": b"", "root_path": "",
        "headers": [(b"host", b"testserver"), (b"content-type", b"application/x-www-form-urlencoded"),
                    (b"content-length", str(len(body)).encode())],
        "client": ("127.0.0.1", 50000), "server": ("testserver", 80),
    }


class Caller:
    """A client that reads as it is sent to and hangs up when told to (as uvicorn presents one)."""

    def __init__(self, module, form):
        body = urlencode(form).encode()
        self.messages = []
        self._gone = asyncio.Event()
        delivered = False

        async def receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            await self._gone.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            self.messages.append(message)

        self.task = asyncio.ensure_future(module.app(_scope(body), receive, send))

    @property
    def body(self) -> bytes:
        return b"".join(m.get("body", b"") for m in self.messages if m["type"] == "http.response.body")

    @property
    def start(self) -> dict:
        return next(m for m in self.messages if m["type"] == "http.response.start")

    @property
    def ended(self) -> bool:
        return any(m["type"] == "http.response.body" and not m.get("more_body") for m in self.messages)

    async def hang_up(self):
        self._gone.set()
        await asyncio.wait_for(self.task, 5)


async def _until(predicate, what):
    for _ in range(1000):
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError(what)


@pytest.fixture
def streaming(monkeypatch):
    module = load_frontend_app()
    monkeypatch.setattr(module.httpx, "AsyncClient", StreamingStub)
    StreamingStub.sent = []
    return module


@pytest.mark.parametrize("asked", ["true", "1", "On"])
def test_a_stream_reaches_the_caller_while_the_backend_still_speaks(streaming, asked):
    async def main():
        answer = StreamingStub.answer = Upstream()
        caller = Caller(streaming, {"text": "Hallo.", "lang": "de", "stream": asked})
        await _until(lambda: caller.body, "the first sound was held back until the last one")
        early, ended = caller.body, caller.ended
        answer.more.set()
        await asyncio.wait_for(caller.task, 5)
        return early, ended, caller, answer

    early, ended, caller, answer = asyncio.run(main())

    assert early == b"RIFF-first" and not ended
    assert caller.body == b"RIFF-first-second" and caller.ended
    ((method, url, kwargs, streamed),) = StreamingStub.sent
    assert (method, url, streamed) == ("POST", BACKEND, True)
    assert kwargs["data"] == {"text": "Hallo.", "lang": "de", "stream": asked}
    headers = {k.decode(): v.decode() for k, v in caller.start["headers"]}
    assert caller.start["status"] == 200 and headers["content-type"] == "audio/wav"
    assert headers["x-provider"] == "qwen3" and headers["x-sample-rate"] == "24000"
    assert headers["x-accel-buffering"] == "no" and "content-length" not in headers
    assert answer.shut, "the backend's connection was never given back"


def test_a_caller_who_leaves_in_the_middle_closes_the_backend_connection(streaming):
    async def main():
        answer = StreamingStub.answer = Upstream()
        caller = Caller(streaming, {"text": "Hallo.", "stream": "true"})
        await _until(lambda: caller.body, "nothing was streamed")
        await caller.hang_up()
        return answer

    assert asyncio.run(main()).shut, "the backend speaks on for a caller who has gone"


def test_a_backend_that_breaks_off_breaks_the_transfer_off(streaming):
    """The WAV header names no length, so a clean end would pass for the whole speech."""
    async def main():
        answer = StreamingStub.answer = Upstream()
        answer.breaks = True
        answer.more.set()
        caller = Caller(streaming, {"text": "Hallo.", "stream": "true"})
        with pytest.raises(BaseException):
            await asyncio.wait_for(caller.task, 5)
        return caller

    caller = asyncio.run(main())

    assert caller.body == b"RIFF-first" and not caller.ended


@pytest.mark.parametrize("form", [{}, {"stream": "false"}, {"stream": ""}], ids=["absent", "false", "empty"])
def test_without_the_field_the_whole_clip_is_sent_with_its_length(monkeypatch, form):
    module = load_frontend_app()
    stub = install_stub(monkeypatch, module, lambda method, url, kwargs: httpx.Response(
        200, content=b"RIFFwhole", headers={"content-type": "audio/wav", "x-voice-id": "anna"}))

    async def main():
        caller = Caller(module, {"text": "Hallo.", **form})
        await asyncio.wait_for(caller.task, 5)
        return caller

    caller = asyncio.run(main())

    headers = {k.decode(): v.decode() for k, v in caller.start["headers"]}
    assert caller.body == b"RIFFwhole" and headers["content-length"] == "9"
    assert headers["x-voice-id"] == "anna" and headers["x-provider"] == "qwen3"
    assert [(method, url) for method, url, _ in stub.calls] == [("POST", BACKEND)]


@pytest.mark.parametrize("stream", ["true", "false"])
def test_a_refusal_keeps_its_status_and_reason(monkeypatch, stream):
    module = load_frontend_app()
    install_stub(monkeypatch, module, lambda method, url, kwargs: httpx.Response(
        409, json={"detail": "This voice was saved with the 0.6B Base model."}))

    async def main():
        caller = Caller(module, {"text": "Hallo.", "stream": stream})
        await asyncio.wait_for(caller.task, 5)
        return caller

    caller = asyncio.run(main())

    assert caller.start["status"] == 409 and b"0.6B Base" in caller.body


@pytest.mark.parametrize("stream", ["true", "false"])
def test_a_caller_who_leaves_before_the_answer_has_the_backend_call_cancelled(monkeypatch, stream):
    started, cancelled = [], []

    async def still_generating(method, url, kwargs):
        started.append(url)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(url)
            raise

    module = load_frontend_app()
    install_stub(monkeypatch, module, still_generating)

    async def main():
        caller = Caller(module, {"text": "Hallo.", "stream": stream})
        await _until(lambda: started, "the backend was never asked")
        await caller.hang_up()
        return caller

    caller = asyncio.run(main())

    assert cancelled == started == [BACKEND], "the backend call was left running for nobody"
    assert caller.start["status"] == 499


def test_the_registry_says_that_the_engine_streams_a_saved_voice():
    provider = load_frontend_app()._get_provider("qwen3")

    assert provider["contracts"]["saved_voice_stream"] == "chunked-wav-stream-v1"

"""CUDA-graph decoding in qwen3-tts (graphed_model.py, QWEN3_TTS_CUDA_GRAPHS).

The stock decoder spoke a saved 0.6B voice at 0.5x real time on an RTX 5060 Ti:
it launches hundreds of small kernels per codec frame and waits on Python
between them. faster-qwen3-tts replays the decode step as CUDA graphs, 1.7x on
an RTX 3050 and 2.8x on the 5060 Ti. These tests pin down that:

- the graphs are used where they work (NVIDIA, package importable, not
  switched off) and the stock decoder everywhere else, including when loading
  or capturing them fails;
- they are captured inside the load, not inside the first request;
- the service's calls keep their meaning: a batch is spoken sentence by
  sentence in order, prompts and speakers come from the stock model, and the
  stock model speaks what the graphs cannot (a text too long for their static
  cache, a call after they failed on speakable input);
- graph runs never overlap, whatever TTS_MAX_CONCURRENCY allows.
"""

from __future__ import annotations

import sys
import threading
import time
import types

import numpy as np
import pytest

pytest.importorskip("numpy", reason="qwen3-tts app.py requires numpy")

from qwen3_tts_loader import (  # noqa: E402
    BASE_06, CUSTOM_17, DESIGN_17, FakeQwenModel, capture_wav, client, install_model,
    install_qwen_tts, load_app,
)

GRAPH_SAMPLES = 120     # what a graph run returns; FakeQwenModel returns 240
SR = 24000


class FakeFast:
    """Follows the faster-qwen3-tts 0.3 ``FasterQwen3TTS`` contract graphed_model.py uses.

    ``model`` is the stock ``Qwen3TTSModel`` the graphs were built on; every
    ``generate_*`` takes ONE text and returns ``([wav], sample_rate)``.
    """

    def __init__(self, stock):
        self.model = stock
        self.calls: list[tuple] = []
        self.warmed = 0
        self.fail_with = None
        self.warmup_error = None
        self.active = 0
        self.max_active = 0
        self.delay = 0.0

    def warmup(self, prefill_len: int = 100) -> None:
        if self.warmup_error is not None:
            raise self.warmup_error
        self.warmed += 1

    def _run(self, method, text, **kwargs):
        assert isinstance(text, str), "the 0.3 line takes one text per call"
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.delay)
            if self.fail_with is not None:
                raise self.fail_with
            self.calls.append((method, dict(text=text, **kwargs)))
            return [np.full(GRAPH_SAMPLES, 0.5, dtype=np.float32)], SR
        finally:
            self.active -= 1

    def generate_voice_clone(self, text, language, voice_clone_prompt=None, **kwargs):
        assert isinstance(voice_clone_prompt, list) and len(voice_clone_prompt) == 1
        return self._run("generate_voice_clone", text, language=language,
                         voice_clone_prompt=voice_clone_prompt, **kwargs)

    def generate_custom_voice(self, text, speaker, language, instruct=None, **kwargs):
        return self._run("generate_custom_voice", text, speaker=speaker, language=language,
                         instruct=instruct, **kwargs)

    def generate_voice_design(self, text, instruct, language, **kwargs):
        return self._run("generate_voice_design", text, instruct=instruct, language=language, **kwargs)


def install_fast(monkeypatch, kind="base", error=None):
    """Register a fake `faster_qwen3_tts`; returns it, with `.loads` and `.last` (the FakeFast)."""
    module = types.ModuleType("faster_qwen3_tts")
    module.loads = []
    module.last = None

    class FasterQwen3TTS:
        @staticmethod
        def from_pretrained(name, **kwargs):
            module.loads.append((name, kwargs))
            if error is not None:
                raise error
            module.last = FakeFast(FakeQwenModel(kind))
            return module.last

    module.FasterQwen3TTS = FasterQwen3TTS
    monkeypatch.setitem(sys.modules, "faster_qwen3_tts", module)
    return module


def stock_loads(monkeypatch):
    loads = []
    install_qwen_tts(monkeypatch, from_pretrained=lambda name, **kw: (
        loads.append((name, kw)), FakeQwenModel())[1])
    return loads


@pytest.fixture
def gpu(monkeypatch):
    """A fresh app that believes it is on an NVIDIA GPU, recording cache releases."""
    def make(**env):
        m = load_app(**env)
        monkeypatch.setattr(m, "device", "cuda")
        monkeypatch.setitem(sys.modules, "flash_attn", None)
        m.cache_releases = []
        monkeypatch.setattr(m.torch.cuda, "empty_cache", lambda: m.cache_releases.append(1), raising=False)
        return m
    return make


def graphed(m, kind="base"):
    """A GraphedModel over a FakeFast, the way load_model builds one."""
    fast = FakeFast(FakeQwenModel(kind))
    return m.GraphedModel(fast), fast


# --- which decoder loads ---------------------------------------------------------------


def test_on_an_nvidia_gpu_the_model_decodes_through_graphs_captured_during_the_load(gpu, monkeypatch):
    m = gpu()
    stock = stock_loads(monkeypatch)
    fast = install_fast(monkeypatch)

    m.load_model(BASE_06)

    assert isinstance(m.tts_model, m.GraphedModel)
    (name, kwargs), = fast.loads
    assert name == BASE_06
    assert kwargs == {"device": "cuda:0", "dtype": m.torch.bfloat16, "attn_implementation": "sdpa"}
    assert fast.last.warmed == 1, "the graphs were left to be captured inside the first request"
    assert stock == [], "the stock wrapper was loaded a second time next to the graphed one"
    assert m.current_model_name == BASE_06 and m.model_loaded is True
    status = client(m).get("/status").json()
    assert status["engine"] == "cuda_graphs" and status["cuda_graphs_error"] is None


@pytest.mark.parametrize("setting,hip", [
    ("auto", None),
    (None, None),          # unset is auto
    ("ON", "6.2"),         # on also tries ROCm
    ("turbo", None),       # junk means auto
])
def test_the_graphs_are_used(gpu, monkeypatch, setting, hip):
    m = gpu(**({} if setting is None else {"QWEN3_TTS_CUDA_GRAPHS": setting}))
    monkeypatch.setattr(m.torch, "version", types.SimpleNamespace(hip=hip), raising=False)
    stock = stock_loads(monkeypatch)
    install_fast(monkeypatch)

    m.load_model(BASE_06)

    assert isinstance(m.tts_model, m.GraphedModel) and stock == []


@pytest.mark.parametrize("setting,device,installed,hip", [
    ("off", "cuda", True, None),       # switched off
    ("auto", "cpu", True, None),       # CUDA graphs need a GPU
    ("on", "cpu", True, None),
    ("auto", "cuda", False, None),     # a custom image without the package
    ("on", "cuda", False, None),
    ("auto", "cuda", True, "6.2"),     # ROCm only when asked for
])
def test_the_stock_decoder_is_used(gpu, monkeypatch, setting, device, installed, hip):
    m = gpu(QWEN3_TTS_CUDA_GRAPHS=setting)
    monkeypatch.setattr(m, "device", device)
    monkeypatch.setattr(m.torch, "version", types.SimpleNamespace(hip=hip), raising=False)
    stock = stock_loads(monkeypatch)
    if installed:
        fast = install_fast(monkeypatch)
    else:
        monkeypatch.setitem(sys.modules, "faster_qwen3_tts", None)

    m.load_model(BASE_06)

    assert not isinstance(m.tts_model, m.GraphedModel)
    assert [name for name, _ in stock] == [BASE_06]
    if installed:
        assert fast.loads == []
    assert m._engine_status() == {"engine": "stock"}


def test_a_failed_graph_load_gives_its_memory_back_and_loads_the_stock_decoder(gpu, monkeypatch):
    m = gpu()
    stock = stock_loads(monkeypatch)
    install_fast(monkeypatch, error=RuntimeError("CUDA error: operation not permitted when stream is capturing"))

    m.load_model(BASE_06)

    assert [name for name, _ in stock] == [BASE_06]
    assert not isinstance(m.tts_model, m.GraphedModel) and m.model_loaded is True
    assert m.cache_releases, "the half-built graphed model kept its VRAM while the stock one loaded"


def test_a_failed_capture_leaves_a_working_model_on_the_stock_decoder(gpu, monkeypatch):
    m = gpu()
    stock_loads(monkeypatch)
    fast = install_fast(monkeypatch)
    real_fake = FakeFast

    def failing_capture(stock):
        made = real_fake(stock)
        made.warmup_error = RuntimeError("CUDA out of memory while capturing")
        return made

    monkeypatch.setattr(sys.modules[__name__], "FakeFast", failing_capture)

    m.load_model(BASE_06)

    model = m.tts_model
    assert m.model_loaded is True and model.broken.startswith("RuntimeError: CUDA out of memory")
    status = client(m).get("/status").json()
    assert status["engine"] == "stock" and "out of memory" in status["cuda_graphs_error"]
    wavs, _ = model.generate_voice_clone(text="Hallo.", language="German", voice_clone_prompt=[object()])
    assert len(wavs[0]) == 240 and fast.last.calls == [], "the graphs ran after their capture failed"


# --- what the graphs speak ----------------------------------------------------------------


def test_a_batch_of_sentences_is_one_graph_run_per_sentence_in_order(monkeypatch):
    m = load_app()
    model, fast = graphed(m)
    prompt = object()
    sentences = ["Erstens kommt das.", "Zweitens kommt jenes.", "Drittens der Rest."]

    audio, sr = m._generate_chunks(model, sentences, "German", [prompt])

    assert [call["text"] for _, call in fast.calls] == sentences
    assert all(call["voice_clone_prompt"] == [prompt] and call["language"] == "German"
               for _, call in fast.calls)
    assert fast.model.calls == [], "the stock model spoke a batch the graphs could take"
    assert sr == SR and len(audio) == 3 * GRAPH_SAMPLES + 2 * int(SR * 0.15)


def test_a_text_too_long_for_the_static_cache_is_spoken_by_the_stock_model(monkeypatch):
    m = load_app()
    model, fast = graphed(m)
    long_text = "a" * (sys.modules[m.GraphedModel.__module__].GRAPH_MAX_CHARS + 1)

    wavs, _ = model.generate_voice_clone(
        text=["Kurz.", long_text], language=["German", "German"], voice_clone_prompt=[object()] * 2)

    assert fast.calls == [], "the graphs would have cut the long text off at a full cache"
    (_, call), = fast.model.calls
    assert call["text"] == ["Kurz.", long_text], "the stock model got the batch as it was"
    assert len(wavs) == 2


def test_arguments_beyond_a_ready_prompt_go_to_the_stock_model(monkeypatch):
    m = load_app()
    model, fast = graphed(m)

    model.generate_voice_clone(text="Hallo.", language="German", ref_audio="ref.wav", ref_text="Hallo.")

    assert fast.calls == [] and len(fast.model.calls) == 1


def test_graphs_that_fail_on_speakable_text_are_given_up_for_this_model(monkeypatch):
    m = load_app()
    model, fast = graphed(m)
    fast.fail_with = RuntimeError("CUDA error: an illegal memory access was encountered")

    wavs, _ = model.generate_voice_clone(text="Hallo.", language="German", voice_clone_prompt=[object()])

    assert len(wavs[0]) == 240, "the stock model did not answer for the failed graph run"
    assert "illegal memory access" in model.broken
    fast.fail_with = None
    model.generate_voice_clone(text="Noch mal.", language="German", voice_clone_prompt=[object()])
    assert fast.calls == [], "graphs that broke were used again"
    install_model(m, model, BASE_06)
    assert m._engine_status()["engine"] == "stock"


def test_input_both_decoders_refuse_raises_the_stock_error_and_keeps_the_graphs(monkeypatch):
    m = load_app()
    model, fast = graphed(m, kind="custom_voice")
    fast.fail_with = NotImplementedError("Speaker olivia not implemented")

    with pytest.raises(ValueError, match="Unsupported speakers"):
        model.generate_custom_voice(text="Hallo.", speaker="olivia", language="German")

    assert model.broken is None, "a bad speaker name switched the graphs off"
    fast.fail_with = None
    model.generate_custom_voice(text="Hallo.", speaker="ryan", language="German")
    assert len(fast.calls) == 1


def test_prompts_and_speakers_come_from_the_stock_model(monkeypatch):
    m = load_app()
    model, fast = graphed(m, kind="custom_voice")

    assert model.get_supported_speakers() == fast.model.get_supported_speakers()
    assert m._model_speakers(model)[0] == "Aiden"


def test_graph_runs_never_overlap(monkeypatch):
    m = load_app()
    model, fast = graphed(m)
    fast.delay = 0.05
    threads = [threading.Thread(target=model.generate_voice_clone, kwargs=dict(
        text=f"Satz {i}.", language="German", voice_clone_prompt=[object()])) for i in range(4)]

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(fast.calls) == 4 and fast.max_active == 1, "two graph runs shared the static cache"


# --- through the endpoints --------------------------------------------------------------------


def test_a_saved_voice_is_saved_by_the_stock_model_and_spoken_by_the_graphs(monkeypatch, tmp_path):
    m = load_app(str(tmp_path / "voices"))
    capture_wav(monkeypatch, m)
    install_qwen_tts(monkeypatch)
    model, fast = graphed(m)
    install_model(m, model, BASE_06)
    c = client(m)

    saved = c.post("/voices/save", data={"name": "Anna", "mode": "icl", "ref_text": "Hallo Welt."},
                   files={"file": ("ref.wav", b"RIFF" + b"\x01\x02\x03" * 40, "audio/wav")})
    spoken = c.post("/voices/anna/tts", data={"text": "Guten Tag, Anna hier. Wie geht es dir heute?", "lang": "de"})

    assert saved.status_code == 200, saved.text
    assert [name for name, _ in fast.model.calls] == ["create_voice_clone_prompt"]
    assert spoken.status_code == 200, spoken.text
    assert [call["text"] for _, call in fast.calls] == ["Guten Tag, Anna hier.", "Wie geht es dir heute?"]
    (item,) = fast.calls[0][1]["voice_clone_prompt"]
    assert item.icl_mode is True and item.ref_text == "Hallo Welt."


def test_built_in_speakers_and_designed_voices_go_through_the_graphs(monkeypatch):
    m = load_app()
    capture_wav(monkeypatch, m)
    model, fast = graphed(m, kind="custom_voice")
    install_model(m, model, CUSTOM_17)

    r = client(m).post("/tts", json={"text": "Hallo Welt.", "lang": "de", "speaker": "ryan", "instruct": "ruhig"})

    assert r.status_code == 200, r.text
    assert fast.calls == [("generate_custom_voice", {
        "text": "Hallo Welt.", "speaker": "ryan", "language": "German", "instruct": "ruhig"})]

    model, fast = graphed(m, kind="voice_design")
    install_model(m, model, DESIGN_17)
    r = client(m).post("/voice_design", json={"text": "Hallo.", "lang": "de", "voice_description": "tief und ruhig"})

    assert r.status_code == 200, r.text
    assert fast.calls == [("generate_voice_design", {
        "text": "Hallo.", "instruct": "tief und ruhig", "language": "German"})]


# --- warm-up inside the load ------------------------------------------------------------------
# The first generation after every load spent ~4.7 s more in its prefill than any later
# one; the load now pays it with a few frames of throwaway speech.


@pytest.mark.parametrize("kind,model_name,method,extra", [
    ("base", BASE_06, "generate_voice_clone", {}),
    ("custom_voice", CUSTOM_17, "generate_custom_voice", {"speaker": "Aiden"}),
    ("voice_design", DESIGN_17, "generate_voice_design", {"instruct": "A calm voice."}),
])
def test_the_load_speaks_a_few_warm_up_frames_through_the_graphs(gpu, monkeypatch, kind, model_name, method, extra):
    m = gpu()
    stock_loads(monkeypatch)
    fast = install_fast(monkeypatch, kind=kind)

    m.load_model(model_name)

    (name, call), = fast.last.calls
    assert name == method and call["max_new_tokens"] == m._WARM_UP_FRAMES
    assert {key: call[key] for key in extra} == extra
    stock_calls = [name for name, _ in fast.last.model.calls]
    if kind == "base":
        assert stock_calls == ["create_voice_clone_prompt"], "the warm-up prompt does not come from the stock model"
        (prompt_call,) = [c for n, c in fast.last.model.calls if n == "create_voice_clone_prompt"]
        assert prompt_call["x_vector_only_mode"] is True
    else:
        assert stock_calls == []


def test_a_cpu_load_does_not_warm_up(monkeypatch):
    m = load_app()
    made = []
    install_qwen_tts(monkeypatch, from_pretrained=lambda name, **kw: (made.append(FakeQwenModel()), made[-1])[1])

    m.load_model(BASE_06)

    assert made[0].calls == []


def test_a_failed_warm_up_still_leaves_the_model_loaded(gpu, monkeypatch):
    m = gpu()
    stock_loads(monkeypatch)
    fast = install_fast(monkeypatch)
    real_fake = FakeFast

    def refusing(stock):
        made = real_fake(stock)
        made.fail_with = RuntimeError("warm-up refused")
        stock.fail_with = RuntimeError("warm-up refused")
        return made

    monkeypatch.setattr(sys.modules[__name__], "FakeFast", refusing)

    m.load_model(BASE_06)

    assert m.model_loaded is True and m.current_model_name == BASE_06
    assert isinstance(m.tts_model, m.GraphedModel) and fast.last is not None


def test_max_new_tokens_reaches_the_graphs_and_other_arguments_do_not():
    m = load_app()
    model, fast = graphed(m)

    model.generate_voice_clone(text="Hallo.", language="German", voice_clone_prompt=[object()], max_new_tokens=8)
    model.generate_voice_clone(text="Hallo.", language="German", voice_clone_prompt=[object()], temperature=0.1)

    assert [call.get("max_new_tokens") for _, call in fast.calls] == [8]
    assert [name for name, _ in fast.model.calls] == ["generate_voice_clone"]

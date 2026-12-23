# TTS-STT Platform

A self-hosted, Docker-based platform for text-to-speech synthesis, speech-to-text transcription, custom voice training, and voice cloning. German first: every default that has a language defaults to German.

## Services

| Service | Port | Description |
|---------|------|-------------|
| **Frontend** | 3000 | Web UI, OpenAI-compatible API (`/v1`) and API documentation hub |
| **PiperTTS** | 5000 | Text-to-speech with 40+ voices and custom model support (CPU) |
| **STT (faster-whisper)** | 5001 | Speech-to-text — Python, CUDA/ROCm/CPU |
| **whisper-cpp** | 5003 | Optional speech-to-text — C++, Vulkan/CPU, OpenAI-compatible API |
| **Piper Training** | 8080 | VITS neural network voice training pipeline (opt-in profile `training`) |
| **Qwen3-TTS** | 5004 | Voice cloning and multilingual TTS |
| **Qwen3-ASR** | 5002 | Fast multilingual speech recognition |
| **Parakeet-ASR** | 5005 | Optional realtime STT — 25 EU languages (NeMo) |
| **Canary-ASR** | 5006 | Optional fastest STT — en/de/es/fr with punctuation (NeMo) |
| **Chatterbox-TTS** | 5007 | Optional multilingual TTS + voice cloning (MIT, watermarked) |
| **Magpie-TTS** | 5008 | Optional multilingual TTS with five built-in voices, reads numbers and dates correctly (NVIDIA NeMo) |
| **Cohere-ASR** | 5009 | Optional STT — Cohere Transcribe 2 (2B or 450M Nano; 03-2026 selectable), 14 languages incl. German, word timestamps (transformers) |
| **Granite-ASR** | 5010 | Optional STT — IBM Granite Speech 5.0, keyword biasing, or the fast 470m TurboCTC (transformers) |
| **vLLM-ASR** | 5011 | Optional STT — Granite, Cohere, Qwen3-ASR or Whisper turbo German under vLLM's continuous batching, for throughput (image built locally) |

Only the **Frontend** is meant to be reached over the network: it proxies every backend call, the live
microphone WebSocket included. The backend ports are published on `127.0.0.1` only (for `curl`, benchmarks
and scripts on the host itself), because the backends have no authentication. Set `BACKEND_BIND_ADDR=0.0.0.0`
to reach them from other machines, or `FRONTEND_BIND_ADDR=127.0.0.1` to keep the UI local behind a reverse proxy.

## Quick Start

The default stack expects an NVIDIA GPU (the GPU services reserve one device); without one, use the
CPU-capable services shown below.

```bash
cp .env.example .env                        # every setting is documented there; the defaults work
docker compose --profile all up -d          # default full stack: UI, Piper, Whisper, Qwen3-ASR, Qwen3-TTS (NVIDIA GPU)

# No NVIDIA GPU: CPU-capable services only
docker compose --profile piper-tts --profile frontend up -d            # TTS and the UI
ENABLE_WHISPER_CPP=true docker compose --profile whisper-cpp --profile frontend up -d  # whisper.cpp surfaced in UI

# Optional extras (heavy images, off by default; the UI also needs the matching ENABLE_* flag)
ENABLE_WHISPER_CPP=true docker compose --profile all --profile whisper-cpp up -d       # plus whisper.cpp
ENABLE_CHATTERBOX_TTS=true docker compose --profile all --profile chatterbox-tts up -d # plus Chatterbox
ENABLE_MAGPIE_TTS=true docker compose --profile all --profile magpie-tts up -d         # plus NVIDIA Magpie
ENABLE_COHERE_ASR=true docker compose --profile all --profile cohere-asr up -d         # plus Cohere Transcribe
ENABLE_GRANITE_ASR=true docker compose --profile all --profile granite-asr up -d       # plus IBM Granite Speech
ENABLE_VLLM_ASR=true docker compose --profile all --profile vllm-asr up -d             # plus vLLM-ASR (built here)

# Check status
docker compose ps
docker compose logs -f
curl -fsS http://127.0.0.1:5001/ready       # is the Whisper model loaded? 503 with a reason until it is

# Stop everything, whichever profiles started it; the model caches stay. Every service belongs
# to a profile, so a bare `docker compose down` stops nothing. Never add -v to this one: with
# --profile "*" it deletes every model cache. (Or name the profiles you started, as for up.)
docker compose --profile "*" down
```

Open **http://localhost:3000** for the web interface. The first start downloads the models in the
background (several GB), so containers report healthy long before they can transcribe or speak; the UI
shows each backend's state, and `GET /ready` on a backend says whether it can serve a request yet.

The gear in the UI opens **Settings** (`/settings`): host names, the reverse-proxy URL, API access and named
API keys, which engines are offered, the default engines and the gateway limits, applied at once without a
restart and kept in `./settings` (`SETTINGS_DIR`). A saved value wins over `.env`, setting by setting. Saving
needs an admin key: `API_KEY`, or on a stack without one a key created with a one-time code that only
`docker compose logs frontend-service` shows.

`whisper-cpp`, Parakeet, Canary, Cohere-ASR, Granite-ASR, vLLM-ASR, Chatterbox and Magpie are opt-in. Starting a
profile alone is not enough for the service to appear in the frontend; offer it under Settings -> Engines, or set
the matching `ENABLE_WHISPER_CPP`, `ENABLE_PARAKEET_ASR`, `ENABLE_CANARY_ASR`, `ENABLE_COHERE_ASR`,
`ENABLE_GRANITE_ASR`, `ENABLE_VLLM_ASR`, `ENABLE_CHATTERBOX_TTS` or `ENABLE_MAGPIE_TTS=true` for the frontend
service as well.

Images are pulled from GHCR as `ghcr.io/steffenhebestreit/tts-stt-*:${IMAGE_TAG}` (`latest` by default, which
follows the newest release or master build). The one exception is `tts-stt-vllm-asr`: its vLLM base is too big
for CI to build, so it is not published, and compose builds it from `./vllm-asr-service` on the host. Pin `IMAGE_TAG=X.Y.Z` where a deployment has to be reproducible,
and `PULL_POLICY=always` together with `latest` to fetch a moved tag on `up`.

## Developer Docs

- [docs/api.md](docs/api.md) - the API: `/v1` (OpenAI-compatible), access control, limits, readiness, errors
- [docs/provider-contracts.md](docs/provider-contracts.md) - provider registry schema and API contracts used by the frontend
- [docs/developer-roadmap.md](docs/developer-roadmap.md) - planned architecture and migration steps for provider-generalization, with the current status
- [docs/device-deployment-matrix.md](docs/device-deployment-matrix.md) - which services and models to run on which device, with ready-made presets in [`deploy/profiles/`](deploy/profiles/)
- [docs/model-and-optimisation-research-2026-08.md](docs/model-and-optimisation-research-2026-08.md) - model and optimisation decisions, with an implementation-status addendum
- [benchmarks/README.md](benchmarks/README.md) - measure German WER and latency of a backend on your own audio, and compare Whisper, Parakeet, Qwen3-ASR, Cohere, Granite (also under vLLM) and a German fine-tune

---

## GPU Setup

Different services support different GPU backends. Choose based on your hardware and host OS.

### Which backend does each service use?

| Service | CPU | NVIDIA CUDA | AMD ROCm | Vulkan |
|---------|:---:|:-----------:|:--------:|:------:|
| STT (faster-whisper) | ✓ | ✓ | ✓ | — |
| whisper-cpp | ✓ | — | — | ✓ |
| Piper Training | ✓ (slow) | ✓ | ✓ | — |
| Qwen3-ASR | ✓ (slow) | ✓ | ✓ | — |
| Qwen3-TTS | ✓ (slow) | ✓ | ✓ | — |
| Parakeet-ASR | ✓ (slow) | ✓ | ✓ (NeMo 2.x image) | — |
| Canary-ASR | ✓ (slow) | ✓ | — | — |
| Cohere-ASR | ✓ (slow) | ✓ | — | — |
| Granite-ASR | ✓ (slow) | ✓ | — | — |
| vLLM-ASR | — | ✓ (driver >= 580) | — | — |
| Chatterbox-TTS | ✓ (slow) | ✓ | — | — |
| Magpie-TTS | — | ✓ | — | — |
| PiperTTS | CPU only | — | — | — |

The CUDA images are built for Blackwell (RTX 50 series, sm_120) as well as older cards: CUDA 12.8 and
PyTorch cu128 wheels, so the NVIDIA driver must report CUDA 12.8 or newer (R570+).

### Which GPU works in which environment?

| Environment | NVIDIA CUDA | AMD ROCm | Vulkan |
|-------------|:-----------:|:--------:|:------:|
| **Native Linux** | ✓ | ✓ | ✓ |
| **WSL2 + Docker Engine** (no Desktop) | ✓ | — | ✓ |
| **WSL2 + Docker Desktop** (Windows) | ✓ | — | — |
| **Docker Desktop** (Windows, no WSL2) | ✓ | — | — |

> ROCm requires `/dev/kfd` which is only available on native Linux (bare metal or passthrough VM).
> Vulkan requires `/dev/dri` which Docker Desktop's internal VM does not expose. It works with Docker Engine running directly inside WSL2.

---

### NVIDIA CUDA

**Works on:** native Linux · WSL2 + Docker Engine · WSL2 + Docker Desktop · Docker Desktop (Windows)

**Prerequisites:**
- NVIDIA drivers installed on the host
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) (`nvidia-docker2` / `nvidia-container-toolkit`)

**Verify:**
```bash
nvidia-smi                             # host check
docker run --rm --gpus all nvidia/cuda:12-base nvidia-smi  # container check
```

**Run (default — no overlay needed):**
```bash
docker compose --profile all up -d
# or specific services:
docker compose --profile stt up -d
docker compose --profile qwen3-asr up -d
docker compose --profile training up -d
ENABLE_WHISPER_CPP=true docker compose --profile all --profile whisper-cpp up -d
```

The base `docker-compose.yml` already includes NVIDIA device reservations (`deploy.resources.reservations.devices`).

**WSL2 + Docker Desktop:** Enable GPU support in Docker Desktop → Settings → Resources → GPU. NVIDIA's WSL2 driver handles CUDA passthrough automatically.

---

### AMD ROCm

**Works on:** native Linux only

**Prerequisites (native Linux):**
- [ROCm 6.2+](https://rocm.docs.amd.com/en/latest/deploy/linux/index.html) installed
- User added to `video` and `render` groups: `sudo usermod -aG video,render $USER`
- Verify: `rocminfo | grep -i "gfx\|gpu"`

**Run:**
```bash
docker compose -f docker-compose.yml -f docker-compose.rocm.yml --profile all up -d

# Single service:
docker compose -f docker-compose.yml -f docker-compose.rocm.yml --profile qwen3-asr up -d
```

The ROCm overlay (`docker-compose.rocm.yml`) replaces CUDA-based images with ROCm variants, removes NVIDIA device reservations, and mounts `/dev/kfd` + `/dev/dri`.

**Strix Halo (gfx1151 / RDNA 3.5 / Radeon 8060S):** gfx1151 is supported by current ROCm. The overlay defaults `HSA_OVERRIDE_GFX_VERSION=11.0.0` only because the `Dockerfile.rocm` images pin the rocm6.2 PyTorch wheel index, whose wheels carry no gfx1151 kernels; rocm7.0+ wheels do, so clear the override when those base images are bumped. `PYTORCH_ALLOC_CONF=expandable_segments:True` is set automatically for the unified LPDDR5X pool. See `docker-compose.rocm.yml` for the full gfx target table.

> **WSL2 limitation:** `/dev/kfd` is not exposed by Docker Desktop's VM, nor by the WSL2 GPU-PV driver. ROCm requires bare-metal Linux or a Linux VM with direct PCIe GPU passthrough.

---

### Vulkan (whisper-cpp only)

**Works on:** native Linux · WSL2 + Docker Engine (not Docker Desktop)

Vulkan is supported only by `whisper-cpp` (GGML Vulkan backend). It works on any Vulkan 1.2+ GPU — AMD RDNA, Intel Arc, NVIDIA — without needing CUDA or ROCm drivers.

**Why not for Python services?** PyTorch and CTranslate2 (used by `stt-service`, `qwen3-asr`, etc.) have no Vulkan backend.

**Prerequisites:**
- GPU with Vulkan 1.2+ support
- `/dev/dri` accessible from the container (see environment notes below)
- Verify: `vulkaninfo --summary` (install `vulkan-tools` if needed)

**Run:**
```bash
docker compose -f docker-compose.yml -f docker-compose.vulkan.yml --profile whisper-cpp up -d
```

The Vulkan overlay (`docker-compose.vulkan.yml`) replaces the CPU `Dockerfile` with `Dockerfile.vulkan` (compiled with `-DGGML_VULKAN=1`), mounts `/dev/dri`, and sets `GGML_VULKAN_DEVICE=0`.

**Strix Halo (gfx1151 / Radeon 8060S):** No GFX version override needed — Vulkan requires no per-target kernel compilation, which is what makes it the portable AMD path. Set `GGML_VULKAN_DEVICE=1` if you have a discrete GPU and want device index 1 instead.

#### Vulkan on WSL2 with Docker Engine (no Docker Desktop)

WSL2's GPU-PV driver exposes the GPU as `/dev/dri/renderD128` inside the WSL2 instance. If Docker Engine is installed directly in WSL2 (not Docker Desktop), containers can access it:

```bash
# Inside your WSL2 Ubuntu distro:
sudo apt-get install docker.io
sudo usermod -aG docker $USER
newgrp docker

# Verify GPU is visible:
ls /dev/dri/          # should show card0 and renderD128
vulkaninfo --summary  # should list your GPU

# Then run the Vulkan compose from WSL2:
docker compose -f docker-compose.yml -f docker-compose.vulkan.yml --profile whisper-cpp up -d
```

> **Docker Desktop on Windows:** Docker Desktop runs containers inside its own LinuxKit VM, which does **not** expose `/dev/dri`. The Vulkan overlay will fail with "no such file or directory" in this environment. Use the CPU build instead (default), or switch to Docker Engine in WSL2.

---

### CPU (no GPU)

**Works on:** all environments — native Linux, WSL2, Docker Desktop, Windows

No overlay needed. All services fall back to CPU automatically when no GPU is detected. Performance varies:

| Service | CPU performance |
|---------|----------------|
| PiperTTS | Fast (real-time) |
| STT (faster-whisper) | Acceptable for small/medium models |
| whisper-cpp | Acceptable — optimized C++ inference |
| Qwen3-ASR | Very slow — not recommended for production |
| Qwen3-TTS | Very slow — not recommended for production |
| Piper Training | Slow — hours per epoch |

Use smaller models (`WHISPER_MODEL_SIZE=small`, `WHISPER_MODEL=small`) to improve CPU throughput.

---

## Features

### Text-to-Speech (PiperTTS)
- 40+ pre-trained voices across English, German, French, Spanish, Italian, Dutch
- Intelligent voice selection by language, quality, and gender
- Custom trained model support (ONNX format)
- Adjustable speech speed

### Speech-to-Text — faster-whisper (`stt-service`)
- Multiple model sizes: tiny, base, small, medium, large-v3 (all multilingual)
- `distil-large-v3` available for English-only use cases (fastest) — **do not use for non-English**
- Configurable VAD filter (`vad_filter`, `vad_threshold`) — disable if short clips are being rejected
- Streaming transcription via SSE (`/transcribe-stream`)
- Language detection (`/detect_language`)
- `/health` returns `multilingual` flag to avoid accidentally using an English-only model
- CUDA/ROCm/CPU; set `FORCE_ACCELERATION=cuda|rocm|cpu`

### Speech-to-Text — whisper-cpp
- C++ implementation — lower memory footprint than Python/PyTorch stack
- GGUF quantized models (smaller downloads, faster inference)
- OpenAI-compatible `/v1/audio/transcriptions` endpoint
- CPU + Vulkan GPU backends; no CUDA or ROCm required
- Model downloaded automatically from HuggingFace on first start

### Voice Training (Piper Training)
- VITS neural network architecture
- Automatic audio preprocessing and transcription via STT service
- FP32 training with automatic batch size adjustment on OOM
- Checkpoint saving and recovery after each epoch
- ONNX model export for PiperTTS deployment

### Voice Cloning (Qwen3-TTS)
- Upload a short voice sample (3–10 seconds) and generate speech in that voice
- Cross-lingual cloning across 13 languages

### Speech Recognition (Qwen3-ASR)
- Fast multilingual speech recognition via Qwen3-ASR-1.7B
- Long recordings are cut into pieces at the quietest point near `QWEN3_ASR_CHUNK_S` seconds (30 by default), so nothing is silently truncated
- Requires GPU for practical use; CPU inference is very slow (~60s per minute of audio vs ~2s on GPU)

### Speech Recognition — Parakeet and Canary (NeMo, optional)
- Parakeet (`parakeet-tdt-0.6b-v3`, 25 European languages incl. German) and Canary (`canary-180m-flash`, en/de/es/fr with punctuation)
- Images default to NeMo 3.0.x on torch 2.11 (cu128), with a one-argument rollback to NeMo 2.x (`NEMO_TOOLKIT_SPEC`, or the prebuilt `-nemo2` images via `NEMO_IMAGE_SUFFIX=-nemo2`). The rollback is for these two only: Magpie needs NeMo 3 and has its own `MAGPIE_NEMO_TOOLKIT_SPEC`
- A local `.nemo` checkpoint (for example a German fine-tune) can be used through `PARAKEET_ASR_MODEL` / `CANARY_ASR_MODEL`
- Opt-in: profile `parakeet-asr` / `canary-asr` plus `ENABLE_PARAKEET_ASR` / `ENABLE_CANARY_ASR` on the frontend

### Speech Recognition — Cohere Transcribe (optional)
- Cohere Transcribe 2 by default: `CohereLabs/cohere-transcribe-2.0` (2B) or `CohereLabs/cohere-transcribe-2.0-nano` (450M), Apache-2.0 and not gated, through transformers' own classes (5.27), no remote code: Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish, Vietnamese
- Every word is timed by the model itself (`words` in the answer, 10 ms resolution by default, `COHERE_ASR_WORD_TIMESTAMPS`); on `/v1/audio/transcriptions` with `timestamp_granularities[]=word`. No diarization
- `auto` lets the model detect the language, but it does not say which (`language` is `null`; less reliable on chunks under 4 s, which the answer warns about). No language means `COHERE_ASR_DEFAULT_LANGUAGE` (`de`); a language it does not know is a 422
- `transcript_mode`: `verbatim` (default, keeps fillers and repetitions) or `clean`, per request or `COHERE_ASR_TRANSCRIPT_MODE`
- Or `COHERE_ASR_MODEL=evewashere/cohere-transcribe-03-2026-ungated`, the older 2B (no detection, no word timestamps): its official repository is gated, so this is an ungated mirror pinned to one commit, and the service loads its `model.safetensors` only if it has the official SHA-256 (`COHERE_ASR_SHA256`); `CohereLabs/cohere-transcribe-03-2026` with `HF_TOKEN` uses the original. Every choice is pinned to one commit
- A voice activity detector (Silero) decides what the model hears, so silence and noise do not come back as words, and long recordings are cut in their pauses into pieces of at most 30 s; each segment is one such piece
- First-start download and VRAM for the weights: about 4.3 GB (2B), 0.9 GB (Nano), 4.1 GB (03-2026). 03-2026 measured on an RTX 4080 on 100 MLS German clips: 5.1 % WER, 0.4 s median per clip; Transcribe 2 is not measured here yet
- Under vLLM (`vllm-asr-service`) only 03-2026 for now: Transcribe 2 needs the pre-release image `vllm/vllm-openai:cohere-asr-v2`, and that service stays on a vLLM release
- Opt-in: profile `cohere-asr` plus `ENABLE_COHERE_ASR` on the frontend. Details: [cohere-asr-service/README.md](cohere-asr-service/README.md)

### Speech Recognition — IBM Granite Speech (optional)
- `ibm-granite/granite-speech-5.0-2b` (Apache-2.0), a speech LLM: English, French, German, Spanish, Portuguese, Japanese, punctuated and cased (German nouns capitalised), told the language in its prompt, and biased towards up to 2000 keywords (the `keywords` field, or the OpenAI `prompt`, read as a comma-separated list)
- Or `GRANITE_ASR_MODEL=ibm-granite/granite-speech-5.0-470m-turboctc`: a 470M CTC model that adds Italian, needs about a quarter of the VRAM and is ten times faster, without keywords
- `auto` and no language mean `GRANITE_ASR_DEFAULT_LANGUAGE` (`de`); another language is a 422. The same speech gate and pause-based chunking as Cohere-ASR, and chunk-level segments
- About 4.7 GB of VRAM with the 2b (1.2 GB with the 470m) and a first-start download of 4.6 GB (0.95 GB). Measured on an RTX 4080 on 100 MLS German clips: 6.6 % WER at 1.7 s median (2b), 5.7 % WER at 0.16 s (470m)
- Opt-in: profile `granite-asr` plus `ENABLE_GRANITE_ASR` on the frontend. Details: [granite-asr-service/README.md](granite-asr-service/README.md)

### Speech Recognition — the candidates under vLLM (optional)
- `vllm-asr-service`: a thin stt-form-v1 adapter that runs `vllm serve` (`vllm/vllm-openai:v0.31.0`, a release proven on a Blackwell card) inside the same container, for production-like **throughput**: every chunk of every request goes to the engine at once and vLLM batches them
- One model per service, `VLLM_ASR_MODEL`: `ibm-granite/granite-speech-5.0-2b` (default; through vLLM's chat endpoint with Granite-ASR's own prompt and keywords), `evewashere/cohere-transcribe-03-2026-ungated` (pinned and checked against Cohere's SHA-256 like Cohere-ASR), `Qwen/Qwen3-ASR-1.7B` (identifies the language, a prompt is its context) or `primeline/whisper-large-v3-turbo-german` (German only; for Whisper quality the `whisper` provider, faster-whisper, stays the reference)
- The same speech gate and pause-based chunks (at most 28 s) as Cohere/Granite, chunk-level segments
- The engine takes `VLLM_ASR_GPU_MEMORY_UTILIZATION` of the whole card while awake (0.45, about 7.2 GB of 16 GB) and sleeps after `ASR_MODEL_TTL` idle seconds (0.4-0.9 GB left, wakes in under a second); `VLLM_ASR_IDLE_MODE=stop` frees everything instead
- Not published to GHCR (the base is 32 GB unpacked): compose builds it from `./vllm-asr-service`; on TrueNAS it is built on the NAS. Opt-in: profile `vllm-asr` plus `ENABLE_VLLM_ASR`. Measurements and details: [vllm-asr-service/README.md](vllm-asr-service/README.md)

### Text-to-Speech — Chatterbox (optional)
- Multilingual TTS and voice cloning (MIT licence; every file carries a PerTh watermark)
- Long texts are generated in chunks (up to `CHATTERBOX_MAX_TEXT_CHARS`, 5000, then HTTP 413) and can be streamed sentence by sentence (`/tts-stream`)
- The image installs the multilingual v3 checkpoint's code from a pinned GitHub commit; the PyPI release has no v3
- Opt-in: profile `chatterbox-tts` plus `ENABLE_CHATTERBOX_TTS` on the frontend

### Text-to-Speech — Magpie (NVIDIA, optional)
- NVIDIA's Magpie-TTS Multilingual (`magpie_tts_multilingual_357m`) through NeMo 3: five built-in voices (Aria, Jason, John, Leo, Sofia) in German, English, Spanish, French, Japanese and Chinese. No voice cloning and no streaming. NVIDIA Open Model License, a custom license: read it before relying on it
- Digits, dates and times are spoken (text normalization is on; without it the model silently drops every number), though German numbers written with thousands dots ("1.200") are read digit by digit; see the Magpie README. A language it cannot speak is a 400, never English with a 200
- About 4.2 GB of VRAM, about 7 GB of host RAM and a first-start download of about 2.5 GB. The first request in a language other than German waits 18 to 48 s while its text normalizer is built (`MAGPIE_WARM_LANGUAGES` builds it during the first model load instead). Normalizers stay in host RAM across idle unloads (a few hundred MB per language, no VRAM), so a reload after `TTS_MODEL_TTL` repeats neither that wait nor the warm-up; `/ready` answers 503 `loading` during the first load only
- Opt-in: profile `magpie-tts` plus `ENABLE_MAGPIE_TTS` on the frontend. Details: [magpie-tts-service/README.md](magpie-tts-service/README.md)

### Model memory
Every GPU model is released after `MODEL_TTL` seconds without use (300 by default; per-service `STT_MODEL_TTL`,
`ASR_MODEL_TTL`, `TTS_MODEL_TTL` override it, `-1` keeps a model loaded) and reloads on the next request, so several
multi-GB models can share one card. `POST /api/providers/<id>/unload` frees one immediately.

---

## API Endpoints

The endpoints below are the backends' own (ports as in the service table, published on `127.0.0.1` by
default). Use the gateway on port 3000 for anything beyond a local check: its OpenAI-compatible `/v1`
surface and the `/api/*` routes are described in [docs/api.md](docs/api.md), and each spec is
served at `/static/openapi/{gateway,stt,pipertts,training}.json`.

Every model service has `GET /health` (liveness: 200 while a model loads or is idle-unloaded) and
`GET /ready` (readiness: 503 while the first load runs or after it failed, with the reason; it never loads a model).
Uploads and recordings beyond a service's limit answer 413.

### PiperTTS (port 5000)
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/tts` | Generate speech (JSON: `text`, `language`, `quality`, `gender`, `speed`); no language means German |
| POST | `/synthesize` | Generate speech with a specific voice |
| POST | `/upload_model` | Upload a custom ONNX model |
| GET | `/voices` | List the installed voices |
| POST | `/refresh_voices` | Rescan the models directory (a voice file copied in is picked up without a restart) |
| GET | `/ready` | 503 while no voice is installed |
| GET | `/health` | Health check |

Adding a Piper voice: copy its `.onnx` and `.onnx.json` files into `<models dir>/default`. A fresh install is
seeded with the voices baked into the image by the one-shot `piper-voices-seed` service; `PIPER_VOICES` (a
build argument) chooses which voices a custom image ships.

### STT — faster-whisper (port 5001)
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/transcribe` | Transcribe audio (`audio`, `task`, `language`, `beam_size`, `vad_filter`, `vad_threshold`, `no_speech_threshold`) |
| POST | `/transcribe-stream` | SSE streaming transcription (same params) |
| WS | `/ws/transcribe` | Live transcription: stream PCM16 mono 16 kHz frames, receive partial (confirmed/pending) and final transcripts; `{"language": "de"}` config frame, `{"event": "stop"}` to finish |
| POST | `/detect_language` | Detect spoken language |
| POST | `/unload` | Free the model now (409 while a request is using it) |
| GET | `/ready` | Readiness: 503 until the model is loaded (200 again after an idle unload) |
| GET | `/health` | Health — includes `multilingual`, `model_size`, and the device it actually runs on |
| GET | `/models` | List models with size and multilingual flag |
| GET | `/tasks` | Describe `transcribe` vs `translate` |

> Use a multilingual model (`medium`, `large-v3`) for non-English languages. `distil-large-v3` is English-only and silently outputs English regardless of the `language` parameter.

### STT — whisper-cpp (port 5003)
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/inference` | Native whisper-server endpoint (`file`, `language`, `response_format`) — used by the frontend gateway |
| POST | `/v1/audio/transcriptions` | OpenAI-compatible route — only on whisper.cpp builds that include it (current master does not) |

This backend is optional and is only shown in the frontend when `ENABLE_WHISPER_CPP=true` is set for `frontend-service`.

### Piper Training (port 8080)
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/ready` | 503 with the reasons a job would fail (unwritable data directories, a PyTorch build without kernels for the GPU, low disk) |
| POST | `/train` | Start training (`model_name`, `language`, `audio_files`); one job runs at a time (`TRAINING_MAX_CONCURRENT`), a second is 409 |
| POST | `/resume-training` | Resume interrupted training from checkpoint |
| POST | `/train-from-dataset` | Train from an already-prepared dataset |
| POST | `/retrain-from-segments` | Re-transcribe existing clips and retrain |
| POST | `/prepare-dataset` | Create dataset from STT segments |
| POST | `/generate-missing-mels` | Regenerate missing mel spectrograms |
| POST | `/export/{job_id}` | Export model to ONNX |
| GET | `/status/{job_id}` | Training progress |
| GET | `/jobs` | List all training jobs |
| GET | `/download/{job_id}` | Download trained model |
| DELETE | `/job/{job_id}` | Cancel training job |
| DELETE | `/model/{job_id}` | Delete trained model and data |

### Qwen3-TTS (port 5004)
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/tts` | Generate speech with built-in speaker |
| POST | `/clone` | Clone voice from audio sample |
| POST | `/clone-with-ref-text` | Clone voice with manual reference transcript |
| POST | `/voice_design` | Design voice via text description |
| POST | `/voices/save` | Save a voice profile from reference audio |
| POST | `/voices/{voice_id}/tts` | Synthesise with a saved voice (`stream=true`: sent while it is generated) |
| DELETE | `/voices/{voice_id}` | Delete a saved voice |
| GET | `/voices` | List saved voice profiles |
| GET | `/speakers` | List built-in speakers |
| GET | `/models` | List available model variants |
| POST | `/load_model` | Switch to a different model variant |
| GET | `/status` | Model and GPU status |
| GET | `/ready` | Readiness (503 while the model loads or after a failed load) |
| GET | `/health` | Health check |

`/tts` (built-in speakers) needs a CustomVoice model variant and answers 409 on a Base model; the Base models
clone voices (`/clone`, `/voices/save`). No language means German (`QWEN3_DEFAULT_LANGUAGE`); an unsupported one is a 400.

### Qwen3-ASR (port 5002)
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/transcribe` | Transcribe audio (recordings up to `ASR_MAX_AUDIO_SECONDS`, 7200; long ones are chunked) |
| POST | `/transcribe-batch` | Batch-transcribe multiple files |
| POST | `/detect_language` | Detect language (from the first piece only) |
| GET | `/status` | Detailed GPU and model info |
| GET | `/ready` | Readiness (503 while the model loads or after a failed load) |
| GET | `/health` | Health check |

### Parakeet-ASR (port 5005) and Canary-ASR (port 5006)
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/transcribe` | Transcribe audio (`audio`, `language`; Canary answers 422 for a language its model cannot decode) |
| POST | `/transcribe-batch` | Batch-transcribe multiple files, with a per-file `status` for failures |
| GET | `/status` | Model info; `runtime` names the NeMo, torch and CUDA versions the image was built with |
| GET | `/ready` | Readiness (503 while the model loads or after a failed load) |
| GET | `/health` | Health check |

### Cohere-ASR (port 5009) and Granite-ASR (port 5010)
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/transcribe` | Transcribe audio (`audio`, `language`; Cohere also `transcript_mode`; Granite also `keywords`, and reads `initial_prompt` as keywords). 422 for a language the model does not know; `speech_seconds`, `chunks`, `truncated` and `warnings` in the answer, and with Cohere Transcribe 2 `words` |
| POST | `/unload` | Free the VRAM now (409 while a request is running) |
| GET | `/status` | Model, family, revision, weights check, supported languages, whether `auto` detects, VAD, queue and GPU memory |
| GET | `/ready` | Readiness (503 while the model loads or after a failed load, including weights that fail the SHA-256 check) |
| GET | `/health` | Health check |

### vLLM-ASR (port 5011)
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/transcribe` | Transcribe audio (`audio`, `language`, `initial_prompt`, `keywords`); the model's own languages only (422 otherwise); `chunks`, `truncated` and `warnings` in the answer |
| POST | `/unload` | Put the engine to sleep now (`?mode=stop` ends it); 409 while a request is running |
| GET | `/status` | Model, family, revision, weights check, languages, the engine's state, GPU share and KV-cache size, queue |
| GET | `/ready` | Readiness (503 while the engine starts or after a failed start, `detail` says e.g. `out_of_memory`) |
| GET | `/health` | Health check; `engine_state` is `running`, `sleeping` or `stopped` |

### Chatterbox-TTS (port 5007)
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/tts` | Generate speech (long text is chunked; `X-Chunk-Count` reports how many pieces) |
| POST | `/tts-stream` | The same, streamed sentence by sentence |
| POST | `/clone`, `/clone-with-ref-text` | Clone a voice from a reference clip (only the first `CHATTERBOX_REF_MAX_SECONDS` are used) |
| GET | `/status` | Loaded checkpoint (`t3_model`), Hugging Face revision, image build ref |
| GET | `/ready` | Readiness (503 while the model loads or after a failed load) |
| GET | `/health` | Health check |

### Magpie-TTS (port 5008)
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/tts` | `{"text", "language", "speaker"}` returns WAV (long text is generated in sentence groups; `X-Chunk-Count` reports how many) |
| GET | `/speakers`, `/languages` | The five built-in speakers and the languages this deployment can speak |
| POST | `/unload` | Free the VRAM now (409 while a request is running) |
| GET | `/status` | Model, supported languages, queue and GPU memory |
| GET | `/ready` | Readiness (503 while the model loads or after a failed load) |
| GET | `/health` | Health check |

---

## Configuration

Copy `.env.example` to `.env` and adjust as needed. The file documents every variable (over 130), including
the per-service limits; the ones most people touch:

| Variable | Default | Description |
|----------|---------|-------------|
| `IMAGE_TAG` | `latest` | Image release to run; pin `X.Y.Z` for a reproducible deployment |
| `PULL_POLICY` | `missing` | `always` pulls on every `up` (needed to follow a moved tag such as `latest`) |
| `APP_DATA_DIR` | (empty: `./`) | One directory (for example a TrueNAS dataset) that holds models, caches, voices and output |
| `BACKEND_BIND_ADDR` | `127.0.0.1` | Interface the backend ports are published on; `0.0.0.0` exposes unauthenticated services |
| `FRONTEND_BIND_ADDR` | `0.0.0.0` | Interface the web UI / API gateway is published on |
| `WHISPER_MODEL_SIZE` | `large-v3-turbo` | faster-whisper model: `tiny` `base` `small` `medium` `large-v3` `large-v3-turbo` `distil-large-v3`, a Hugging Face repo id, or the path of a CTranslate2 export. Turbo is the best latency/accuracy trade for live use but **cannot translate**; unknown names fall back to `large-v3` |
| `WHISPER_MODEL` | `large-v3-turbo-q5_0` | whisper-cpp GGML model: `tiny` `base` `small` `medium` `large-v3` `large-v3-turbo`, quantised builds only for some sizes (`large-v3-turbo-q5_0`, `small-q5_1`, ...) |
| `STT_DEFAULT_LANGUAGE` | (empty: auto-detect) | Language `stt-service` uses when a request names none; the web UI sends `auto` itself |
| `FORCE_ACCELERATION` | (empty: auto-detect) | Only `rocm` changes behaviour (faster-whisper on AMD); use `USE_CUDA=false` to force the CPU |
| `WHISPER_CPP_PORT` | `5003` | Host port for whisper-cpp |
| `ENABLE_WHISPER_CPP`, `ENABLE_PARAKEET_ASR`, `ENABLE_CANARY_ASR`, `ENABLE_COHERE_ASR`, `ENABLE_GRANITE_ASR`, `ENABLE_CHATTERBOX_TTS`, `ENABLE_MAGPIE_TTS` | `false` | Expose the optional backend in the frontend provider registry and status checks |
| `ENABLE_TRAINING` | `true` (`false` in the TrueNAS file) | The Voice Training tab, its status dot and `/api/training`; the service itself runs with `--profile training` |
| `DEFAULT_STT_PROVIDER`, `DEFAULT_TTS_PROVIDER` | `whisper`, `piper` | Engine the UI preselects; the ARM64 and Strix Halo presets use `whisper-cpp` because `stt-service` does not run there |
| `GGML_VULKAN_DEVICE` | `0` | Vulkan GPU device index |
| `HIP_VISIBLE_DEVICES` | `0` | ROCm GPU device index |
| `HSA_OVERRIDE_GFX_VERSION` | `11.0.0` | ROCm GFX override (Strix Halo: keep at `11.0.0`) |
| `CUDA_VISIBLE_DEVICES` | `0` | NVIDIA GPU device index |
| `MODEL_TTL` | `300` | Seconds of idleness before a GPU model is unloaded (`-1` never; `STT_MODEL_TTL`, `ASR_MODEL_TTL`, `TTS_MODEL_TTL` override it per group) |
| `QWEN3_TTS_MODEL` | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | Qwen3 TTS model ID (the 1.7B needs headroom on a small card) |
| `QWEN3_DEFAULT_LANGUAGE`, `PIPER_DEFAULT_LANGUAGE` | `German`, `de` | Language TTS uses when a request names none |
| `QWEN3_ASR_MODEL` | `Qwen/Qwen3-ASR-1.7B` | Qwen3 ASR model ID |
| `ALLOWED_ORIGINS` | (empty: same origin only) | Extra origins that may call the gateway from a browser; `*` opens it to any page. Behind a reverse proxy that rewrites `Host`, set `TRUSTED_ORIGINS` |
| `TRUSTED_HOSTS` | (empty) | Host names the gateway may be reached by, besides IP addresses, `localhost`, `*.local`, `*.lan`, `*.internal` and single-label names such as `truenas`, which need nothing. A real domain (reverse proxy) or a Tailscale name must be listed (`voice.example.com,*.tail1234.ts.net`, or under Settings -> Access), else every request is `403 host_not_allowed` (DNS-rebinding guard). `ALLOWED_HOSTS=*` switches the check off |
| `API_KEY` | (empty: open) | Optional shared secret required as `Authorization: Bearer` on `/v1/*`, on state-changing `/api/*` calls and on the `/ws/stt` upgrade. No exemption for the web UI: it asks for the key once per browser tab. It is also an admin key of the Settings page, which can require a key without it and create named, revocable keys |
| `ENABLE_SETTINGS_UI`, `SETTINGS_LOCKED_KEYS` | `true`, (empty) | The Settings page's own switches, set only here: `false` makes the page read-only and its saved values ignored (keys made there stay in force); `SETTINGS_LOCKED_KEYS` names settings that always come from `.env`, e.g. `TRUSTED_HOSTS,MAX_UPLOAD_MB` |
| `SETTINGS_DIR`, `BACKEND_SETTINGS_DIR` | `${APP_DATA_DIR}/settings`, `.../backend-settings` | Where the Settings page saves (frontend only) and the folder kept for backend settings saved there (every Python backend mounts it read-only). Bind mounts: the page refuses to save into a container |
| `MAX_UPLOAD_MB`, `MAX_TTS_CHARS` | `512`, `5000` | Gateway limits (`5000` is what Qwen3-TTS, Chatterbox and Magpie accept; a Piper-only setup can raise it). Each backend has its own (`ASR_MAX_UPLOAD_MB`, `PIPER_MAX_UPLOAD_MB`, `CHATTERBOX_MAX_TEXT_CHARS`, ... see `.env.example`) |
| `MAX_CONCURRENT_UPLOADS`, `MAX_CONCURRENT_FFMPEG` | `4`, `4` | Per gateway worker: uploads forwarded at once and `ffmpeg` conversions for `/v1/audio/speech`; the next request gets `503` + `Retry-After` |
| `ASR_MAX_QUEUE`, `ASR_QUEUE_TIMEOUT_S` | (empty: 4 x `ASR_MAX_CONCURRENCY`), `60` | Requests that may wait for the one inference slot of Qwen3-ASR, Parakeet, Canary, Cohere-ASR and Granite-ASR (`0` = nobody waits) and how long; beyond either the answer is `503` + `Retry-After`. vLLM-ASR batches, so it has its own `VLLM_ASR_MAX_CONCURRENCY` (32) and `VLLM_ASR_MAX_QUEUE`. `TTS_MAX_QUEUE` and `TTS_QUEUE_TIMEOUT_S` do the same for Qwen3-TTS, Chatterbox and Magpie |
| `PIPER_MAX_CUSTOM_VOICES`, `PIPER_MAX_CUSTOM_MB` | `20`, `2048` | Most uploaded Piper voices (`0` = no upload; `409` beyond it) and their total size (`413`); a new voice must also load and answer a test request within `PIPER_ONNX_VALIDATE_TIMEOUT_S` (30) |
| `BACKEND_ALLOWED_ORIGINS` | (empty: closed) | CORS for the backends' own ports. Empty means no CORS headers and foreign-Origin POST/DELETE requests are refused (`403`); `*` must be set explicitly (each service logs a warning) |
| `ALLOW_CREDENTIALS` | `false` | Enables CORS credentials only when origins are explicit |
| `STT_SERVICE_URL` | `http://stt-service:8000` | STT endpoint used by Piper Training for audio labelling |

---

## Project Structure

```
tts-stt-playground/
├── docker-compose.yml           # Base stack — NVIDIA CUDA or CPU
├── docker-compose.rocm.yml      # AMD ROCm overlay (native Linux only)
├── docker-compose.vulkan.yml    # Vulkan overlay for whisper-cpp (Linux / WSL2+Docker Engine)
├── docker-compose.arm64.yml     # ARM64 / no-GPU overlay (RK3588S): frontend, Piper, whisper-cpp
├── docker-compose.dev.yml       # Bind-mounts service source for local development
├── docker-compose.truenas*.yml  # TrueNAS SCALE: Custom App YAML and the build-from-source overlay
├── .env.example                 # Every setting, documented
├── deploy/profiles/             # Ready-made .env presets per device (RK3588S, 5060 Ti, 4080, Strix Halo)
├── frontend-service/            # Web UI + API gateway (FastAPI + Jinja2)
├── piper-tts-service/           # PiperTTS synthesis
├── piper-training-service/      # VITS training pipeline
├── stt-service/                 # faster-whisper STT (Python, CUDA/ROCm/CPU)
│   ├── app.py
│   ├── Dockerfile               # CUDA / CPU
│   └── Dockerfile.rocm          # AMD ROCm
├── whisper-cpp-service/         # whisper.cpp STT (C++, Vulkan/CPU)
│   ├── entrypoint.sh            # Downloads GGUF model from HuggingFace on first start
│   ├── Dockerfile               # CPU build
│   └── Dockerfile.vulkan        # Vulkan GPU build
├── qwen3-tts-service/           # Qwen3 TTS + voice cloning
├── qwen3-asr-service/           # Qwen3 ASR
├── parakeet-asr-service/        # Parakeet STT (NeMo), optional
├── canary-asr-service/          # Canary STT (NeMo), optional
├── chatterbox-tts-service/      # Chatterbox TTS + cloning, optional
├── magpie-tts-service/          # Magpie TTS (NVIDIA NeMo), optional
├── cohere-asr-service/          # Cohere Transcribe STT (transformers), optional
├── granite-asr-service/         # IBM Granite Speech STT (transformers), optional
├── vllm-asr-service/            # the STT candidates under vLLM (adapter + `vllm serve`), optional, built locally
│                                #   each service dir: app.py, Dockerfile (CUDA), Dockerfile.rocm where one exists
├── benchmarks/                  # German ASR evaluation (WER, latency, significance test)
├── scripts/                     # sync_openapi.py, plan_publish.py, check_no_skips.py, scripts/truenas/*
├── tests/                       # pytest suite (unit, config-drift and, opt-in, live-stack tests)
├── docs/                        # API reference, provider contracts, device matrix, TrueNAS guide, research
├── truenas/                     # TrueNAS custom catalog scaffold
├── settings/                    # What the web UI's Settings page saves (gitignored)
└── models/                      # Shared model storage (gitignored)
```

---

## Troubleshooting

### Health checks
`/health` says the process is up; `/ready` says it can serve a request (503 with a reason while the first model
is downloading or loading, or when the load failed). Run these on the Docker host: the backend ports are bound
to `127.0.0.1` unless `BACKEND_BIND_ADDR` says otherwise.
```bash
curl http://localhost:5000/ready    # PiperTTS (503 if no voice is installed)
curl http://localhost:5001/ready    # STT faster-whisper
curl http://localhost:5002/ready    # Qwen3-ASR
curl http://localhost:5004/ready    # Qwen3-TTS
curl http://localhost:5005/ready    # Parakeet-ASR (optional)
curl http://localhost:5006/ready    # Canary-ASR (optional)
curl http://localhost:5007/ready    # Chatterbox-TTS (optional)
curl http://localhost:5008/ready    # Magpie-TTS (optional)
curl http://localhost:5009/ready    # Cohere-ASR (optional)
curl http://localhost:5010/ready    # Granite-ASR (optional)
curl http://localhost:5011/ready    # vLLM-ASR (optional)
curl http://localhost:8080/ready    # Piper Training (names unwritable directories, a wrong PyTorch build, low disk)
curl http://localhost:5003/         # whisper-cpp (any HTTP response = up)
curl http://localhost:3000/health   # Frontend
curl http://localhost:3000/api/health   # every backend's state, as the UI shows it
```
Replace `/ready` with `/health` for the liveness view (what the Docker healthchecks use).

### Common issues

**CUDA not available in container**
```bash
# Verify NVIDIA Container Toolkit is installed
docker run --rm --gpus all nvidia/cuda:12-base nvidia-smi
# If this fails: install nvidia-container-toolkit and restart Docker
```

**ROCm: "No such file or directory: /dev/kfd"**
ROCm requires native Linux. Docker Desktop (WSL2 or Windows) does not expose `/dev/kfd`. Run on bare-metal Linux.

**Vulkan: "no such file or directory: /dev/dri"**
Docker Desktop's VM does not expose `/dev/dri`. Options:
- Use the CPU build (default, no overlay)
- Install Docker Engine directly inside WSL2 (not Docker Desktop)
- Run on native Linux

**Vulkan: "no suitable Vulkan device found"**
```bash
# Check inside the container:
docker exec <container> vulkaninfo --summary
# If empty: the GPU driver is not visible. Verify /dev/dri is mounted and
# the container user has access (render/video groups).
```

**STT translating instead of transcribing**
The `distil-large-v3` model is English-only — it outputs English regardless of the `language` parameter. Switch to `large-v3` or `medium` for multilingual transcription:
```bash
WHISPER_MODEL_SIZE=large-v3   # for stt-service
WHISPER_MODEL=large-v3        # for whisper-cpp
```

**No speech detected / audio rejected by VAD**
The Silero VAD filter can be too aggressive on short clips or compressed audio (webm/opus). Disable or tune it:
```
POST /transcribe
  vad_filter=false          # disable completely
  vad_threshold=0.3         # lower threshold (default: 0.5)
  no_speech_threshold=0.95  # raise silence tolerance (default: 0.6)
```

VAD parameter defaults (applied to all `/transcribe` and `/transcribe-stream` requests):

| Parameter | Default | Effect |
|-----------|---------|--------|
| `vad_filter` | `true` | Enable/disable VAD pre-filtering |
| `vad_threshold` | `0.5` | Speech probability threshold; lower = more permissive |
| `no_speech_threshold` | `0.6` | Segment-level silence threshold; raise to `0.95` for compressed/noisy audio |

For browser recordings (webm/opus), use `no_speech_threshold=0.95` to avoid false silence detection.

**Slow first start**
Models are downloaded on first launch, in the background: containers are healthy before they can serve, and
`/ready` (or the UI's status indicators) shows when a backend is done. Sizes:
- Whisper large-v3-turbo: ~1.6 GB (large-v3: ~3 GB)
- Qwen3-ASR-1.7B: ~3.5 GB
- Qwen3-TTS-0.6B: ~2.5 GB (the 1.7B variant: ~4.5 GB)

**"Backend unreachable" from another machine**
Backend ports are published on `127.0.0.1` only. Use the UI or the API on port 3000, which proxies every
backend; set `BACKEND_BIND_ADDR=0.0.0.0` only on a network you trust.

**Every request answers `403 Host ... is not allowed` (`host_not_allowed`)**
The gateway only answers to names that cannot be re-pointed by a third party: IP addresses, `localhost`,
`*.local`, `*.lan`, `*.internal`, `*.home.arpa` and single-label names. A real domain in front of a reverse
proxy, or a Tailscale MagicDNS name, has to be listed: open `http://<ip>:3000/settings` by IP address and add
it under Access (it works on the next request), or set `TRUSTED_HOSTS=voice.example.com`.

**Every button in the UI answers 403 behind a reverse proxy**
The proxy rewrites the `Host` header, so the UI's requests look cross-origin. Add the public URL under
Settings -> Access, or to `TRUSTED_ORIGINS` (and believe `X-Forwarded-Host`, `TRUST_PROXY_HEADERS=true`, only
if the proxy overwrites it). A proxy that passes `Host` through only needs its name as a host name.

**The UI asks for an API key, or answers 401**
`API_KEY` is set on the gateway, or the Settings page requires a key. The UI prompts once per browser tab and
keeps the key in `sessionStorage`; scripts send `Authorization: Bearer <key>`. There is no exemption for the UI.

**The Settings page saves nothing, or the admin key is lost**
Without `API_KEY` and before the first claim nobody may change settings: ask the page for a one-time code and
read it in `docker compose logs frontend-service` (the same recovers a lost admin key). A saved value that broke
something: Restore, or Back to the app YAML, under History & recovery, or delete `settings/gateway.json` (`.env`
applies from the next request). `ENABLE_SETTINGS_UI=false` makes the gateway ignore what the page saved.

**503 with `Retry-After`**
The service is at its limit rather than broken: too many uploads or `ffmpeg` conversions at the gateway
(`MAX_CONCURRENT_UPLOADS`, `MAX_CONCURRENT_FFMPEG`), or a full or timed-out queue at a model backend
(`ASR_MAX_QUEUE`, `TTS_MAX_QUEUE`, `*_QUEUE_TIMEOUT_S`). Retry after the delay; raise the limit only if the
hardware has room.

**Out of memory**
- Use a smaller model (`small`, `medium`)
- Lower the idle TTL (`MODEL_TTL`) so idle models give their memory back, or free one now with `POST /api/providers/<id>/unload`
- For Qwen3 on ROCm/APU: `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512` (set automatically in ROCm overlay)
- For training: reduce batch size

**Port conflicts**
Default ports: 3000, 5000-5010, 8080. Override with env vars: `FRONTEND_PORT`, `PIPER_TTS_PORT`, `STT_PORT`, `QWEN3_ASR_PORT`, `WHISPER_CPP_PORT`, `QWEN3_TTS_PORT`, `PARAKEET_ASR_PORT`, `CANARY_ASR_PORT`, `CHATTERBOX_TTS_PORT`, `MAGPIE_TTS_PORT`, `COHERE_ASR_PORT`, `GRANITE_ASR_PORT`, `TRAINING_PORT`.

---

## Local Development

The base `docker-compose.yml` runs from the built images (deployment-ready). For
development, add the `docker-compose.dev.yml` overlay, which bind-mounts service
source files so code changes apply on container restart — no rebuild needed:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml --profile all up -d
docker compose restart stt-service   # pick up an edited file
```

All processing is local. No data is sent to external services.

### Tests, lint and generated files

```bash
pip install -r tests/requirements.txt
pytest tests/                       # ~2 minutes; tests that need a running stack skip themselves
ruff check .                        # syntax errors and undefined names only (ruff.toml)
python scripts/sync_openapi.py      # regenerate the OpenAPI specs after changing a route or model
```

The suite is offline: the heavy dependencies (torch, NeMo, faster-whisper, librosa) are stubbed, so it needs
only the packages in `tests/requirements.txt`. Besides the unit tests it holds config-drift suites that fail
when compose, `.env.example`, the device presets, the Dockerfiles and the OpenAPI specs disagree with each
other (`REQUIRE_DRIFT_SUITES=1`, set in CI, turns a missing dependency into a failure instead of a skip). CI
(`.github/workflows/ci.yml`) runs them on Python 3.11 and 3.12 together with lint, `docker compose config` for
every overlay, actionlint and a JavaScript syntax check; shellcheck, hadolint, a dependency audit and the
training and browser suites report without failing the run. Images are published by
`.github/workflows/publish-images.yml` only after those checks pass: a `vX.Y.Z` tag publishes `X.Y.Z`, `X.Y` and
`latest`, a push to master publishes `latest`, and a manual run never touches `latest` or a version tag.

### Storage location

Persistent data (models, output, caches, training data) defaults to `./` under
the repo. Set `APP_DATA_DIR=/path/to/data` (e.g. a TrueNAS dataset) to relocate
everything with one variable; see `docs/truenas-deployment.md`.

---

## TrueNAS Deployment

Runs on TrueNAS SCALE 24.10 (Electric Eel) or newer as a **Custom App from prebuilt images**: no
clone and no build. All data lives in one dataset and only the web UI port (3000) is published;
the frontend proxies every backend call, live microphone transcription included.
**[`docs/truenas-installation-guide.md`](docs/truenas-installation-guide.md)** is the complete
guide (install, update, roll back, VRAM planning, troubleshooting).

### Install in 5 minutes

1. Create a dataset, for example `/mnt/tank/apps/tts-stt`.
2. Optional, in the TrueNAS shell: `scripts/truenas/preflight.sh --data-dir /mnt/tank/apps/tts-stt`
   checks Docker, the NVIDIA driver, VRAM, disk space and the port (the guide shows how to fetch
   the scripts without cloning the repository).
3. Apps → Discover Apps → Custom App → **Install via YAML**: paste
   [`docker-compose.truenas-app.yml`](docker-compose.truenas-app.yml), replace
   `${APP_DATA_DIR:?set dataset path}` (every occurrence) with your dataset path, install.
4. Open `http://<truenas-ip>:3000`. Models download in the background on the first start.

The images (`ghcr.io/steffenhebestreit/tts-stt-*`) are about 25 GB and TrueNAS aborts an Apps job
after 20 minutes: run `scripts/truenas/pull-images.sh` first on a slow link.

Most settings are then changed in the web UI, not in the YAML: **Settings** (the gear, or
`http://<truenas-ip>:3000/settings`) holds host names, API access and keys, which optional engines are
offered, the default engines and the gateway limits. They apply at once and are kept in the dataset, so
Edit, Update and Stop/Start keep them. The YAML keeps what needs a container to be recreated: the release,
the GPU, the port and the `profiles:` lines that install optional services.

### Updates

The compose file **pins a release** (`IMAGE_TAG`), so nothing changes until you change it.
`scripts/truenas/update-check.sh` is a read-only check that prints `UPDATE AVAILABLE` when a newer
release (or a newer image for a floating tag) is published. To update: snapshot the dataset,
change the release in the app's YAML, Save; to roll back, put the previous release back (data
folders are only added to). `IMAGE_TAG:-latest` with `PULL_POLICY:-always` follows the newest build
instead, and an optional `diun` service sends notifications only. Details are in the guide.

### Other routes

- **Settings file:** the same compose file with a `settings.env` on the dataset, so an update is
  one changed line ([`truenas/custom-app-include.yml`](truenas/custom-app-include.yml)). Not needed on
  TrueNAS now that most settings live in the web UI; it stays for running the file from a shell.
- **Custom catalog** (a form instead of YAML): [`truenas/tts-stt/`](truenas/tts-stt/) is a
  scaffold that TrueNAS cannot load as it stands, see [`truenas/README.md`](truenas/README.md).
- **Build from source** on the NAS with `docker-compose.truenas.yml`:
  [`docs/truenas-deployment.md`](docs/truenas-deployment.md).

### Requirements and sizing

- An NVIDIA driver that supports CUDA 12.8 for the GPU services (R570 or newer; RTX 50 series
  cards require it), installed from Apps → Settings → Install NVIDIA Drivers.
- The default set (Whisper `large-v3-turbo`, Qwen3-ASR, Qwen3-TTS 0.6B) is about 8 GB of VRAM
  resident; optional services add more (Canary, Parakeet, Cohere, Granite, Chatterbox, Magpie, training). Every GPU model is
  freed after `MODEL_TTL` seconds idle (300), so the sum need not fit at once. Budget against what
  `nvidia-smi` reports for your card; the per-service table is in the guide.
- Remote browser access needs nothing beyond port 3000 (`ALLOWED_ORIGINS` stays empty) as long as you
  open it by IP address, `*.local` or a plain name such as `truenas`. A real domain or a reverse proxy
  needs its name under Settings -> Access or in `TRUSTED_HOSTS` (and the proxy's URL, `TRUSTED_ORIGINS`, if
  it rewrites `Host`). The microphone from another machine needs HTTPS.

### Cleanup (optional)

Remove leftover XTTS cache from an earlier version, in the repository checkout (requires root):

```bash
sudo rm -rf cache/tts cache/xtts-cache   # ~3.6 GB
sudo rm -f models/<voice>.json models/<voice>.onnx  # old root-level export of a trained voice
```

## API

The stack is usable as a drop-in **OpenAI-compatible speech API** — point the official SDK at
the gateway and it works unchanged across every device:

```python
from openai import OpenAI
client = OpenAI(base_url="http://your-host:3000/v1", api_key="unused")  # a key if the gateway requires one
client.audio.transcriptions.create(model="whisper-1", file=open("audio.wav", "rb")).text
```

`POST /v1/audio/transcriptions` (json, text, verbose_json, srt, vtt) · `POST /v1/audio/speech` (mp3, wav, pcm) · `GET /v1/models`

The same request returns the same response shape whether the backend is whisper-cpp on an ARM
SBC or faster-whisper on a workstation GPU. Full reference, including the language-handling
rules that matter for German: **[`docs/api.md`](docs/api.md)**.

The richer project-native `/api/*` surface (segment timestamps, streaming TTS, voice training)
is unchanged and documented in [`docs/provider-contracts.md`](docs/provider-contracts.md).


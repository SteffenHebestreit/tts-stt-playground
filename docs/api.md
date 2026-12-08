# API reference

This project is used primarily as a speech API. There are two surfaces:

| Surface | For | Stability |
|---|---|---|
| **`/v1/*`** | OpenAI-compatible. Use this for anything new. | Follows the OpenAI spec |
| `/api/*` | The web UI's own contract. Richer, but project-specific. | Stable, additive |

Everything is served by the **frontend gateway on port 3000**. The backends are
reachable from the machine itself for `curl` and benchmarks, but not from the network — see
[Network exposure](#network-exposure-and-access-control).

The machine-readable specs are served by the gateway too: `/static/openapi/gateway.json` (the
gateway's own `/v1` and `/api` routes, i.e. this page, without the internal
[Settings API](#settings-api-internal)), and the backends' `stt.json`, `pipertts.json`
and `training.json`. They are generated from the
running apps (`scripts/sync_openapi.py`) and checked against them in CI, so they cannot describe
routes that do not exist.

---

## Network exposure and access control

**Ports.** `docker-compose.yml` publishes the gateway on `FRONTEND_BIND_ADDR:FRONTEND_PORT`
(default `0.0.0.0:3000`) and every backend on `BACKEND_BIND_ADDR` (default **`127.0.0.1`**). The
backends have no authentication, so by default they answer on the host's loopback only; the UI
never needs them, because the gateway proxies every call, the live microphone WebSocket included,
over the internal Docker network. Set `BACKEND_BIND_ADDR=0.0.0.0` only on a network you trust.
Services never reach each other through published ports.

**Backends are closed to browsers too.** Their `ALLOWED_ORIGINS` (compose: `BACKEND_ALLOWED_ORIGINS`)
is **empty by default = closed**: no CORS headers, and a state-changing request (`POST`, `PUT`,
`PATCH`, `DELETE`, and a WebSocket handshake) that carries an `Origin` header naming a different
host than the one it was addressed to gets **403**. Callers that send no `Origin` (the gateway,
`curl`, the benchmarks, other containers) are unaffected. It used to default to `*`, which let any
web page open in a browser that could reach a published backend port start a training job or unload
a model. Only if you call a published backend port from a browser page, list its origins there; `*`
must be written down and every service logs a warning for it. This is a check against
browser-borne requests, not authentication: anything that can reach the port and sends no `Origin`
is served.

**Browsers (gateway).** `ALLOWED_ORIGINS` is **empty by default**: the gateway answers its own
origin only, sends no CORS headers, and refuses a state-changing request (`POST`, `PUT`, `PATCH`,
`DELETE`) that carries a foreign `Origin` with **403** (`cross_origin_blocked`). "Own origin" means
the `Origin` matches the `Host` the request was addressed to. List origins to let other pages call
the API; `*` opens it to any page and is logged as a warning. Behind a reverse proxy that rewrites
the `Host` header, add the public URL to `TRUSTED_ORIGINS` (the symptom of forgetting it is a 403
on every button); set `TRUST_PROXY_HEADERS=true` only if the proxy overwrites `X-Forwarded-Host`.
Requests without an `Origin` header (curl, SDKs) are unaffected.

**Host header (DNS rebinding).** A web page that re-points its own DNS name at the gateway sends
`Host: evil.example` and `Origin: http://evil.example`, which agree, so the origin rule alone
cannot stop it. Every request must therefore address a name that belongs to the gateway or it is
refused with **403** (`host_not_allowed`) before any handler runs; the `/ws/stt` handshake is
refused the same way, before the upgrade completes (a bare 403 with no body, which a browser reports
as a failed connection). Accepted without
configuration: any IP address (`192.168.1.20`, `[::1]`, a Tailscale `100.x`), `localhost`,
`*.local`, `*.localdomain`, `*.lan`, `*.internal`, `*.home.arpa` and single-label names (`truenas`,
`frontend-service`). Any other name, such as a real domain in front of a reverse proxy or a
Tailscale MagicDNS name, goes into **`TRUSTED_HOSTS`** (comma separated, `*.` for a whole domain:
`TRUSTED_HOSTS=tts.example.com,*.tail1234.ts.net`; the hostnames of `TRUSTED_ORIGINS` count too),
or under Access in the [Settings page](#settings-api-internal), where it applies from the next
request. `ALLOWED_HOSTS=*` switches the check off and reads nothing else. With
`TRUST_PROXY_HEADERS=true` the name in `X-Forwarded-Host` is the one validated. A browser that
navigates to a refused name gets a short HTML page saying to open the UI by its IP address and add
the name under Settings -> Access; API callers get the JSON `detail`.

**API key.** Optional. With `API_KEY` set, or with "a key is required" switched on in the Settings
page, `/v1/*` needs `Authorization: Bearer <key>` and so does every state-changing `/api/*` call and
the `/ws/stt` upgrade. Besides `API_KEY`, the Settings page can create named keys (up to 32, each
revocable on its own, stored only as a SHA-256 digest); every one of them is accepted wherever
`API_KEY` is. A key's role decides only whether it may also change settings (admin) or not
(client). **There is no exemption for the bundled UI**: `Origin`, `Host` and `Sec-Fetch-Site` are
exactly what a rebinding page controls, so none of them proves who is calling. The UI asks for the
key once (a browser prompt) on the first `401`, keeps it in `sessionStorage` (this tab only) and
sends it on every later request; a refused key is dropped and asked for again. Reads
(`GET /api/...`), CORS preflights, `/health`, `/providers` and the pages stay open; a wrong or
missing key is **401** with `WWW-Authenticate: Bearer` (in the OpenAI envelope on `/v1`, code
`invalid_api_key`). The check compares SHA-256 digests in constant time, against every key.
`POST /api/auth/check` answers `204` when the caller may use the state-changing API and `401`
otherwise; the UI calls it before opening the live-transcription socket.

Browsers cannot set headers on a WebSocket handshake, so `/ws/stt` takes the key as a subprotocol
next to the real one: `new WebSocket(url, ["tts-stt.v1", "bearer." + base64url(key)])` (base64url,
no padding, UTF-8). The gateway echoes back only `tts-stt.v1`, never the credential; a script may
send `Authorization: Bearer <key>` on the upgrade request instead. A socket without a valid key is
accepted and immediately closed with code `1008` and reason `A valid API key is required`, so a page
can tell that from a dead server. The key is a shared secret, not user authentication: everyone who
has it can do everything, and over plain `http://` it crosses the network unencrypted. Put real
authentication and TLS in front of a port that untrusted people can reach.

**Limits.** Request bodies larger than `MAX_UPLOAD_MB` (default 512, sized for the UI's
multi-file training upload) get **413**, as do JSON bodies over 1 MiB; `/v1/audio/transcriptions`
takes at most 25 MB per file. Text fields for TTS and voice design are capped at `MAX_TTS_CHARS`
(default **5000**, 422 beyond it): keep it at or below the smallest text limit of the TTS backends
in use, since Qwen3-TTS, Chatterbox and Magpie accept 5000 and a larger value only turns the early `422`
into a `413` from the backend; a Piper-only deployment (backend limit 20000) can raise it. Each
backend also enforces its own limit; see [Limits per service](#limits-per-service). The Settings page
changes `MAX_UPLOAD_MB`, `MAX_TTS_CHARS`, `MAX_CONCURRENT_UPLOADS` and `MAX_CONCURRENT_FFMPEG` live;
the `422` for a long text keeps its exact shape (`string_too_long`, with the limit in force).

**Busy answers (503 + `Retry-After`).** Nothing queues without bound. Per gateway worker process,
`MAX_CONCURRENT_UPLOADS` (default 4) uploads are forwarded at once, and the next one is refused
with **503**, `Retry-After: 5` and `error.code: "server_busy"` on `/v1`, before its body is read;
JSON calls (at most 1 MiB) do not count. `MAX_CONCURRENT_FFMPEG` (default 4) bounds the `ffmpeg`
conversions behind `/v1/audio/speech` (`mp3`, resampled `pcm`); the next request gets **503** with
`Retry-After: 2`. The OpenAI SDKs retry a 503 on their own. The model backends bound their queue the
same way (see [Limits per service](#limits-per-service)): a request that finds no room, or waits
`ASR_QUEUE_TIMEOUT_S` / `TTS_QUEUE_TIMEOUT_S` (60 s) for its turn, is answered **503** with a
`Retry-After` instead of hanging. The gateway relays such a designed answer (a backend's 503 with a
numeric `Retry-After` and a one-line sentence, such as Magpie's "The service is busy: …" or an
out-of-memory message) as **503** with that sentence and that `Retry-After`: in `detail` on `/api/*`,
and on `/v1` as `error.code: "server_busy"`, which the SDKs retry. Any other backend 5xx keeps the
generic sentence and request id described under [Errors](#errors) (a 502 on `/v1`).

---

## Why `/v1` exists

The backend differs per device: the RK3588S and Strix Halo run `whisper-cpp`, the NVIDIA boxes
run `faster-whisper`. Those speak different native contracts.

**`/v1` makes that invisible.** The same request returns the same response shape on every device.
There is a test asserting exactly this (`tests/test_openai_v1_api.py::test_identical_shape_across_providers`) —
if it ever fails, this surface has lost the only property it exists for.

---

## Using it with an OpenAI client

No custom client needed. Point the official SDK at the gateway.

```python
from openai import OpenAI

client = OpenAI(base_url="http://your-host:3000/v1", api_key="unused")

with open("audio.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="whisper-1", file=f).text)

# de_DE-thorsten-medium is a Piper voice (DEFAULT_TTS_PROVIDER=piper); see "On voice" below.
speech = client.audio.speech.create(model="tts-1", voice="de_DE-thorsten-medium",
                                    input="Guten Tag.", response_format="wav")
speech.write_to_file("out.wav")
```

> `api_key` is required by the SDK itself — it raises at construction without one. The value is
> ignored unless the gateway was started with `API_KEY`, in which case pass that key. Without
> `API_KEY` there is no authentication: keep port 3000 on a network you trust.

```bash
curl http://your-host:3000/v1/audio/transcriptions \
  -F file=@audio.wav -F model=whisper-1 -F language=de

# a Piper voice again; with another DEFAULT_TTS_PROVIDER use one of its voices
curl http://your-host:3000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts-1","voice":"de_DE-thorsten-medium","input":"Guten Tag.","response_format":"mp3"}' \
  --output out.mp3
```

---

## `POST /v1/audio/transcriptions`

`multipart/form-data`.

| Field | Default | Notes |
|---|---|---|
| `file` | — | **Required.** Max 25 MB (413 `file_too_large`), must not be empty. |
| `model` | — | Accepted but **advisory** — this deployment serves whatever backend it has. Any string works. |
| `language` | auto-detect | ISO-639-1 (`de`, `en`, …). Omit or send `auto` to detect. |
| `prompt` | — | Forwarded as `initial_prompt` where the backend supports it: Whisper's initial prompt, and the keyword list (comma separated) of `granite-asr` when that is the default provider; on `vllm-asr` whatever its model takes (Granite's keywords, Qwen3-ASR's context, Whisper's prompt). Cohere-ASR ignores it with a warning. |
| `response_format` | `json` | `json`, `text`, `verbose_json`, `srt` or `vtt`. |
| `temperature` | `0` | Forwarded where supported. |
| `stream` | `false` | Accepted and ignored (spec-legal for `whisper-1`). |
| `timestamp_granularities[]` | `segment` | `word` adds `words` (`word`, `start`, `end`) to `verbose_json` when the provider times words: `cohere-asr` with Cohere Transcribe 2. Elsewhere there are segments only. Segments are always there. |

Any other spec field (`chunking_strategy`, `keywords`, `include`, …)
is **accepted and ignored** rather than rejected — the spec grows, and a 422 on an unrecognised
field breaks clients that send newer parameters harmlessly.

```jsonc
// response_format=json
{ "text": "guten tag" }

// response_format=verbose_json (segment fields abridged)
{ "task": "transcribe", "language": "de", "duration": 3.2, "text": "guten tag",
  "segments": [ { "id": 0, "start": 0.0, "end": 3.2, "text": "guten tag", "avg_logprob": -0.2, "no_speech_prob": 0.01 } ] }

// verbose_json with timestamp_granularities[]=word, from cohere-asr (Transcribe 2)
{ ..., "words": [ { "word": "guten", "start": 0.42, "end": 0.71 }, { "word": "tag", "start": 0.74, "end": 1.05 } ] }
```

`response_format=text`, `srt` and `vtt` return a **raw body**, not JSON (`text/plain;
charset=utf-8`). `verbose_json` fills the fields openai-python validates (`seek`, `tokens`,
`compression_ratio`, …) with neutral values where a backend cannot measure them. Segments come
from the backend; a backend that reports none gets one segment spanning the file. `diarized_json` is rejected (400 `unsupported_value`) rather
than silently downgraded, and an unknown value is 400 `invalid_value`.

**Which provider answered.** The response carries `X-Provider: <id>`. If the *default* provider
could not be reached at all (connection refused or timed out) and exactly one other STT provider is
healthy, the request is retried there once and the response also carries
`X-Provider-Fallback: <default>-><used>` (and a warning is logged), an error response too. When the
stand-in refuses the request (a language it cannot do, audio longer than its own cap), the answer is
**502** `server_error` naming it ("Transcription fallback 'canary' (the default 'whisper' is
unreachable) rejected the request: ..."), not the caller's 400/413: the default it stood in for was
never asked and may well accept the request once it is back, and the SDKs retry a 502. A backend that
answers with an error, or times out while working, is **not** retried: that would run the job twice.
`/api/stt` never falls back; it does what you asked.

**`/api/stt`** (the web UI's route) takes `provider`, `audio` and `language`, and `prompt`, which it
passes on as `initial_prompt` like `/v1` does, only when it is not empty (Whisper reads even an empty
string as a prompt), and `transcript_mode` (Cohere Transcribe 2's `verbatim` or `clean`), passed on
as it is when it is not empty. The answer is normalised to `text`, `segments`, `language` and
`duration`, plus `words` when the provider timed them.

**Cohere-ASR and Granite-ASR** (`cohere-asr`, `granite-asr`) cut a recording in its pauses into
pieces of at most `COHERE_ASR_CHUNK_S` / `GRANITE_ASR_CHUNK_S` seconds (30 by default) and each piece
is one segment, so `srt` and `vtt` from them are as precise as those pieces. Granite has no
timestamps of its own. Cohere Transcribe 2 (Cohere-ASR's default model) times every word itself:
its answer has `words`, and `verbose_json` too with `timestamp_granularities[]=word`; Cohere
Transcribe 03-2026 has none. Only what a voice activity detector calls speech reaches the model: a
file of silence or noise comes back with empty text and a warning. Their own `/transcribe` answer
adds `speech_seconds`, `chunks`, `truncated` and `warnings`, on Cohere `transcript_mode` (and takes a
`transcript_mode` field, **422** for a value other than `verbatim` or `clean`), and on Granite
`keywords` (how many were applied); Granite takes up to 2000 keywords in a `keywords` form field or
in `initial_prompt`, and answers **422** for more, or for one longer than 100 characters.

**vLLM-ASR** (`vllm-asr`) answers the same way, for the model `VLLM_ASR_MODEL` names: pieces of at
most `VLLM_ASR_CHUNK_S` (28) seconds, one segment each, sent to the engine all at once so vLLM
batches them with every other request's. `initial_prompt` becomes Granite's keywords, Qwen3-ASR's
context or Whisper's prompt; Cohere ignores it with a warning. Its answer adds `engine: "vllm"` and
`prompt_applied`.

---

## `POST /v1/audio/speech`

JSON body (**not** multipart).

| Field | Default | Notes |
|---|---|---|
| `model` | — | **Required** by the spec; advisory here. |
| `input` | — | **Required.** Max 4096 characters (400 `string_above_max_length`). |
| `voice` | — | **Required** by the spec. Goes to `DEFAULT_TTS_PROVIDER`; what it may be depends on that provider — see below. |
| `response_format` | `mp3` | `mp3`, `wav` or `pcm`. |
| `speed` | `1.0` | 0.25–4.0. |

Returns raw audio bytes: `audio/mpeg`, `audio/wav`, or headerless 16-bit mono PCM (`audio/pcm`).
The response carries `X-Provider`.

**On `voice`:** OpenAI's own spec is internally inconsistent here (its prose names 13 voices, its
`VoiceIdsShared` enum has 10, and the schema accepts any string), so the gateway never 404s on a voice
name and keeps no list of its own. OpenAI's placeholder names (`alloy`, `nova`, …) are recognised and
mean the provider's default voice; anything else goes to `DEFAULT_TTS_PROVIDER` as one of *its*
voices, and what happens to a name it does not have depends on that provider:

| `DEFAULT_TTS_PROVIDER` | Its voices | A name it does not have |
|---|---|---|
| `piper` (the default) | the installed voices, e.g. `de_DE-thorsten-medium` | another installed voice is picked by language (the service logs a warning) |
| `qwen3` | the built-in speakers of a CustomVoice model; a Base model has none (`/tts` answers `409` there, reported as `502`) | **400** listing the speakers |
| `magpie` | `Aria`, `Jason`, `John`, `Leo`, `Sofia` (any case) or `0` to `4` | **400** listing the speakers |
| `chatterbox` | none: `voice` is ignored and it speaks in its default voice | — |

List a provider's voices at `GET /api/providers/<id>/voices`. A backend's 400 reaches the caller as a
**400** `invalid_request_error` with the backend's sentence (see [Errors](#errors)).

**On `mp3`:** it is the spec default, and the TTS backends emit WAV, so the gateway transcodes with
ffmpeg (asynchronously, killed after 120 s). If ffmpeg is missing the endpoint returns **501**
naming `wav` as the alternative rather than silently returning a WAV labelled as MP3.

**On `pcm`:** raw 16-bit little-endian mono at **24 kHz**, which is what OpenAI documents and what
stock clients hard-code. Qwen3-TTS and Chatterbox already produce 24 kHz, so only the WAV header is
dropped (and stereo mixed down); Piper voices and Magpie (22050 or 16000 Hz) are resampled with `ffmpeg`, and
without it the endpoint answers **501** naming `wav`, as it does for `mp3`. `X-Sample-Rate` is
always `24000`. `wav` keeps the backend's own rate, which its header states.

**Concurrency.** `mp3` and resampled `pcm` each run one `ffmpeg` process; at most
`MAX_CONCURRENT_FFMPEG` (default 4) per gateway worker run at the same time, and the next request
gets **503** with `Retry-After: 2` and `error.code: "server_busy"`. `wav` and 24 kHz `pcm` need no
`ffmpeg` and are not limited by it.

---

## `GET /v1/models`

```jsonc
{ "object": "list",
  "data": [ { "id": "whisper-1", "object": "model", "created": 1677610602, "owned_by": "tts-stt" },
            { "id": "tts-1",     "object": "model", "created": 1677610602, "owned_by": "tts-stt" } ] }
```

`GET /v1/models/{id}` returns a single entry, or 404 (`model_not_found`) in the error envelope.

The ids are deliberately the classic OpenAI ones. Advertising `whisper-1` makes *ignoring* `stream`
and *honouring* `timestamp_granularities` both spec-legal, which matches this project's actual
capabilities (`word` where the provider times words, Cohere-ASR with Transcribe 2).

---

## Errors

Every `/v1` error uses the OpenAI envelope, because clients branch on these fields — including
framework errors (a missing `file`, `temperature=abc`, an unknown route, a wrong method, a crash),
which FastAPI would otherwise answer with `{"detail": …}`:

```jsonc
{ "error": { "message": "…", "type": "invalid_request_error", "param": "response_format", "code": "invalid_value" } }
```

| Status | `type` | Typical `code` |
|---|---|---|
| 400, 404, 413, 415, 422 | `invalid_request_error` | `invalid_value`, `unsupported_value`, `file_too_large`, `request_too_large`, `string_above_max_length`, `model_not_found` |
| 401 | `authentication_error` | `invalid_api_key` (with `WWW-Authenticate: Bearer`) |
| 403 | `permission_error` | `cross_origin_blocked`, `host_not_allowed` |
| 429 | `rate_limit_error` | — |
| 5xx | `server_error` | `server_busy` (503, with `Retry-After`) |

**A backend's error on `/v1`** is mapped onto this table, not passed through. A backend that refuses
the request is the caller's error: its **400** and **422** become **400** and its **413** stays
**413**, `invalid_request_error` with the backend's sentence (`Speech backend rejected the request:
Speaker 'x' is not available. …`, or `Transcription backend rejected the request: …`), which the SDKs
do not retry. A busy backend (**503** with `Retry-After`) is **503** `server_busy` with the same
`Retry-After`, which they do retry. Everything else is **502** `server_error` with a sentence and a
request id: a backend that cannot be reached or does not finish in time, a 5xx, a 401 or 403 on the
internal hop, Piper's 404 when it has no voice at all, and Qwen3's 409 for `/tts` on a Base model.

`/api/*` keeps FastAPI's `{"detail": …}`. A backend that fails is reported by name:
**503** when it cannot be reached or does not answer within its read timeout (the detail then says
it did not finish in time and may still be working), **502** when it answers 200 with something
that is not the JSON it promised, and any status a backend answers with (400, 409, 413, 422, 503, …)
is relayed. Path ids (`job_id`, `voice_id`) are restricted to `[A-Za-z0-9_-]{1,128}`; anything else
is 422 and never reaches a backend.

**Errors do not leak internals, and carry a request id.** A backend's error body and connection
errors contain file paths, tracebacks and internal URLs, so a client gets a status-appropriate
sentence plus a request id, and the detail goes to the gateway log under that id:

```jsonc
{ "detail": "The backend service failed to handle the request (HTTP 500). Request id: 3f9a1c2b7d4e." }
```

Quote the id to the operator (`docker compose logs frontend-service | grep 3f9a1c2b7d4e`). A backend
answer in the 4xx range that is one short line of prose (a validation message such as `text is 5001
characters; the limit is 5000`) still passes through, because the UI shows it; one that contains a
traceback, a filesystem path or a URL is treated like a 5xx. A backend's **503** that carries a
numeric `Retry-After` and such a one-line sentence (busy, out of memory) passes through as well,
together with that header; every other 5xx gets the generic sentence. The backends themselves answer
an unexpected failure with a generic message and a request id too; the Piper, Qwen3-TTS, Chatterbox and Magpie
services also put it in an `X-Request-ID` response header, and the exception text is in their log
under the same id.

**Statuses worth handling** (from the gateway, or relayed from a backend):

| Status | When |
|---|---|
| **401** | a key is required (`API_KEY` is set, or the Settings page requires one) and the request did not send a valid one (`WWW-Authenticate: Bearer`) |
| **403** | a foreign `Origin` on a state-changing request (`cross_origin_blocked`), or a `Host` the gateway does not accept (`host_not_allowed`, fix with `TRUSTED_HOSTS` or under Settings -> Access); on a backend port, a foreign `Origin` |
| **409** | Piper: an upload named like a built-in voice, or past `PIPER_MAX_CUSTOM_VOICES`; every model service: `/unload` while a request is in flight |
| **413** | a body, text or upload over a limit (see [Limits per service](#limits-per-service)), including a custom-voice total past `PIPER_MAX_CUSTOM_MB`, a recording longer than `PIPER_ANALYZE_MAX_SECONDS` and a reference clip longer than `QWEN3_TTS_REF_MAX_SECONDS` |
| **503** | no room: too many uploads or conversions at the gateway, a full or timed-out queue at a model backend, a second Piper voice upload while one is running; always with `Retry-After` when the service itself answers, and the gateway relays it with the service's sentence |

---

## Language handling

German is a hard requirement of this project, and language handling is where it is easiest to get
a plausible-looking wrong answer. Behaviours worth knowing:

**Auto-detection is backend-specific and the gateway normalises it.** whisper.cpp defaults to
English when no language is supplied, while faster-whisper rejects the literal string `auto`. The
gateway sends `auto` explicitly to the former and omits the field for the latter. Sending
`language=auto` therefore genuinely auto-detects on every device. `STT_DEFAULT_LANGUAGE` sets what
`stt-service` uses when a request names none (empty = detect); the web UI always sends `auto`, so
it affects API callers that omit the field.

**Unsupported languages are refused, not guessed.** `stt-service` answers 400 for an unknown
language code, Canary, Cohere-ASR, Granite-ASR and vLLM-ASR answer 422 for a language their model
cannot decode (Canary used to decode everything as German), and Qwen3-TTS answers 400. Canary and
Granite-ASR identify no language: `auto` and no language mean their `*_DEFAULT_LANGUAGE` (`de`), and
Granite-ASR says so in `warnings` when `auto` was sent. Cohere-ASR with Cohere Transcribe 2 (its
default model) passes an explicit `auto` on to the model, which transcribes the language it hears
without reporting which (`language` is then `null` in the answer); with 03-2026 it behaves like
Granite-ASR. vLLM-ASR does the same unless its model identifies languages (Qwen3-ASR): there an
explicit `auto` is passed on to the model, which answers in the language it hears (`language` is
then `null` in the answer). No language still means the `*_DEFAULT_LANGUAGE` everywhere.

**TTS defaults to German.** A request that names no language (or `auto`, in any capitalisation) is
spoken in `PIPER_DEFAULT_LANGUAGE` (`de`) after Piper has guessed German versus English from the
text (`PIPER_AUTO_DETECT`); Qwen3-TTS uses `QWEN3_DEFAULT_LANGUAGE` (`German`), Chatterbox
`CHATTERBOX_DEFAULT_LANGUAGE` (`de`), Magpie `MAGPIE_DEFAULT_LANGUAGE` (`de`; a language it cannot
speak is a `400` that lists the ones it can, never English with a `200`).

**A TTS voice that cannot serve the requested language is reported.** If you ask for German on a
deployment with no German voice, Piper substitutes another one. That is signalled rather than
silent:

| Header | Meaning |
|---|---|
| `X-Language-Requested` | What you asked for (`auto` for any spelling of auto, `invalid` for a value that is not a language tag) |
| `X-Language` | The language of the voice actually used |
| `X-Language-Fallback` | `true` if a substitution happened |

Set `PIPER_STRICT_LANGUAGE=true` to get a **400** listing the available languages instead.

### Which providers can actually detect language

Some backends expose a `/detect_language` route that always returns `null`. The registry reports
the truth in a machine-readable `language_detect` field:

| Provider | Detects? |
|---|---|
| `whisper` (faster-whisper) | yes |
| `qwen3-asr` | yes (from the first piece of the recording only, 30 s by default) |
| `whisper-cpp` | yes (via `language=auto`) |
| `parakeet` | **no** — route exists, always returns null |
| `canary` | **no** — no language identification at all |
| `cohere-asr` | yes with Cohere Transcribe 2 (the default; via `language=auto`, the language is not reported back); **no** with 03-2026, where the language is part of the model's prompt. The service's `/status` sets it |
| `granite-asr` | **no** — the 2b is told the language, the 470m TurboCTC only reports it |
| `vllm-asr` | **no** in the registry — with `Qwen/Qwen3-ASR-1.7B` an explicit `auto` is identified by the model, but the language is not reported back |

---

## Discovery and health

`GET /providers` returns the full registry: which backends this deployment has, their
capabilities, contracts and settings. Use it to find voice names and to check whether a capability
is present before relying on it.

The `canary` entry's language list follows the checkpoint the Canary service runs: the gateway reads
`supported_languages` from the service's `GET /status` (refreshed every five minutes), so
`CANARY_ASR_MODEL=nvidia/canary-1b-v2` shows 25 languages and the flash models four. While the
service cannot be reached the entry falls back to `de`, `en`, `es`, `fr` (asked again after 20
seconds), and after a first answer it keeps the last one. The `granite-asr` entry works the same
way: six languages with `granite-speech-5.0-2b`, seven (Italian added) with the 470m TurboCTC, and
`de`, `en`, `fr`, `ja`, `pt`, `es` while the service cannot be asked. So does `vllm-asr`, whose
languages are those of `VLLM_ASR_MODEL` (Granite's six, Cohere's 14, Qwen3-ASR's 28, the German
Whisper's one), shown as "vLLM (<model>, <languages>)". And so does `cohere-asr`, shown as "Cohere
Transcribe (<model>, 14 languages)", whose `/status` also says whether its model detects the
language: "Auto-Detect" leads the list and `language_detect` is `true` with Transcribe 2, neither
with 03-2026. An entry you replace through `PROVIDER_REGISTRY_JSON` is left as you wrote it.

`GET /health` on the gateway is liveness only (the Docker healthcheck).

`GET /api/health` probes every backend concurrently and reports `healthy`, `latency_ms`,
`model_resident` and `device` per provider. The result is reused for `HEALTH_CACHE_TTL` seconds
(default 2; 0 = always probe) and concurrent callers share one probe round.

> `model_resident: false` is **not** an error. Idle models are unloaded to free VRAM and the next
> request reloads them. See `*_MODEL_TTL` in [`.env.example`](../.env.example).

### `/health` versus `/ready` on the backends

Every model service answers two questions separately:

| | `GET /health` | `GET /ready` |
|---|---|---|
| Asks | Is the process alive? | Can it serve a request now? |
| While the first model download or load runs | 200 | **503** `{"ready": false, "reason": "loading"}` (with `Retry-After`) |
| After a failed load | 200 | **503** `{"ready": false, "reason": "load_failed", "detail": …}` |
| Model unloaded by the idle TTL | 200 | **200** — it will reload on the next request |
| Loads a model or waits for one | never | never |

The two model-less services answer `/ready` about their own preconditions instead: Piper is 503
(`problems`: no voice installed in the models directory, no `piper` binary, an output directory it
cannot write) and the training service is 503 with the list of what is wrong.

Docker healthchecks and `depends_on` use `/health` only: a first model download takes minutes and
optional backends may be absent, so gating on readiness would keep the gateway (and with it the
whole UI) down for as long as the slowest backend. Use `/ready` in setup scripts and operator
checks, for example `curl -fsS http://127.0.0.1:5001/ready` after `docker compose up`. The
training service's `/ready` names the things that usually break a first run: a data directory the
container cannot write, a PyTorch build without kernels for the GPU, and low disk. Backends whose
ports are published on loopback are reachable there; otherwise use `docker compose exec`.
`whisper-cpp` is the unmodified upstream server: it has no `/ready`, and its compose healthcheck
only requires an HTTP answer.

---

## Freeing VRAM on demand

`POST /api/providers/{provider}/unload` releases a model and its memory immediately. The idle TTL
already does this on its own schedule; this is for when you are about to run something else on the
same GPU and want the memory back now. The next request reloads transparently, so it is always safe
to call.

| Status | Meaning |
|---|---|
| `200` `{"unloaded": true, "reason": "ok"}` | Released |
| `200` `{"unloaded": false, "reason": "not_resident"}` | Already unloaded — not an error |
| `409` `{"reason": "busy", ...}` | A request is in flight (or a load is running). Retry when idle. |

The **409 is the point**. Freeing memory a running decode is still reading would crash the worker,
so every service refuses while a reference is outstanding rather than unloading and hoping. The
response carries the outstanding count (`model_refs`, or `inflight` on qwen3-tts) so you know
whether a retry is worthwhile. A client that disconnects mid-request no longer leaves a reference
behind that would answer 409 forever.

Supported where the provider lists the `model_unload` capability — currently `whisper`,
`qwen3-asr`, `qwen3` (TTS), `chatterbox`, `magpie`, `parakeet`, `canary`, `cohere-asr`,
`granite-asr` and `vllm-asr` (whose engine goes to sleep rather than away: 0.4-0.9 GB stay). Asking
any other provider
returns 400. The two that cannot: `piper` is CPU-only ONNX with no VRAM to reclaim, and
`whisper-cpp` is the upstream whisper-server binary with no Python layer to add a route to.

```bash
curl -X POST http://your-host:3000/api/providers/whisper/unload
```

On qwen3-tts this also clears a model selected via `/load_model`; the next request reloads whichever
model is currently desired, not the environment default. `POST /load_model` waits up to 180 s for
in-flight requests to drain before answering 409.

---

## Limits per service

Each backend bounds its own input and answers **413** beyond it. The variables are per service on
purpose (the container-side name `MAX_UPLOAD_MB` means something different in each), so compose
gives each its own host variable:

| Service | Upload | Length or text | Host variables |
|---|---|---|---|
| gateway | 512 MB body, 1 MiB JSON, 25 MB per `/v1` file | 5000 characters of TTS text (`422`) | `MAX_UPLOAD_MB`, `MAX_TTS_CHARS` |
| stt-service, qwen3-asr, parakeet, canary, cohere-asr, granite-asr, vllm-asr | 200 MB per file | 7200 s (stt, qwen3-asr, cohere-asr, granite-asr, vllm-asr) or 1500 s (NeMo) per recording | `ASR_MAX_UPLOAD_MB`, `ASR_MAX_AUDIO_SECONDS`, `NEMO_MAX_AUDIO_S` |
| piper-tts | 100 MB model upload, 25 MB analysed audio | 20000 characters; 600 s of analysed audio | `PIPER_MAX_UPLOAD_MB`, `PIPER_MAX_ANALYZE_UPLOAD_MB`, `PIPER_MAX_TEXT_CHARS`, `PIPER_ANALYZE_MAX_SECONDS` |
| piper-tts, uploaded voices | 20 voices, 2048 MB in total | a new voice has 30 s to load and answer a test request | `PIPER_MAX_CUSTOM_VOICES` (0 = no upload), `PIPER_MAX_CUSTOM_MB`, `PIPER_ONNX_VALIDATE_TIMEOUT_S` |
| qwen3-tts | 20 MB reference audio | 5000 characters; 60 s reference clip | `QWEN3_TTS_MAX_UPLOAD_MB`, `QWEN3_TTS_MAX_TEXT_CHARS`, `QWEN3_TTS_REF_MAX_SECONDS` |
| chatterbox | 20 MB reference audio | 5000 characters | `CHATTERBOX_MAX_UPLOAD_MB`, `CHATTERBOX_MAX_TEXT_CHARS` |
| magpie-tts | takes no uploads | 5000 characters | `MAGPIE_MAX_TEXT_CHARS` |
| piper-training | 500 MB per `/train` request | 1000 characters per segment | `TRAINING_MAX_UPLOAD_MB`, `TRAINING_MAX_TEXT_CHARS` |

The gateway's `MAX_TTS_CHARS` now defaults to the 5000 of Qwen3-TTS, Chatterbox and Magpie, so a text that
is too long for them is refused early and clearly (`422`) instead of after a round trip; with
Piper alone (20000) it can be raised, and if it is raised past a backend's own limit the backend's
`413` is relayed with its message. Chatterbox used to cut such audio off at about 40 s without
saying so. The upload limits bound what a service copies to disk and decodes: they are counted on
the bytes that actually arrive (a chunked upload or a lying `Content-Length` does not get past
them), and a duration limit is checked on the decoded audio, because a few MB of silent FLAC or
low-bitrate Opus decode to hours. Put a reverse-proxy limit in front if wire bytes matter.

### Concurrency and queues

A model is shared by every caller, so each service runs a fixed number of requests at once, lets a
bounded number wait, and turns the rest away with **503** and `Retry-After` rather than piling
them up until every client times out:

| Service | Runs at once | May wait | Waits at most | Host variables |
|---|---|---|---|---|
| gateway (per worker process) | 4 uploads, 4 `ffmpeg` conversions | nobody | not at all | `MAX_CONCURRENT_UPLOADS`, `MAX_CONCURRENT_FFMPEG` |
| qwen3-asr, parakeet, canary, cohere-asr, granite-asr | 1 | 4 x the concurrency (`0` = nobody waits) | 60 s | `ASR_MAX_CONCURRENCY`, `ASR_MAX_QUEUE`, `ASR_QUEUE_TIMEOUT_S` |
| vllm-asr | 32 requests, all their chunks at once (up to 256 chunk requests in flight; vLLM schedules what fits its KV cache) | 4 x the concurrency | 60 s | `VLLM_ASR_MAX_CONCURRENCY`, `VLLM_ASR_MAX_QUEUE`, `ASR_QUEUE_TIMEOUT_S`, `VLLM_ASR_MAX_PENDING_CHUNKS` |
| qwen3-tts, chatterbox, magpie | 1 | 4 x the concurrency (`0` = nobody waits) | 60 s | `TTS_MAX_CONCURRENCY`, `TTS_MAX_QUEUE`, `TTS_QUEUE_TIMEOUT_S` |
| piper-tts | half the CPU cores | any number, for `PIPER_TIMEOUT_S` | 60 s | `PIPER_MAX_CONCURRENCY`, `PIPER_TIMEOUT_S` |

For the ASR and TTS services at most `MAX_CONCURRENCY + MAX_QUEUE` requests are admitted; the next one
is refused at once, before any work is done, and one that waited its timeout without getting its turn
is refused the same way. The `*_MAX_QUEUE` variables are empty by default, which means four times the
concurrency (4 with the default of 1). A synthesis that itself runs longer than `PIPER_TIMEOUT_S` is
killed and answered `504`.

A caller that hangs up while `/api/tts` or `/v1/audio/speech` waits for a backend's answer makes the
gateway cancel its backend call, which closes its connection to the backend, and log that the caller
hung up; the gateway's own read timeout closes the connection the same way. Whether the work then
stops depends on the backend. Piper kills its synthesis process, and Magpie stops after the group of
sentences it is generating (a request still waiting for its turn leaves the queue at once). Qwen3-TTS,
and Chatterbox's non-streaming `/tts` (which `/v1/audio/speech` always uses), do not watch the
connection: they finish the generation for nobody and keep their generation slot until then, and a
request already waiting in their queue still runs when its turn comes, so a client's retry queues
behind the abandoned work. A streamed answer (Chatterbox on `/api/tts`) falls under Starlette's own
disconnect handling instead: Chatterbox stops after the sentence it is generating.

---

## Settings API (internal)

The Settings page (`/settings`, the gear in the web UI) talks to the gateway through
`/api/settings*`. These routes belong to the page, not to the public contract: they are left out of
the OpenAPI document and may change with the page. They are listed for operators and for scripting
a deployment.

**What it changes, and where it is kept.** The access settings (`TRUSTED_HOSTS`,
`TRUSTED_ORIGINS`, `TRUST_PROXY_HEADERS`, explicit `ALLOWED_ORIGINS`), API access and named keys,
which optional engines are offered (`ENABLE_*`, `ENABLE_TRAINING` included), the two
`DEFAULT_*_PROVIDER` and the four limits above. A saved value applies from the next request in
every gateway worker, with no restart, and is kept in `/app/settings`, which must be a bind mount
(`SETTINGS_DIR` in compose, `settings/` in the TrueNAS dataset): `gateway.json` holds only the values
changed in the page, `keys.json` the keys as SHA-256 digests. Per setting the order is: a name in
`SETTINGS_LOCKED_KEYS` (the environment wins) > a valid saved value > the environment > the built-in
default. `ENABLE_SETTINGS_UI=false`, or a file `SAFE-MODE` in the folder, makes the gateway ignore the
saved values; keys made in the page stay in force in every mode. Settings that need a container to
be recreated (ports, GPUs, images, `ALLOWED_HOSTS=*`, `ALLOWED_ORIGINS=*`, `API_KEY` itself) are not
in the page.

**Who may call it.** Every change needs an admin credential: `API_KEY` (an admin unless the page
made it a client) or an admin key made in the page. A deployment without either is *unclaimed*: its
`GET`s answer read-only, and the only write is the claim, which takes a one-time code that
`POST /api/settings/claim-code` prints to the gateway's log and nowhere else (valid 30 minutes, single
use; a wrong code costs no code anything and counts toward the limit per address below). The same
claim replaces a lost admin key, and the audit trail records it as a `recovery`. A `keys.json` that is
damaged or cannot be read leaves no admin key: every request but the claim is `403 keys_damaged`,
and a claim writes the file again (the damaged one is kept as `keys.json.damaged`).

**Request rules**, stricter than the rest of `/api`:

- The `Host` check always applies, even with `ALLOWED_HOSTS=*`.
- Once claimed, every request needs an admin key as `Authorization: Bearer <key>`, reads included:
  no key or a wrong one is `401` with `WWW-Authenticate: Bearer`, a client key `403
  admin_key_required`. Only failures are throttled: after ten wrong keys or codes from one address
  within 10 minutes, that address's further wrong ones are answered `429` with `Retry-After` (per
  gateway worker), while the right key, a request without a key and `claim-code` keep working (an
  address behind a proxy or NAT is many people). Unclaimed, a write other than the claim is `403
  not_claimed`.
- The key is checked again when a change is written: a key revoked, or `API_KEY` made a client,
  while the request was still on its way changes nothing (`401`, or `403 admin_key_required`).
- A changing request must come from the server's own origin or a `TRUSTED_ORIGINS` entry
  (`ALLOWED_ORIGINS` does not count, `null` neither: `403 cross_origin_blocked`); `Sec-Fetch-Site`,
  when sent, must be `same-origin` (`403 cross_site_blocked`); the body must be `application/json`
  (`415`), at most 64 KiB (`413`) and without duplicate names (`400 duplicate_key`), and it has to
  arrive within 10 seconds (`408 request_timeout`).
- `OPTIONS` is `403`. Every answer carries `Cache-Control: no-store` and never an `Access-Control-*`
  header, whatever `ALLOWED_ORIGINS` says.
- Errors are `{"detail": "...", "code": "..."}` plus, where it applies, `errors` per field (`400
  invalid_input`), `warnings` (`409 needs_confirmation`) or the current `revision` (`409
  revision_conflict`). Nothing secret is ever echoed.

| Method and path | Body | Answer |
|---|---|---|
| `GET /api/settings` | - | Every setting: the value in force, where it comes from (`default`, `yaml`, `saved`, `locked`), the YAML value, bounds and help; `revision` and `keys_revision`; the keys (name, role, hint, never the key or its digest); banners; the last 20 versions |
| `PUT /api/settings` | `{base_revision, set: {KEY: value}, reset: [KEY], acknowledge: ["KEY:warning_id"], dry_run}` | `200 {revision, changed, written, confirm, warnings, ...}`. `409 would_lock_out` when the change would refuse the request's own `Host`, `X-Forwarded-Host` or `Origin`; `409 needs_confirmation` with the warnings to acknowledge (a `dry_run` lists them with `200`); `409 revision_conflict`; `403 locked_by_deployment` for a locked setting or an engine `PROVIDER_REGISTRY_JSON` defines; `409 settings_not_mounted` without the bind mount |
| `POST /api/settings/confirm` | `{revision}` | Keeps a change of `TRUSTED_ORIGINS` or `TRUST_PROXY_HEADERS`. Such a change is live at once and undone after 60 seconds unless confirmed; the page confirms through the new rules by itself |
| `POST /api/settings/restore` | `{history_id, base_revision}` | Brings an earlier version back; the same checks as `PUT` |
| `POST /api/settings/discard` | `{base_revision}` | Back to the environment's values; the discarded version stays in the history |
| `GET /api/settings/engines` | - | Each optional engine as `running`, `not_reachable` or `not_installed`, with how to install it (probed within 4 s, cached 30 s) |
| `PUT /api/settings/access` | `{base_revision: keys_revision, require_key, deployment_key_role}` | Open or a key required; `API_KEY` as `admin` or `client`. `require_key: false` is refused while `API_KEY` is set, and `API_KEY` cannot make itself a client |
| `POST /api/settings/keys` | `{name, role, key}` | `201 {id, name, role, hint, created_at}`. The caller makes the key: `tts_` and 43 base64url characters (32 random bytes); the gateway keeps its SHA-256 only. The names the audit trail uses for other credentials (`deployment key`, `one-time code`, `auto-revert`) are refused |
| `DELETE /api/settings/keys/{id}` | - | Revokes the key; `409 last_admin_credential` for the last admin credential |
| `POST /api/settings/claim-code` | `{}` | `202`; the code is in the gateway's log (`docker compose logs frontend-service`; TrueNAS: Workloads -> frontend-service -> View Logs) |
| `POST /api/settings/claim` | `{code, name, key, require_key}` | `201`: an admin key made with the one-time code; `403 invalid_code` for a wrong one |

Every save, key change, claim or recovery and automatic undo, and refusals such as a wrong key or
code or a change that would lock its caller out, are recorded in `audit.jsonl` next to the settings
and in the gateway's log (logger `tts_stt.settings.audit`), without a key, a code or a digest, with
the name of the key and its id (`yaml:API_KEY` for `API_KEY`). Refusals anyone can cause without an
admin key (a foreign `Origin` or `Sec-Fetch-Site`, a change to an unclaimed server, a client key)
go to the gateway's log only, at most once a minute per address and kind, so that they cannot push
that record out of its files.

---

## Not implemented

Deliberately, because no mainstream client exercises them — the research checked
openai-python, openai-node, LangChain, Home Assistant and Open WebUI:

`timestamp_granularities[]=word` on providers that do not time words (all but Cohere-ASR with
Transcribe 2), `POST /v1/audio/translations`, `opus`/`aac`/`flac` speech output, `stream=true`,
`stream_format=sse`, diarization, and token `usage` accounting.

The `/api/*` surface still offers **segment timestamps** (`/api/stt`) and **streaming TTS**
(`/api/tts` against a provider declaring `tts_stream`) if you need them today.

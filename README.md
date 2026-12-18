# indic-stt

Local speech-to-text for PaisaVoice, the STT counterpart to `voxi-lite/` (TTS).

- **Model:** AI4Bharat IndicConformer-600M-multilingual (MIT), the community **int8 ONNX** copy
  [`yashwork-byte/indic-conformer-600m-int8-onnx`](https://huggingface.co/yashwork-byte/indic-conformer-600m-int8-onnx)
  (0.77 GB download, ~1.2 GB RAM). 22 Indian languages; Hindi/Hinglish come back in Devanagari.
- **Server:** `server.py` (FastAPI). It re-implements the model's inference steps (TorchScript
  log-mel preprocessor → ONNX encoder → CTC greedy decode) and does **not** run the Python code
  shipped in the model repo (`model_onnx.py` etc. are downloaded but unused).
- **Used by:** the orchestrator's `POST /v1/stt/transcribe` (provider `indic`), which the
  LLM Playground's **Speak** button calls.

## Setup (once)

From the `paisa-voice/` folder:

```bash
uv venv -p 3.11 .venv-stt
VIRTUAL_ENV=$PWD/.venv-stt uv pip install -r indic-stt/requirements.txt
.venv-stt/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('yashwork-byte/indic-conformer-600m-int8-onnx', local_dir='indic-stt/model')"
```

`./start-all.sh` then starts it on `http://127.0.0.1:8070` and waits for `/health`.

## API

| | |
|---|---|
| `GET /health` | `{"status": "ok", "languages": [...]}` — no key needed |
| `POST /v1/stt?lang=hi` | Body is the audio. `Content-Type: audio/wav` (any-rate PCM WAV) or `audio/basic` (raw μ-law 8 kHz, phone audio). Returns `{"text", "lang", "audio_s", "latency_ms"}`. Max 60 s per request. |

Auth: if `STT_API_KEY` is set, send `X-API-Key: KEY` or `Authorization: Bearer KEY`.

| Env | Default | |
|---|---|---|
| `STT_API_KEY` | (none) | Required key for `/v1/*` |
| `STT_THREADS` | `6` | CPU threads |
| `STT_MODEL_DIR` | `./model` | Model folder |

## Measured on this Mac (M5), 2026-12-09

Synthetic voxi speech, 2–4 s utterances: transcribed in 56–236 ms, either as 16 kHz WAV or
8 kHz μ-law. Hindi sentences were transcribed correctly apart from spelling variants
(e.g. "ई एम आई" for "ईएमआई"); Hinglish ("Aapka loan approve ho gaya hai…") came back
correctly in Devanagari. Real callers on phone lines will be harder — published results on
telephone-quality Hindi (Gramvaani) are ~24–28% word error rate.

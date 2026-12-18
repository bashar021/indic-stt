"""Indic STT — a small local speech-to-text service for PaisaVoice.

Model: AI4Bharat IndicConformer-600M-multilingual (MIT), int8-quantized ONNX copy from
huggingface.co/yashwork-byte/indic-conformer-600m-int8-onnx, stored in ./model/.
This server re-implements that repo's inference steps (TorchScript log-mel preprocessor ->
ONNX encoder -> CTC decoder -> per-language vocab) so none of the repo's Python is run.

    uvicorn server:app --host 127.0.0.1 --port 8070

Endpoints
    GET  /health                       -> {"status": "ok", ...}  (no key needed)
    POST /v1/stt?lang=hi               body = audio; returns {"text", "lang", "audio_s", "latency_ms"}
         Content-Type: audio/wav       any-rate PCM WAV (browser mic), mono or stereo
         Content-Type: audio/basic     raw G.711 mu-law, 8 kHz mono (phone-call audio)

Env
    STT_API_KEY   if set, /v1/* needs "X-API-Key: KEY" or "Authorization: Bearer KEY"
    STT_THREADS   CPU threads for ONNX Runtime (default 6)
    STT_MODEL_DIR model folder (default ./model)
"""
from __future__ import annotations

import asyncio
import hmac
import io
import json
import os
import threading
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torchaudio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

SAMPLE_RATE = 16000
BLANK_ID = 256
MAX_AUDIO_S = 60.0

MODEL_DIR = Path(os.environ.get("STT_MODEL_DIR", Path(__file__).parent / "model")) / "assets"
API_KEY = os.environ.get("STT_API_KEY") or None
THREADS = int(os.environ.get("STT_THREADS", "6"))


# ---------------------------------------------------------------- audio decoding

def _mulaw_table() -> np.ndarray:
    u = ~np.arange(256, dtype=np.int32) & 0xFF
    sign = np.where(u & 0x80, -1.0, 1.0)
    exponent = (u >> 4) & 0x07
    mantissa = u & 0x0F
    return (sign * ((((mantissa << 3) + 0x84) << exponent) - 0x84) / 32768.0).astype(np.float32)


_MULAW = _mulaw_table()


def decode_mulaw(data: bytes) -> tuple[np.ndarray, int]:
    return _MULAW[np.frombuffer(data, dtype=np.uint8)], 8000


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data)) as w:
        sr, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV sample width {width * 8} bits")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def to_16k(x: np.ndarray, sr: int) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
    if sr != SAMPLE_RATE:
        t = torchaudio.functional.resample(t, sr, SAMPLE_RATE)
    return t


# ---------------------------------------------------------------- model

class IndicConformer:
    def __init__(self, folder: Path, threads: int):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        cpu = ["CPUExecutionProvider"]
        torch.set_num_threads(threads)
        self.preprocessor = torch.jit.load(str(folder / "preprocessor.ts"), map_location="cpu")
        self.encoder = ort.InferenceSession(str(folder / "encoder.onnx"), opts, providers=cpu)
        self.ctc = ort.InferenceSession(str(folder / "ctc_decoder.onnx"), opts, providers=cpu)
        self.vocab = json.loads((folder / "vocab.json").read_text())
        self.masks = json.loads((folder / "language_masks.json").read_text())
        self.lock = threading.Lock()   # one utterance at a time keeps memory flat

    @property
    def languages(self) -> list[str]:
        return sorted(self.vocab)

    def transcribe(self, wav16k: torch.Tensor, lang: str) -> str:
        with self.lock, torch.inference_mode():
            feats, length = self.preprocessor(input_signal=wav16k,
                                              length=torch.tensor([wav16k.shape[-1]]))
            enc, _ = self.encoder.run(["outputs", "encoded_lengths"],
                                      {"audio_signal": feats.numpy(), "length": length.numpy()})
            logprobs = self.ctc.run(["logprobs"], {"encoder_output": enc})[0]
        ids = logprobs[0][:, self.masks[lang]].argmax(axis=-1)
        keep = np.concatenate(([True], ids[1:] != ids[:-1]))     # CTC: collapse repeats
        vocab = self.vocab[lang]
        text = "".join(vocab[i] for i in ids[keep] if i != BLANK_ID)
        return text.replace("▁", " ").strip()


# ---------------------------------------------------------------- app

app = FastAPI(title="Indic STT")
_model: IndicConformer | None = None


@app.on_event("startup")
def _load() -> None:
    global _model
    _model = IndicConformer(MODEL_DIR, THREADS)
    # Warm the kernels once so the first real request isn't slow.
    _model.transcribe(torch.zeros(1, SAMPLE_RATE), "hi")


def _authorized(request: Request) -> bool:
    if not API_KEY:
        return True
    given = request.headers.get("x-api-key") or ""
    auth = request.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        given = given or auth[7:]
    return hmac.compare_digest(given.encode(), API_KEY.encode())


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


@app.get("/health")
def health():
    return {"status": "ok" if _model else "loading", "model": "indic-conformer-600m-int8",
            "languages": _model.languages if _model else []}


@app.post("/v1/stt")
async def stt(request: Request, lang: str = "hi"):
    if not _authorized(request):
        return _error(401, "UNAUTHORIZED", "missing or wrong API key")
    if _model is None:
        return _error(503, "LOADING", "model still loading")
    if lang not in _model.vocab:
        return _error(422, "VALIDATION_ERROR", f"unsupported lang {lang!r}; use one of {_model.languages}")
    body = await request.body()
    if not body:
        return _error(422, "VALIDATION_ERROR", "empty audio body")

    ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    try:
        if ctype in ("audio/basic", "audio/mulaw", "audio/x-mulaw"):
            x, sr = decode_mulaw(body)
        else:
            x, sr = decode_wav(body)
    except Exception as exc:
        return _error(422, "BAD_AUDIO", f"could not decode audio: {exc}")

    audio_s = len(x) / sr
    if audio_s > MAX_AUDIO_S:
        return _error(413, "TOO_LONG", f"audio is {audio_s:.1f}s; max {MAX_AUDIO_S:.0f}s per request")
    if audio_s < 0.1:
        return {"text": "", "lang": lang, "audio_s": round(audio_s, 3), "latency_ms": 0}

    t0 = time.monotonic()
    text = await asyncio.to_thread(_model.transcribe, to_16k(x, sr), lang)
    latency_ms = round((time.monotonic() - t0) * 1000)
    print(json.dumps({"event": "stt", "lang": lang, "format": ctype or "wav", "sample_rate": sr,
                      "audio_s": round(audio_s, 2), "latency_ms": latency_ms, "chars": len(text)}),
          flush=True)
    return {"text": text, "lang": lang, "audio_s": round(audio_s, 3), "latency_ms": latency_ms}

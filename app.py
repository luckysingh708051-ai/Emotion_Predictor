"""FastAPI backend for the Emotion Predictor web UI (lightweight NumPy inference)."""

from __future__ import annotations

import json
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "model_weights.npz"
METADATA_PATH = BASE_DIR / "model_metadata.json"
TOKENIZER_PATH = BASE_DIR / "tokenizer.json"
STATIC_DIR = BASE_DIR / "static"

MAX_SEQUENCE_LENGTH = 50
PADDING_MODE = "post"
TRUNCATING_MODE = "post"
MAX_BATCH_SIZE = 100

# Standard dair-ai/emotion class index mapping (verified via test probes against
# BiGRU_Model.keras; tokenizer document_count=16000 matches the training split).
EMOTION_CLASSES: list[dict[str, Any]] = [
    {"id": 0, "key": "sadness", "label": "Sadness", "description": "Grief, disappointment, loneliness, or low mood"},
    {"id": 1, "key": "joy", "label": "Joy", "description": "Happiness, excitement, relief, or contentment"},
    {"id": 2, "key": "love", "label": "Love", "description": "Affection, warmth, tenderness, or devotion"},
    {"id": 3, "key": "anger", "label": "Anger", "description": "Frustration, irritation, resentment, or outrage"},
    {"id": 4, "key": "fear", "label": "Fear", "description": "Anxiety, worry, nervousness, or dread"},
    {"id": 5, "key": "surprise", "label": "Surprise", "description": "Astonishment, shock, or unexpected discovery"},
]

APOSTROPHE_RE = re.compile(r"['’‘`]")


def _text_to_word_sequence(
    input_text: str,
    filters: str,
    lower: bool = True,
    split: str = " ",
) -> list[str]:
    """Match keras.src.legacy.preprocessing.text.text_to_word_sequence exactly."""
    if lower:
        input_text = input_text.lower()
    translate_map = str.maketrans({c: split for c in filters})
    input_text = input_text.translate(translate_map)
    return [tok for tok in input_text.split(split) if tok]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def _gru_layer(
    x: np.ndarray,
    kernel: np.ndarray,
    recurrent_kernel: np.ndarray,
    bias: np.ndarray,
    *,
    return_sequences: bool,
    go_backwards: bool,
) -> np.ndarray:
    """Keras GRU(reset_after=True, activation='tanh', recurrent_activation='sigmoid')."""
    batch_size, seq_len, _ = x.shape
    units = recurrent_kernel.shape[0]
    if go_backwards:
        x = x[:, ::-1, :]

    b_in = bias[0]
    b_rec = bias[1]

    x_proj = x @ kernel + b_in
    x_z = x_proj[:, :, :units]
    x_r = x_proj[:, :, units : 2 * units]
    x_h = x_proj[:, :, 2 * units :]

    h = np.zeros((batch_size, units), dtype=np.float32)
    outputs = np.empty((batch_size, seq_len, units), dtype=np.float32) if return_sequences else None

    for t in range(seq_len):
        rec_proj = h @ recurrent_kernel + b_rec
        z = _sigmoid(x_z[:, t, :] + rec_proj[:, :units])
        r = _sigmoid(x_r[:, t, :] + rec_proj[:, units : 2 * units])
        hh = np.tanh(x_h[:, t, :] + r * rec_proj[:, 2 * units :])
        h = z * h + (1.0 - z) * hh
        if return_sequences:
            outputs[:, t, :] = h

    if return_sequences:
        assert outputs is not None
        return outputs
    return h


def _pad_sequences_post(sequences: list[list[int]], maxlen: int) -> np.ndarray:
    padded = np.zeros((len(sequences), maxlen), dtype=np.int32)
    for idx, seq in enumerate(sequences):
        if seq:
            clipped = seq[:maxlen]
            padded[idx, : len(clipped)] = clipped
    return padded


class NumPyBiGRUPredictor:
    """Zero-TensorFlow forward pass matching BiGRU_Model.keras."""

    def __init__(self, weights_path: Path) -> None:
        with np.load(weights_path) as data:
            self.weights = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}

    def predict(self, padded_ids: np.ndarray) -> np.ndarray:
        x = self.weights["embedding"][padded_ids]

        fwd1 = _gru_layer(
            x,
            self.weights["bigru1_fwd_kernel"],
            self.weights["bigru1_fwd_recurrent"],
            self.weights["bigru1_fwd_bias"],
            return_sequences=True,
            go_backwards=False,
        )
        bwd1 = _gru_layer(
            x,
            self.weights["bigru1_bwd_kernel"],
            self.weights["bigru1_bwd_recurrent"],
            self.weights["bigru1_bwd_bias"],
            return_sequences=True,
            go_backwards=True,
        )[:, ::-1, :]
        h1 = np.concatenate([fwd1, bwd1], axis=-1)

        fwd2 = _gru_layer(
            h1,
            self.weights["bigru2_fwd_kernel"],
            self.weights["bigru2_fwd_recurrent"],
            self.weights["bigru2_fwd_bias"],
            return_sequences=False,
            go_backwards=False,
        )
        bwd2 = _gru_layer(
            h1,
            self.weights["bigru2_bwd_kernel"],
            self.weights["bigru2_bwd_recurrent"],
            self.weights["bigru2_bwd_bias"],
            return_sequences=False,
            go_backwards=True,
        )
        h2 = np.concatenate([fwd2, bwd2], axis=-1)

        logits = h2 @ self.weights["dense_kernel"] + self.weights["dense_bias"]
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp = np.exp(shifted)
        return exp / np.sum(exp, axis=-1, keepdims=True)


class PredictorState:
    def __init__(self) -> None:
        self.model: NumPyBiGRUPredictor | None = None
        self.tokenizer: dict[str, Any] = {}
        self.word_index: dict[str, int] = {}
        self.model_info: dict[str, Any] = {}
        self.oov_index: int = 1
        self.num_words: int = 10000
        self.ready: bool = False
        self.load_error: str | None = None

    def load(self) -> None:
        try:
            for path in (WEIGHTS_PATH, METADATA_PATH, TOKENIZER_PATH):
                if not path.exists():
                    raise FileNotFoundError(f"Required artifact not found: {path}")

            meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            self.tokenizer = json.loads(TOKENIZER_PATH.read_text(encoding="utf-8"))
            self.word_index = self.tokenizer["word_index"]
            self.num_words = int(self.tokenizer.get("num_words") or (len(self.word_index) + 1))
            oov_tok = self.tokenizer.get("oov_token")
            self.oov_index = int(self.word_index.get(oov_tok, 1)) if oov_tok else 1

            self.model = NumPyBiGRUPredictor(WEIGHTS_PATH)

            self.model_info = {
                "model_file": WEIGHTS_PATH.name,
                "model_size_mb": round(WEIGHTS_PATH.stat().st_size / (1024 * 1024), 2),
                "tokenizer_file": TOKENIZER_PATH.name,
                "tokenizer_size_kb": round(TOKENIZER_PATH.stat().st_size / 1024, 1),
                "runtime": "NumPy (TensorFlow-free inference)",
                "keras_version": meta.get("keras_version"),
                "date_saved": meta.get("date_saved"),
                "model_class": meta.get("model_class"),
                "total_params": int(meta.get("total_params", 0)),
                "input_shape": [None, MAX_SEQUENCE_LENGTH],
                "output_shape": [None, len(EMOTION_CLASSES)],
                "max_sequence_length": MAX_SEQUENCE_LENGTH,
                "padding": PADDING_MODE,
                "truncating": TRUNCATING_MODE,
                "compile_loss": meta.get("compile_loss"),
                "compile_metrics": meta.get("compile_metrics"),
                "layers": meta.get("layers", []),
                "tokenizer": {
                    "class": self.tokenizer.get("class", "Tokenizer"),
                    "document_count": int(self.tokenizer.get("document_count", 0)),
                    "total_vocab_size": len(self.word_index),
                    "effective_vocab_size": self.num_words,
                    "oov_token": oov_tok,
                    "lower": bool(self.tokenizer.get("lower", True)),
                    "filters": self.tokenizer.get("filters", ""),
                    "split": self.tokenizer.get("split", " "),
                },
                "classes": EMOTION_CLASSES,
                "label_note": (
                    "No separate label encoder file was found in the project directory. "
                    "The 6 class indices follow the standard dair-ai/emotion mapping "
                    "(matching the 16,000-document tokenizer) and were verified with probe sentences."
                ),
            }

            # Warm up once
            self.model.predict(np.zeros((1, MAX_SEQUENCE_LENGTH), dtype=np.int32))
            self.ready = True
            self.load_error = None
        except Exception as exc:  # pragma: no cover - surfaced via /api/health
            self.ready = False
            self.load_error = str(exc)
            raise

    def preprocess_text(self, text: str, normalize_contractions: bool = True) -> str:
        cleaned = text.strip()
        if normalize_contractions:
            cleaned = APOSTROPHE_RE.sub("", cleaned)
        return cleaned

    def tokenize_with_breakdown(self, cleaned_text: str) -> tuple[list[int], dict[str, Any]]:
        raw_words = _text_to_word_sequence(
            cleaned_text,
            filters=self.tokenizer.get("filters", ""),
            lower=bool(self.tokenizer.get("lower", True)),
            split=self.tokenizer.get("split", " "),
        )

        sequence: list[int] = []
        tokens_info: list[dict[str, Any]] = []
        known_count = 0
        oov_count = 0

        for idx, word in enumerate(raw_words):
            raw_id = self.word_index.get(word)
            is_known = raw_id is not None and raw_id < self.num_words and raw_id != self.oov_index
            token_id = int(raw_id) if is_known else self.oov_index
            is_truncated = idx >= MAX_SEQUENCE_LENGTH

            if is_known:
                known_count += 1
                status = "truncated_known" if is_truncated else "known"
            else:
                oov_count += 1
                status = "truncated_oov" if is_truncated else "oov"

            if not is_truncated:
                sequence.append(token_id)

            tokens_info.append(
                {
                    "word": word,
                    "token_id": token_id if is_known else None,
                    "status": status,
                    "truncated": is_truncated,
                }
            )

        total = len(raw_words)
        used_slots = min(total, MAX_SEQUENCE_LENGTH)
        truncated_count = max(0, total - MAX_SEQUENCE_LENGTH)
        coverage = round((known_count / total) * 100, 1) if total > 0 else 0.0

        meta = {
            "total_tokens": total,
            "used_slots": used_slots,
            "max_slots": MAX_SEQUENCE_LENGTH,
            "padding_slots": MAX_SEQUENCE_LENGTH - used_slots,
            "known_count": known_count,
            "oov_count": oov_count,
            "truncated_count": truncated_count,
            "coverage_pct": coverage,
            "tokens": tokens_info[:120],
            "tokens_clipped": len(tokens_info) > 120,
        }
        return sequence, meta

    def predict_batch(self, texts: list[str], normalize_contractions: bool = True) -> dict[str, Any]:
        assert self.model is not None
        start = time.perf_counter()
        cleaned_texts = [self.preprocess_text(t, normalize_contractions) for t in texts]
        sequences = []
        token_metas = []
        for cleaned in cleaned_texts:
            seq, meta = self.tokenize_with_breakdown(cleaned)
            sequences.append(seq)
            token_metas.append(meta)

        padded = _pad_sequences_post(sequences, maxlen=MAX_SEQUENCE_LENGTH)
        probs_batch = self.model.predict(padded)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        results = []
        for original, cleaned, probs, tmeta in zip(texts, cleaned_texts, probs_batch, token_metas):
            probs_list = [float(p) for p in probs]
            scored = [
                {
                    **cls,
                    "probability": round(probs_list[cls["id"]], 6),
                    "percent": round(probs_list[cls["id"]] * 100, 2),
                }
                for cls in EMOTION_CLASSES
            ]
            sorted_scored = sorted(scored, key=lambda x: x["probability"], reverse=True)
            top = sorted_scored[0]
            second = sorted_scored[1]
            margin = round((top["probability"] - second["probability"]) * 100, 2)

            if top["probability"] >= 0.75:
                certainty = "High"
            elif top["probability"] >= 0.45:
                certainty = "Moderate"
            else:
                certainty = "Low"

            results.append(
                {
                    "text": original,
                    "processed_text": cleaned,
                    "predicted_emotion": top["key"],
                    "predicted_label": top["label"],
                    "predicted_id": top["id"],
                    "confidence": top["percent"],
                    "probability": top["probability"],
                    "certainty": certainty,
                    "runner_up": {
                        "key": second["key"],
                        "label": second["label"],
                        "confidence": second["percent"],
                    },
                    "margin_pct": margin,
                    "probabilities": scored,
                    "sorted_probabilities": sorted_scored,
                    "token_analysis": tmeta,
                }
            )

        return {"results": results, "inference_ms": elapsed_ms}


state = PredictorState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.load()
    yield


app = FastAPI(
    title="Emotion Predictor API",
    version="1.0.0",
    description="BiGRU 6-class text emotion classifier API backed by lightweight NumPy inference.",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    normalize_contractions: bool = Field(default=True)


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)
    normalize_contractions: bool = Field(default=True)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if state.ready else "error",
        "model_loaded": state.ready,
        "error": state.load_error,
    }


@app.get("/api/model-info")
def model_info() -> dict[str, Any]:
    if not state.ready:
        raise HTTPException(status_code=503, detail=state.load_error or "Model is not loaded.")
    return state.model_info


@app.post("/api/predict")
def predict_single(payload: PredictRequest) -> dict[str, Any]:
    if not state.ready:
        raise HTTPException(status_code=503, detail=state.load_error or "Model is not loaded.")
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Please enter some text to analyze.")
    out = state.predict_batch([text], normalize_contractions=payload.normalize_contractions)
    result = out["results"][0]
    result["inference_ms"] = out["inference_ms"]
    return result


@app.post("/api/predict/batch")
def predict_batch(payload: BatchPredictRequest) -> dict[str, Any]:
    if not state.ready:
        raise HTTPException(status_code=503, detail=state.load_error or "Model is not loaded.")
    cleaned_inputs = [t.strip() for t in payload.texts if t and t.strip()]
    if not cleaned_inputs:
        raise HTTPException(status_code=400, detail="Provide at least one non-empty line of text.")
    if len(cleaned_inputs) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=400, detail=f"Batch limit is {MAX_BATCH_SIZE} texts per request.")

    out = state.predict_batch(cleaned_inputs, normalize_contractions=payload.normalize_contractions)
    counts = {cls["key"]: 0 for cls in EMOTION_CLASSES}
    avg_conf = 0.0
    for r in out["results"]:
        counts[r["predicted_emotion"]] += 1
        avg_conf += r["confidence"]

    total = len(out["results"])
    distribution = [
        {
            "key": cls["key"],
            "label": cls["label"],
            "count": counts[cls["key"]],
            "percent": round((counts[cls["key"]] / total) * 100, 1),
        }
        for cls in EMOTION_CLASSES
    ]
    dominant = max(distribution, key=lambda item: item["count"])

    return {
        "total": total,
        "average_confidence": round(avg_conf / total, 2),
        "dominant_emotion": dominant,
        "distribution": distribution,
        "inference_ms": out["inference_ms"],
        "results": out["results"],
    }


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"Starting Emotion Predictor UI at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, reload=False)

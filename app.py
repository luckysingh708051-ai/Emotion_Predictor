"""FastAPI backend for the Emotion Predictor web UI."""

from __future__ import annotations

import json
import os
import pickle
import re
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

# Quiet TensorFlow startup noise before importing Keras/TF
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "BiGRU_Model.keras"
TOKENIZER_PATH = BASE_DIR / "tokenizer.pkl"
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


def _ensure_keras_home() -> None:
    """Use a writable fallback KERAS_HOME only if the default path is unavailable."""
    if os.environ.get("KERAS_HOME"):
        return
    default_home = Path.home() / ".keras"
    config_file = default_home / "keras.json"
    try:
        if config_file.exists():
            with config_file.open("r", encoding="utf-8"):
                pass
        else:
            default_home.mkdir(parents=True, exist_ok=True)
    except OSError:
        fallback = BASE_DIR / ".keras_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["KERAS_HOME"] = str(fallback)


def _read_keras_archive_info(model_path: Path) -> dict[str, Any]:
    """Extract architecture and metadata straight from the .keras archive."""
    info: dict[str, Any] = {"keras_version": None, "date_saved": None, "layers": [], "compile_config": {}}
    with zipfile.ZipFile(model_path, "r") as zf:
        if "metadata.json" in zf.namelist():
            meta = json.loads(zf.read("metadata.json").decode("utf-8"))
            info["keras_version"] = meta.get("keras_version")
            info["date_saved"] = meta.get("date_saved")
        if "config.json" in zf.namelist():
            cfg = json.loads(zf.read("config.json").decode("utf-8"))
            info["model_class"] = cfg.get("class_name")
            info["compile_config"] = cfg.get("compile_config") or {}
            layers_summary = []
            for layer in cfg.get("config", {}).get("layers", []):
                cls_name = layer.get("class_name", "Unknown")
                lc = layer.get("config", {})
                detail = ""
                if cls_name == "InputLayer":
                    detail = f"Shape: {lc.get('batch_shape')}"
                elif cls_name == "Embedding":
                    detail = (
                        f"Vocab: {lc.get('input_dim'):,} | Dim: {lc.get('output_dim')} | "
                        f"Mask zero: {lc.get('mask_zero')}"
                    )
                elif cls_name == "Bidirectional":
                    inner = lc.get("layer", {})
                    ic = inner.get("config", {})
                    detail = (
                        f"{inner.get('class_name')}({ic.get('units')}) · "
                        f"merge={lc.get('merge_mode')} · return_seq={ic.get('return_sequences')}"
                    )
                elif cls_name == "Dropout":
                    detail = f"Rate: {lc.get('rate')}"
                elif cls_name == "Dense":
                    detail = f"Units: {lc.get('units')} · Activation: {lc.get('activation')}"
                layers_summary.append(
                    {
                        "type": cls_name,
                        "name": lc.get("name", ""),
                        "detail": detail,
                    }
                )
            info["layers"] = layers_summary
    return info


class PredictorState:
    def __init__(self) -> None:
        self.model: Any = None
        self.tokenizer: Any = None
        self.model_info: dict[str, Any] = {}
        self.oov_index: int = 1
        self.num_words: int = 10000
        self.ready: bool = False
        self.load_error: str | None = None

    def load(self) -> None:
        try:
            _ensure_keras_home()
            if not MODEL_PATH.exists():
                raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
            if not TOKENIZER_PATH.exists():
                raise FileNotFoundError(f"Tokenizer file not found: {TOKENIZER_PATH}")

            archive_info = _read_keras_archive_info(MODEL_PATH)

            import keras  # noqa: PLC0415

            with TOKENIZER_PATH.open("rb") as f:
                self.tokenizer = pickle.load(f)

            self.model = keras.models.load_model(str(MODEL_PATH), compile=False)

            self.num_words = int(getattr(self.tokenizer, "num_words", None) or (len(self.tokenizer.word_index) + 1))
            oov_tok = getattr(self.tokenizer, "oov_token", None)
            self.oov_index = int(self.tokenizer.word_index.get(oov_tok, 1)) if oov_tok else 1

            self.model_info = {
                "model_file": MODEL_PATH.name,
                "model_size_mb": round(MODEL_PATH.stat().st_size / (1024 * 1024), 2),
                "tokenizer_file": TOKENIZER_PATH.name,
                "tokenizer_size_kb": round(TOKENIZER_PATH.stat().st_size / 1024, 1),
                "keras_version": archive_info.get("keras_version"),
                "date_saved": archive_info.get("date_saved"),
                "model_class": archive_info.get("model_class"),
                "total_params": int(self.model.count_params()),
                "input_shape": [None if d is None else int(d) for d in self.model.input_shape],
                "output_shape": [None if d is None else int(d) for d in self.model.output_shape],
                "max_sequence_length": MAX_SEQUENCE_LENGTH,
                "padding": PADDING_MODE,
                "truncating": TRUNCATING_MODE,
                "compile_loss": (archive_info.get("compile_config") or {}).get("loss"),
                "compile_metrics": (archive_info.get("compile_config") or {}).get("metrics"),
                "layers": archive_info.get("layers", []),
                "tokenizer": {
                    "class": type(self.tokenizer).__name__,
                    "document_count": int(getattr(self.tokenizer, "document_count", 0)),
                    "total_vocab_size": len(self.tokenizer.word_index),
                    "effective_vocab_size": self.num_words,
                    "oov_token": oov_tok,
                    "lower": bool(getattr(self.tokenizer, "lower", True)),
                    "filters": getattr(self.tokenizer, "filters", ""),
                    "split": getattr(self.tokenizer, "split", " "),
                },
                "classes": EMOTION_CLASSES,
                "label_note": (
                    "No separate label encoder file was found in the project directory. "
                    "The 6 class indices follow the standard dair-ai/emotion mapping "
                    "(matching the 16,000-document tokenizer) and were verified with probe sentences."
                ),
            }

            # Warm up once so the first user prediction is snappy
            dummy = np.zeros((1, MAX_SEQUENCE_LENGTH), dtype=np.int32)
            self.model.predict(dummy, verbose=0)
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
        """Tokenize text and return sequence IDs plus UI inspection metadata."""
        from keras.src.legacy.preprocessing.text import text_to_word_sequence  # noqa: PLC0415

        raw_words = text_to_word_sequence(
            cleaned_text,
            filters=self.tokenizer.filters,
            lower=self.tokenizer.lower,
            split=self.tokenizer.split,
        )

        word_index: dict[str, int] = self.tokenizer.word_index
        sequence: list[int] = []
        tokens_info: list[dict[str, Any]] = []
        known_count = 0
        oov_count = 0

        for idx, word in enumerate(raw_words):
            raw_id = word_index.get(word)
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
        from keras.utils import pad_sequences  # noqa: PLC0415

        start = time.perf_counter()
        cleaned_texts = [self.preprocess_text(t, normalize_contractions) for t in texts]
        sequences = []
        token_metas = []
        for cleaned in cleaned_texts:
            seq, meta = self.tokenize_with_breakdown(cleaned)
            sequences.append(seq)
            token_metas.append(meta)

        padded = pad_sequences(
            sequences,
            maxlen=MAX_SEQUENCE_LENGTH,
            padding=PADDING_MODE,
            truncating=TRUNCATING_MODE,
            value=0,
        )
        probs_batch = self.model.predict(padded, verbose=0)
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
    description="BiGRU 6-class text emotion classifier API backed by Keras.",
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

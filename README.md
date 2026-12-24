# Emotion Predictor

A fast, interactive web application for **6-class text emotion classification** powered by a trained Keras **Bidirectional GRU (BiGRU)** model, a **FastAPI** backend, and a responsive vanilla HTML/CSS/JS interface.

## Live Demo

- **Web App:** [https://emotion-predictor-mvdj.onrender.com](https://emotion-predictor-mvdj.onrender.com)
- **API Docs:** [https://emotion-predictor-mvdj.onrender.com/docs](https://emotion-predictor-mvdj.onrender.com/docs)
- **Health Check:** [https://emotion-predictor-mvdj.onrender.com/api/health](https://emotion-predictor-mvdj.onrender.com/api/health)

> *Hosted on Render's Free tier — if the service has been idle for 15+ minutes, the first load may take ~30–60 seconds to wake up.*

## Features

- **Single Text Analysis**: Real-time emotion prediction with confidence score, certainty badge (`High` / `Moderate` / `Low`), runner-up margin, and inference latency (`ms`).
- **Probability Distribution**: Animated horizontal bars across all 6 emotions with a toggle between **Highest first** and **Index order (0–5)**.
- **Tokenizer Inspection View**: Shows exactly how `tokenizer.pkl` reads your input — `known` tokens (with vocab ID), `<unk>` out-of-vocabulary tokens, truncated tokens beyond position `50`, and a sequence slot usage bar.
- **Contraction Normalization**: Optional toggle (enabled by default) that strips apostrophes (`I'm` → `im`, `can't` → `cant`) to match the apostrophe-free vocabulary stored in `tokenizer.pkl`.
- **Batch Analysis**: Analyze up to **100 lines** at once via multi-line input or `.txt`/`.csv` file import, complete with KPI summary cards, distribution chart, results table, and **CSV export**.
- **Local History & Copy JSON**: Stores the latest 12 predictions in browser `localStorage` for one-click reload, plus Copy JSON output.
- **Model Info Modal**: Dynamically reads and displays architecture layers, parameter count, Keras version, and tokenizer stats directly from `BiGRU_Model.keras` and `tokenizer.pkl`.
- **Light / Dark Theme**: Respects system preference with a persistent manual toggle.

## Emotion Classes

| Index | Emotion  | Description |
| :---: | :------- | :---------- |
| `0` | Sadness  | Grief, disappointment, loneliness, or low mood |
| `1` | Joy      | Happiness, excitement, relief, or contentment |
| `2` | Love     | Affection, warmth, tenderness, or devotion |
| `3` | Anger    | Frustration, irritation, resentment, or outrage |
| `4` | Fear     | Anxiety, worry, nervousness, or dread |
| `5` | Surprise | Astonishment, shock, or unexpected discovery |

> **Note:** No separate label encoder file was included with the saved model. The 6 class indices follow the standard `dair-ai/emotion` mapping (consistent with the 16,000-document tokenizer) and were verified with probe sentences.

## Model & Tokenizer Overview

| Property | Value |
| :--- | :--- |
| Model File | `BiGRU_Model.keras` (Sequential, **3,454,662** parameters) |
| Saved With | Keras `3.13.2` (`2026-07-31`) |
| Architecture | `Embedding(10000, 300)` → `BiGRU(128, return_seq=True)` → `Dropout(0.5)` → `BiGRU(64)` → `Dropout(0.5)` → `Dense(6, softmax)` |
| Loss / Metric | `sparse_categorical_crossentropy` / `accuracy` |
| Max Sequence Length | `50` tokens (`padding='post'`, `truncating='post'`) |
| Tokenizer | `tokenizer.pkl` (`num_words=10000`, `oov_token='<unk>'`, `lower=True`) |
| Corpus / Vocab | `16,000` documents · `15,213` unique tokens (top `10,000` active) |

## Project Structure

```text
Emotion_Predictor/
├── app.py                # FastAPI backend & model inference service
├── BiGRU_Model.keras     # Trained 6-class BiGRU Keras model
├── tokenizer.pkl         # Fitted Keras Tokenizer
├── requirements.txt      # Python dependencies
├── .gitignore
└── static/
    ├── index.html        # Semantic HTML5 UI layout
    ├── styles.css        # Responsive styles & light/dark themes
    └── app.js            # Frontend logic, API calls, charts, history & CSV export
```

## Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/luckysingh708051-ai/Emotion_Predictor.git
   cd Emotion_Predictor
   ```

2. **Install dependencies** (Python 3.11+)
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the server**
   ```bash
   python app.py
   ```

4. **Open in your browser**
   ```text
   http://127.0.0.1:8000
   ```

### Optional Environment Variables

- `HOST` — Bind host (default: `127.0.0.1`)
- `PORT` — Bind port (default: `8000`)

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the web UI |
| `GET` | `/api/health` | Server status and model readiness |
| `GET` | `/api/model-info` | Live introspected model & tokenizer metadata |
| `POST` | `/api/predict` | Predict emotion for a single text string |
| `POST` | `/api/predict/batch` | Predict emotions for up to 100 texts + batch summary |

### Example Request

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I am feeling thrilled and grateful today!", "normalize_contractions": true}'
```

Interactive OpenAPI docs are also available at `http://127.0.0.1:8000/docs` while the server is running.

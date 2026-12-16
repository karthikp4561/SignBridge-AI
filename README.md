# SignBridge AI — Indian Sign Language (ISL) Recognition & Interactive Learning Platform

**SignBridge AI** is a full-stack machine learning web application that bridges communication between Deaf/hard-of-hearing signers and hearing users through real-time **Indian Sign Language (ISL)** recognition, **multilingual speech/text translation**, **3D skeletal avatar signing**, and an **adaptive spaced-repetition learning coach**.

---

## Key Features

* **Continuous Live ISL Translator:** Captures sliding 30-frame webcam windows to recognize **112 conversational ISL signs** in real time using a hybrid **SignTransformer (60%) + FastDTW (40%)** scoring pipeline, with top-6 candidate suggestions, configurable confidence thresholds, and automatic sentence construction + speech synthesis on pause.
* **Multilingual Gloss-to-Sentence & TTS:** Converts recognized ISL gloss sequences into natural sentences and regional speech audio across **English**, **Hindi**, **Malayalam**, and **Tamil**.
* **Interactive 3D Signing Avatar (`Three.js`):** Renders a 30-bone rigged 3D character model with Catmull-Rom spline interpolation, facial non-manual expression markers, multi-angle camera presets, slow-motion speed controls (`0.2x`–`1.5x`), and isolated body-part inspection (**Full Sign**, **Left Hand**, **Right Hand**, **Posture**).
* **Adaptive Practice Coach & SM-2 Spaced Repetition:** Evaluates learner webcam recordings against reference templates using upper-body and wrist-centered Dynamic Time Warping (calibrated for both seated and standing postures), provides region-specific accuracy feedback, and schedules optimal review intervals via the **SM-2 algorithm**.
* **Daily Streak & Sign of the Day Dashboard:** Tracks consecutive daily practice streaks, due SM-2 review queues, overall vocabulary mastery (`112` signs), and a daily featured sign drill.
* **Real-Time Webcam Framing & Landmark Overlay:** Runs browser-side MediaPipe Hand & Pose Landmarkers to draw live 21-point hand skeletons, upper-body alignment lines, and a green/amber capture-zone guide that warns when hands drop below the desk edge.
* **Speech-to-Sign & Text-to-Sign:** Translates typed sentences or uploaded/recorded audio into sequenced 3D avatar sign animations.

---

## Model Benchmarks (112-Class ISL Dataset)

Trained on **1,970 normalized 30-frame sequences** (`1,394` train / `288` validation / `288` test across **112 classes** from the AI4Bharat INCLUDE dataset), `SignTransformer` outperforms recurrent baselines while maintaining sub-millisecond inference:

| Architecture | Validation Accuracy | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Inference Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SignTransformer** | **94.10%** | **90.97%** | **93.26%** | **90.55%** | **90.31%** | `0.07 ms / sample` |
| **SignGRU** | 93.75% | 88.89% | 90.27% | 88.76% | 87.98% | `0.06 ms / sample` |
| **SignLSTM** | 92.01% | 84.72% | 85.82% | 83.41% | 82.10% | `0.07 ms / sample` |

---

## Technology Stack

* **Machine Learning & Computer Vision:** PyTorch, MediaPipe Holistic, `@mediapipe/tasks-vision`, FastDTW, NumPy, OpenCV, Scikit-learn
* **Backend & Database:** Python, FastAPI, Uvicorn, Pydantic, SQLAlchemy, SQLite
* **Frontend & 3D Rendering:** React 19, Vite, Tailwind CSS, Three.js, Lucide Icons

---

## Project Structure

```text
signbridge-ai/
├── backend/
│   ├── main.py                  # FastAPI REST endpoints & SignTransformer inference
│   ├── database.py              # SQLAlchemy engine & session setup
│   ├── models.py                # User, PracticeAttempt & UserProgress ORM models
│   └── services/
│       ├── learning_coach.py    # Seated/standing FastDTW evaluator & SM-2 scheduler
│       ├── nlp_tts.py           # Gloss-to-sentence NLP & multilingual TTS
│       └── speech_to_sign.py    # Audio/text-to-ISL gloss & landmark mapper
├── frontend/
│   └── src/
│       ├── App.jsx              # Main workspace navigation & API health monitor
│       ├── api.js               # Backend REST client helpers
│       └── components/
│           ├── DailySignCard.jsx    # Streak, due reviews & Sign of the Day banner
│           ├── LiveTranslator.jsx   # Continuous & single-sign webcam translator
│           ├── PracticeCoach.jsx    # Guided tracks, 3D avatar & DTW practice coach
│           ├── ReviewProgress.jsx   # Mastery analytics & SM-2 review queue launcher
│           ├── SignAvatar3D.jsx     # Three.js WebGL 3D signing avatar
│           ├── SignCanvas.jsx       # 2D reference skeleton player
│           ├── SpeechToSign.jsx     # Speech & text to 3D sign playback
│           └── WebcamOverlay.jsx    # Real-time framing guide & landmark overlay
├── ml/
│   ├── models/
│   │   ├── architectures.py     # SignTransformer, SignGRU & SignLSTM definitions
│   │   └── checkpoints/         # Trained model weights & comparison_results.json
│   ├── train_models.py          # Multi-architecture training & evaluation pipeline
│   ├── merge_new_signs.py       # Shoulder-normalized landmark extraction & merge
│   ├── unpack_downloaded_zips.py# INCLUDE archive extractor & label normalizer
│   └── realtime_inference.py    # Standalone webcam inference script
└── data/
    └── processed/               # X_train/val/test.npy, y_train/val/test.npy, label_map.json
```

---

## Local Setup & Running the App

### 1. Clone the Repository
```bash
git clone [https://github.com/karthikp4561/SignBridge-AI.git](https://github.com/karthikp4561/SignBridge-AI.git)
cd SignBridge-AI
```

### 2. Start the FastAPI Backend
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
uvicorn backend.main:app --reload
```
The API runs at `http://127.0.0.1:8000` (interactive docs at `http://127.0.0.1:8000/docs`).

### 3. Start the React Frontend
Open a second terminal in `frontend/`:
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

---

## Core API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Check backend status and loaded vocabulary size (`112` signs) |
| `GET` | `/api/signs` | Retrieve the sorted list of supported ISL signs |
| `POST` | `/api/translate/predict-frames` | Classify a 30-frame webcam window with `SignTransformer` + `FastDTW` |
| `POST` | `/api/coach/evaluate-frames` | Score a practice recording and update SM-2 review intervals |
| `GET` | `/api/users/{user_id}/daily-summary` | Fetch daily streak count, due SM-2 reviews, and Sign of the Day |
| `GET` | `/api/users/{user_id}/progress` | Fetch per-sign mastery scores and next scheduled review dates |
| `POST` | `/api/nlp/sentence` | Convert ISL glosses into a natural sentence in the selected language |
| `POST` | `/api/nlp/tts` | Synthesize regional speech audio (`audio/mpeg`) from translated text |
| `POST` | `/api/sign/from-text` | Map input text to sequenced ISL sign landmarks for 3D avatar playback |
| `POST` | `/api/sign/from-audio` | Transcribe uploaded speech audio and return sequenced ISL sign animations |

---

## Upcoming Enhancements

* **Side-by-Side Ghost Comparison:** Synchronized split-screen comparison pairing live webcam landmarks beside the 3D reference avatar in `PracticeCoach`.
* **"Read the Sign" 3D Avatar Quiz Mode:** Interactive receptive-signing quiz with multiple-choice and webcam sign-back modes.
* **A–Z ISL Fingerspelling Fallback:** Automatic letter-by-letter fingerspelling for out-of-vocabulary proper nouns, names, and locations.
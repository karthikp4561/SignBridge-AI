# SignBridge AI — Indian Sign Language (ISL) Recognition & Interactive Learning Platform

**SignBridge AI** is a full-stack machine learning web application that bridges communication between Deaf/hard-of-hearing signers and hearing users through real-time **Indian Sign Language (ISL)** recognition, **multilingual speech/text translation**, **3D skeletal avatar signing**, **A–Z ISL fingerspelling**, and an **adaptive spaced-repetition learning coach**.

---

## Key Features

- **Continuous Live ISL Translator:** Captures sliding 30-frame webcam windows to recognize **112 conversational ISL signs** in real time using a hybrid **SignTransformer (60%) + FastDTW (40%)** scoring pipeline, with top-6 candidate suggestions, configurable confidence thresholds, and automatic sentence construction + speech synthesis on pause.
- **Multilingual Gloss-to-Sentence & TTS:** Converts recognized ISL gloss sequences into natural sentences and regional speech audio across **English**, **Hindi**, **Malayalam**, and **Tamil**.
- **Interactive 3D Signing Avatar (`Three.js`):** Renders a 30-bone rigged 3D character model with Catmull-Rom spline interpolation, facial non-manual expression markers, multi-angle camera presets, slow-motion speed controls (`0.2x`–`1.5x`), isolated body-part inspection (**Full Sign**, **Left Hand**, **Right Hand**, **Posture**), and frame-synced callbacks (`onFrameChange`) for fingerspelling cues.
- **Adaptive Practice Coach, Ghost Comparison & SM-2 Spaced Repetition:** Evaluates learner webcam recordings against reference templates using upper-body and wrist-centered Dynamic Time Warping (calibrated for both seated and standing postures), provides region-specific accuracy feedback, pairs practice with **Ghost Comparison** (opacity slider and `Sync on 3-2-1`), and schedules optimal review intervals via the **SM-2 algorithm**.
- **Quiz Mode:** Tests receptive signing through the workspace's **Quiz Mode** tab using the 3D avatar's masked **Mystery Sign** label mode (`hideLabel`).
- **Daily Streak & Sign of the Day Dashboard:** Tracks consecutive daily practice streaks, due SM-2 review queues, overall vocabulary mastery (`112` signs), and a daily featured sign drill.
- **Real-Time Webcam Framing & Landmark Overlay:** Runs browser-side MediaPipe Hand & Pose Landmarkers to draw live 21-point hand skeletons, upper-body alignment lines, and a green/amber capture-zone guide that warns when hands drop below the desk edge.
- **Speech-to-Sign & Text-to-Sign:** Translates typed sentences, uploaded audio, or live microphone speech (**Live Audio Receiver** with auto-sign on pause) into sequenced 3D avatar sign animations.
- **A–Z ISL Fingerspelling Fallback & Alphabet Chart:** Automatically fingerspells out-of-vocabulary words letter by letter on the 3D avatar using **26/26 real MediaPipe Holistic landmarks** (`C` single-handed; remaining 25 letters two-handed), with smooth transition blending, live letter pill highlighting, handshape hints, a collapsible **A–Z Chart** drawer, and a **2D Skeleton** fallback.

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

- **Machine Learning & Computer Vision:** PyTorch, MediaPipe Holistic, `@mediapipe/tasks-vision`, FastDTW, NumPy, OpenCV, Scikit-learn, `faster-whisper`
- **Backend & Database:** Python, FastAPI, Uvicorn, Pydantic, SQLAlchemy, SQLite
- **Frontend & 3D Rendering:** React 19, Vite, Tailwind CSS, Three.js, Lucide Icons

---

## Project Structure

```text
signbridge-ai/
├── backend/
│   ├── main.py                      # FastAPI REST endpoints, SignTransformer & alphabet API
│   ├── database.py                  # SQLAlchemy engine & session setup
│   ├── models.py                    # User, PracticeAttempt & UserProgress ORM models
│   └── services/
│       ├── isl_fingerspelling.py    # Real MediaPipe A–Z hot-loader, blender & parametric fallback
│       ├── learning_coach.py        # Seated/standing FastDTW evaluator & SM-2 scheduler
│       ├── nlp_tts.py               # Gloss-to-sentence NLP & multilingual TTS
│       └── speech_to_sign.py        # Audio/text-to-ISL gloss & fingerspelling mapper
├── frontend/
│   └── src/
│       ├── App.jsx                  # Main workspace navigation & API health monitor
│       ├── api.js                   # Backend REST client helpers (incl. A–Z alphabet helpers)
│       └── components/
│           ├── DailySignCard.jsx    # Streak, due reviews & Sign of the Day banner
│           ├── LiveTranslator.jsx   # Continuous & single-sign webcam translator
│           ├── PracticeCoach.jsx    # Guided tracks, 3D avatar, Ghost Comparison & DTW coach
│           ├── ReviewProgress.jsx   # Mastery analytics & SM-2 review queue launcher
│           ├── SignAvatar3D.jsx     # Three.js WebGL 3D signing avatar (onFrameChange & hideLabel)
│           ├── SignCanvas.jsx       # 2D reference skeleton & fingerspelling player
│           ├── SpeechToSign.jsx     # Live Mic, speech/text 3D playback & A–Z Chart drawer
│           └── WebcamOverlay.jsx    # Real-time framing guide & landmark overlay
├── ml/
│   ├── models/
│   │   ├── architectures.py         # SignTransformer, SignGRU & SignLSTM definitions
│   │   └── checkpoints/             # Trained model weights & comparison_results.json
│   ├── train_models.py              # Multi-architecture training & evaluation pipeline
│   ├── merge_new_signs.py           # Shoulder-normalized landmark extraction & merge
│   ├── unpack_downloaded_zips.py    # INCLUDE archive extractor & label normalizer
│   └── realtime_inference.py        # Standalone webcam inference script
├── scripts/
│   └── extract_alphabet_mediapipe.py # Streaming Mendeley .zip & video A–Z landmark extractor
└── data/                            # Gitignored local datasets & generated caches
    ├── raw/
    │   ├── isl_mendeley/            # Mendeley static ISL alphabet .zip archive
    │   └── isl_alphabet_videos/     # Optional webcam/video overrides (e.g., J.mp4, Z.mp4)
    └── processed/
        ├── X_train/val/test.npy     # Normalized 112-class landmark arrays
        ├── y_train/val/test.npy     # Class target arrays
        ├── label_map.json           # Class index mapping
        ├── isl_alphabet_landmarks.json # Cached 26/26 real MediaPipe A–Z frames (~123 KB)
        └── isl_alphabet_previews/   # Winning source photo per letter for visual QA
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

## A–Z ISL Fingerspelling Pipeline

`scripts/extract_alphabet_mediapipe.py` streams images directly from the Mendeley `.zip` archive via `zipfile` + `cv2.imdecode` (no full extraction needed) and normalizes each letter into 225-float Holistic frames centered on the shoulder midpoint with 2D shoulder width scaled to `1.0` (matching `X_train.npy`).

1. Place the Mendeley static ISL alphabet `.zip` archive inside `data/raw/isl_mendeley/`.
2. Run extraction using the `solutions` engine (`mp.solutions.holistic`, available in `mediapipe 0.10.21`):
   ```powershell
   python scripts\extract_alphabet_mediapipe.py --engine solutions
   ```
3. Generated outputs (automatically hot-reloaded by `backend/services/isl_fingerspelling.py` whenever updated):
   - `data/processed/isl_alphabet_landmarks.json` — `26/26` real MediaPipe letters (`0` flagged, `~123 KB`).
   - `data/processed/isl_alphabet_previews/<LETTER>.jpg` — winning source image for each letter for visual QA.

### Extractor Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--engine` | `tasks` | Select `solutions` (`mp.solutions.holistic`) or `tasks` (`HolisticLandmarker` `.task` file) |
| `--per-group` | `20` | Images sampled per age/sleeve/variant subfolder |
| `--e-variant` | `both` | Restrict `E` selection to `E1`, `E2`, or `both` |
| `--zip-path` | auto-detect | Explicit path to the `.zip` archive inside `--zip-dir` (`data/raw/isl_mendeley`) |
| `--videos-dir` | `data/raw/isl_alphabet_videos` | Optional video overrides (highest priority, useful for dynamic `J`/`Z`) |
| `--out` | `data/processed/isl_alphabet_landmarks.json` | Output JSON cache path |
| `--previews-dir` | `data/processed/isl_alphabet_previews` | Output directory for visual QA preview photos |

> **Frontal Pose Quality Filtering:** Candidate images are padded to square, verified for frontal visibility (`visibility >= 0.55`), level shoulders (`tilt <= 0.22`), bounded depth skew (`z_ratio <= 0.85`), wrist alignment (`<= 0.45 × shoulder width`), and realistic palm-to-shoulder ratio (`0.12`–`0.65`), with hand spread scored before shoulder-width scaling. Cropped close-ups automatically receive canonical frontal torso anchors.

### Sequence Timing & Data Hygiene
- Multi-letter fingerspelling defaults in `backend/services/isl_fingerspelling.py` use `hold_frames=14` and `transition_frames=5` (for example, `"karthik"` produces `128` frames); single-letter lookups from `/api/alphabet/{letter}` use at least `18` hold frames.
- `data/` is listed in `.gitignore`, keeping raw archives and model weights out of Git. Fresh clones automatically fall back to parametric A–Z poses unless users run the extractor script or `data/processed/isl_alphabet_landmarks.json` is explicitly tracked (`git add -f data/processed/isl_alphabet_landmarks.json`).
- **Known Notes:** Dynamic letters `J` and `Z` currently use static end-frames from the image dataset (drop `.mp4`/`.webm` clips in `data/raw/isl_alphabet_videos/` and re-run to upgrade them). Letter `E` selected the `E1` variant in the current extraction. Two-handed extraction now enforces 2D 21-joint L/R separation (`--min-sep-mean 0.06`, `--min-sep-max 0.12`) and supports targeted re-extraction via `--letters N,R` (current close-wrist poses `M` and `N` sit at `w2d=0.020` and `0.039` with distinct fingers; `R` sits at `0.449`).

---

## Core API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Check backend status and loaded vocabulary size (`112` signs) |
| `GET` | `/api/signs` | Retrieve the sorted list of supported ISL signs |
| `GET` | `/api/alphabet` | Retrieve A–Z metadata (`letter`, `two_handed`, `hint`, `source`, `has_real_landmarks`), `real_count`, and `total` |
| `GET` | `/api/alphabet/{letter}` | Return normalized `landmarks` and `letter_segments` for a single letter (`A`–`Z`; `400` otherwise) |
| `POST` | `/api/translate/predict-frames` | Classify a 30-frame webcam window with `SignTransformer` + `FastDTW` |
| `POST` | `/api/coach/evaluate-frames` | Score a practice recording and update SM-2 review intervals |
| `GET` | `/api/users/{user_id}/daily-summary` | Fetch daily streak count, due SM-2 reviews, and Sign of the Day |
| `GET` | `/api/users/{user_id}/progress` | Fetch per-sign mastery scores and next scheduled review dates |
| `POST` | `/api/nlp/sentence` | Convert ISL glosses into a natural sentence in the selected language |
| `POST` | `/api/nlp/tts` | Synthesize regional speech audio (`audio/mpeg`) from translated text |
| `POST` | `/api/sign/from-text` | Map input text to sequenced ISL sign landmarks and out-of-vocabulary fingerspelling sequences |
| `POST` | `/api/sign/from-audio` | Transcribe uploaded speech audio and return sequenced ISL sign and fingerspelling animations |

---

## Dataset Attribution

- **112-Class Conversational ISL Vocabulary:** AI4Bharat INCLUDE dataset (used for `SignTransformer`, `SignGRU`, and `SignLSTM` training and evaluation).
- **A–Z Static ISL Alphabet:** Singh et al. (2022), *Static gestures of Indian Sign Language (ISL) for English Alphabet, Hindi Vowels and Numerals*, Mendeley Data. DOI: `10.17632/7tsw22y96w.1` *(review the dataset's license terms before redistributing raw images or derived assets).*

---

## Upcoming Enhancements

- **Dynamic Motion Clips for `J` and `Z`:** Add short multi-frame video recordings under `data/raw/isl_alphabet_videos/` to replace static end-frames.
- **Vocabulary & Pose QA Expansion:** Expand beyond the current 112 conversational ISL signs and continue refining close-wrist two-handed alphabet captures (`M`, `N`, `R`).
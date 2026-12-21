from contextlib import asynccontextmanager
import base64
import os
import tempfile
from typing import List
from datetime import datetime, timedelta

import hashlib
import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.database import Base, engine, get_db
from backend.models import User, PracticeAttempt, UserProgress
from backend.services.nlp_tts import GlossToSpeechService
from backend.services.learning_coach import LearningCoachService, sm2_schedule
from backend.services.speech_to_sign import SpeechToSignService
from backend.services.isl_fingerspelling import (
    build_fingerspell_sequence,
    get_alphabet_chart,
    get_numeral_chart,
)
from ml.models.architectures import SignTransformer
from fastapi.responses import Response

# Initialize AI services once at startup
nlp_service = GlossToSpeechService()
coach_service = LearningCoachService()
speech_service = SpeechToSignService()
mp_holistic = mp.solutions.holistic

# Load trained PyTorch SignTransformer (Module 1)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
idx_to_label = {v: k for k, v in coach_service.label_map.items()}
sign_model = SignTransformer(input_dim=225, num_classes=len(idx_to_label)).to(device)
sign_model.load_state_dict(
    torch.load("ml/models/checkpoints/best_transformer.pt", map_location=device, weights_only=True)
)
sign_model.eval()


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="SignBridge AI API",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow frontend apps (React/Vite/HTML) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Pydantic Request Schemas ---
class UserCreate(BaseModel):
    username: str = Field(min_length=2, max_length=50)
    email: str = Field(min_length=5, max_length=120)


class GlossRequest(BaseModel):
    glosses: List[str]
    speak: bool = False
    language: str = "English"

class CoachEvaluateRequest(BaseModel):
    user_id: int
    target_sign: str
    sequence: list[list[float]]  # Shape: (30, 225)


class FrameEvaluateRequest(BaseModel):
    user_id: int = 1
    target_sign: str
    frames: List[str]  # Base64-encoded JPEG frames from browser webcam


class PredictFramesRequest(BaseModel):
    frames: List[str]  # Base64-encoded JPEG frames from browser webcam


class TextToSignRequest(BaseModel):
    text: str   
    include_landmarks: bool = False

class TTSRequest(BaseModel):
    text: str
    language: str = "English"


# --- Helper: Extract Shoulder-Normalized (30, 225) Landmarks from Webcam Frames ---
def extract_normalized_sequence(
    frames_b64: List[str], target_len: int = 30, require_hands: bool = False
) -> np.ndarray:
    seq = []
    fallback_seq = []

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        for b64 in frames_b64:
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            img_bytes = base64.b64decode(b64)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = holistic.process(rgb)

            parts = {
                "pose": np.zeros((33, 3), dtype=np.float32),
                "left_hand": np.zeros((21, 3), dtype=np.float32),
                "right_hand": np.zeros((21, 3), dtype=np.float32),
            }

            if res.pose_landmarks:
                parts["pose"] = np.array(
                    [[lm.x, lm.y, lm.z] for lm in res.pose_landmarks.landmark],
                    dtype=np.float32,
                )
            if res.left_hand_landmarks:
                parts["left_hand"] = np.array(
                    [[lm.x, lm.y, lm.z] for lm in res.left_hand_landmarks.landmark],
                    dtype=np.float32,
                )
            if res.right_hand_landmarks:
                parts["right_hand"] = np.array(
                    [[lm.x, lm.y, lm.z] for lm in res.right_hand_landmarks.landmark],
                    dtype=np.float32,
                )

            # Shoulder normalization (exact match with ml/realtime_inference.py)
            left_sh, right_sh = parts["pose"][11], parts["pose"][12]
            if np.any(left_sh) and np.any(right_sh):
                origin = (left_sh + right_sh) / 2.0
                scale = float(np.linalg.norm(left_sh[:2] - right_sh[:2]))
                if scale < 1e-6:
                    scale = 1.0
                for key in parts:
                    mask = np.any(parts[key] != 0.0, axis=1)
                    parts[key][mask] = (parts[key][mask] - origin) / scale

            keypoints = np.concatenate(
                [parts["pose"].flatten(), parts["left_hand"].flatten(), parts["right_hand"].flatten()]
            )
            fallback_seq.append(keypoints)

            hands_visible = res.left_hand_landmarks or res.right_hand_landmarks
            if not require_hands or hands_visible:
                seq.append(keypoints)

    chosen = seq if len(seq) >= 5 else fallback_seq
    if not chosen:
        return np.zeros((target_len, 225), dtype=np.float32)

    seq_arr = np.array(chosen, dtype=np.float32)
    indices = np.linspace(0, len(seq_arr) - 1, target_len).astype(int)
    return seq_arr[indices]


# --- Endpoints ---
@app.get("/health")
def health_check():
    return {"status": "ok", "signs_loaded": len(coach_service.label_map)}


@app.get("/api/signs")
def list_signs():
    return {"count": len(coach_service.label_map), "signs": sorted(coach_service.label_map.keys())}


@app.post("/api/users")
def create_user(payload: UserCreate, db: Session = Depends(get_db)):
    existing = db.query(User).filter(
        (User.username == payload.username) | (User.email == payload.email)
    ).first()
    if existing:
        raise HTTPException(status_code=400, detail="Username or email already exists.")
    user = User(username=payload.username, email=payload.email)
    db.add(user)
    db.commit()
    db.refresh(user)
    return {"id": user.id, "username": user.username, "email": user.email}


@app.post("/api/nlp/sentence")
def glosses_to_sentence(payload: GlossRequest):
    sentence = nlp_service.glosses_to_sentence(
        payload.glosses, language=payload.language
    )
    return {
        "glosses": payload.glosses,
        "language": payload.language,
        "sentence": sentence,
    }


@app.post("/api/coach/evaluate")
def evaluate_sign(payload: CoachEvaluateRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.id == payload.user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")

    seq = np.array(payload.sequence, dtype=np.float32)
    if seq.shape != (30, 225):
        raise HTTPException(status_code=422, detail=f"Expected sequence shape (30, 225), got {seq.shape}")

    try:
        result = coach_service.evaluate_attempt(seq, payload.target_sign)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    attempt = PracticeAttempt(
        user_id=user.id,
        sign_name=payload.target_sign,
        score=result["score"],
        feedback=result["feedback"],
        region_errors=result["region_errors"],
    )
    db.add(attempt)

    progress = db.query(UserProgress).filter(
        UserProgress.user_id == user.id,
        UserProgress.sign_name == payload.target_sign,
    ).first()

    if progress:
        sched = sm2_schedule(result["score"], progress.repetitions, progress.interval_days, progress.ease_factor)
        progress.repetitions = sched["repetitions"]
        progress.interval_days = sched["interval_days"]
        progress.ease_factor = sched["ease_factor"]
        progress.next_review_date = sched["next_review_date"]
        progress.last_score = result["score"]
    else:
        sched = sm2_schedule(result["score"])
        progress = UserProgress(
            user_id=user.id,
            sign_name=payload.target_sign,
            repetitions=sched["repetitions"],
            interval_days=sched["interval_days"],
            ease_factor=sched["ease_factor"],
            next_review_date=sched["next_review_date"],
            last_score=result["score"],
        )
        db.add(progress)

    db.commit()
    return {"evaluation": result, "sm2_schedule": sched}


@app.post("/api/coach/evaluate-frames")
def evaluate_sign_frames(payload: FrameEvaluateRequest, db: Session = Depends(get_db)):
    # Ensure user exists (auto-create default user 1 if needed)
    user = db.query(User).filter(User.id == payload.user_id).first()
    if not user:
        user = User(id=payload.user_id, username=f"learner_{payload.user_id}", email=f"learner{payload.user_id}@signbridge.ai")
        db.add(user)
        db.commit()
        db.refresh(user)

    seq = extract_normalized_sequence(payload.frames, target_len=30)

    try:
        result = coach_service.evaluate_attempt(seq, payload.target_sign)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    attempt = PracticeAttempt(
        user_id=user.id,
        sign_name=payload.target_sign,
        score=result["score"],
        feedback=result["feedback"],
        region_errors=result["region_errors"],
    )
    db.add(attempt)

    progress = db.query(UserProgress).filter(
        UserProgress.user_id == user.id,
        UserProgress.sign_name == payload.target_sign,
    ).first()

    if progress:
        sched = sm2_schedule(result["score"], progress.repetitions, progress.interval_days, progress.ease_factor)
        progress.repetitions = sched["repetitions"]
        progress.interval_days = sched["interval_days"]
        progress.ease_factor = sched["ease_factor"]
        progress.next_review_date = sched["next_review_date"]
        progress.last_score = result["score"]
    else:
        sched = sm2_schedule(result["score"])
        progress = UserProgress(
            user_id=user.id,
            sign_name=payload.target_sign,
            repetitions=sched["repetitions"],
            interval_days=sched["interval_days"],
            ease_factor=sched["ease_factor"],
            next_review_date=sched["next_review_date"],
            last_score=result["score"],
        )
        db.add(progress)

    db.commit()

    # Convert region errors to 0-100 display scores for the frontend pills
    region_errors = result.get("region_errors", {})
    region_scores = {
        k: max(0.0, min(100.0, round(100.0 - float(v) * 15.0, 1)))
        for k, v in region_errors.items()
    }

    return {
        "score": result["score"],
        "feedback": result["feedback"],
        "region_errors": region_errors,
        "region_scores": region_scores,
        "sm2": sched,
    }


REGION_LABELS = {
    "left_hand": "Left Hand",
    "right_hand": "Right Hand",
    "pose": "Posture",
    "posture": "Posture",
}


def _to_utc_iso(dt):
    if dt is None:
        return None
    iso = dt.isoformat()
    if dt.tzinfo is None and not iso.endswith("Z"):
        return f"{iso}Z"
    return iso


def _compute_region_scores(region_errors):
    if not isinstance(region_errors, dict):
        return {}
    scores = {}
    for key, val in region_errors.items():
        try:
            scores[key] = max(0.0, min(100.0, round(100.0 - float(val) * 15.0, 1)))
        except (TypeError, ValueError):
            continue
    return scores


@app.get("/api/users/{user_id}/progress")
def get_user_progress(user_id: int, db: Session = Depends(get_db)):
    items = db.query(UserProgress).filter(UserProgress.user_id == user_id).all()
    attempts = (
        db.query(PracticeAttempt)
        .filter(PracticeAttempt.user_id == user_id)
        .order_by(PracticeAttempt.created_at.desc(), PracticeAttempt.id.desc())
        .all()
    )

    attempts_by_sign = {}
    for a in attempts:
        attempts_by_sign.setdefault(a.sign_name, []).append(a)

    results = []
    for p in items:
        sign_attempts = attempts_by_sign.get(p.sign_name, [])
        latest = sign_attempts[0] if sign_attempts else None
        previous = sign_attempts[1] if len(sign_attempts) > 1 else None

        region_scores = _compute_region_scores(latest.region_errors) if latest else {}
        weakest_part = None
        weakest_score = None
        if region_scores:
            min_key = min(region_scores, key=region_scores.get)
            weakest_part = REGION_LABELS.get(min_key, min_key.replace("_", " ").title())
            weakest_score = round(region_scores[min_key])

        trend_delta = None
        if latest is not None and previous is not None:
            trend_delta = int(latest.score) - int(previous.score)

        results.append(
            {
                "sign_name": p.sign_name,
                "last_score": p.last_score,
                "repetitions": p.repetitions,
                "interval_days": p.interval_days,
                "next_review_date": p.next_review_date,
                "last_practiced_at": _to_utc_iso(latest.created_at) if latest else None,
                "attempts_count": len(sign_attempts),
                "previous_score": int(previous.score) if previous is not None else None,
                "trend_delta": trend_delta,
                "region_scores": region_scores,
                "weakest_part": weakest_part,
                "weakest_score": weakest_score,
                "history": [
                    {"score": int(a.score), "created_at": _to_utc_iso(a.created_at)}
                    for a in reversed(sign_attempts[:5])
                ],
            }
        )

    # Default sort: lowest score first, then oldest practiced
    results.sort(
        key=lambda x: (
            x["last_score"] if x["last_score"] is not None else 0,
            x["last_practiced_at"] or "",
        )
    )
    return results

@app.get("/api/users/{user_id}/daily-summary")
def get_daily_summary(user_id: int, db: Session = Depends(get_db)):
    today = datetime.utcnow().date()
    today_str = today.isoformat()

    # 1. Calculate consecutive daily practice streak from PracticeAttempt timestamps
    attempts = (
        db.query(PracticeAttempt)
        .filter(PracticeAttempt.user_id == user_id)
        .order_by(PracticeAttempt.created_at.desc())
        .all()
    )
    practice_dates = sorted(
        {a.created_at.date() for a in attempts if a.created_at is not None},
        reverse=True,
    )
    practiced_today = today in practice_dates

    streak_days = 0
    if practice_dates and practice_dates[0] >= today - timedelta(days=1):
        expected = practice_dates[0]
        for d in practice_dates:
            if d == expected:
                streak_days += 1
                expected -= timedelta(days=1)
            elif d < expected:
                break

    # 2. Compute due SM-2 reviews and mastered count from UserProgress
    progress_rows = db.query(UserProgress).filter(UserProgress.user_id == user_id).all()
    due_signs = sorted(
        [
            p.sign_name
            for p in progress_rows
            if p.next_review_date and p.next_review_date[:10] <= today_str
        ]
    )
    mastered_count = sum(1 for p in progress_rows if (p.last_score or 0) >= 80)

    # 3. Deterministic Sign of the Day across all loaded ISL classes
    all_signs = sorted(coach_service.label_map.keys())
    sign_of_the_day = ""
    if all_signs:
        digest = int(hashlib.sha256(today_str.encode("utf-8")).hexdigest(), 16)
        sign_of_the_day = all_signs[digest % len(all_signs)]

    sotd_completed_today = any(
        a.sign_name == sign_of_the_day and a.created_at and a.created_at.date() == today
        for a in attempts
    )
    sotd_progress = next(
        (p for p in progress_rows if p.sign_name == sign_of_the_day), None
    )

    return {
        "date": today_str,
        "streak_days": streak_days,
        "practiced_today": practiced_today,
        "due_count": len(due_signs),
        "due_signs": due_signs,
        "mastered_count": mastered_count,
        "total_signs": len(all_signs),
        "sign_of_the_day": sign_of_the_day,
        "sotd_completed_today": sotd_completed_today,
        "sotd_last_score": sotd_progress.last_score if sotd_progress else None,
    }


@app.post("/api/sign/from-text")
def text_to_sign(payload: TextToSignRequest):
    return speech_service.text_to_sign_sequence(
        payload.text, include_landmarks=payload.include_landmarks
    )


@app.post("/api/sign/from-audio")
async def audio_to_sign(
    file: UploadFile = File(...),
    include_landmarks: bool = False,
):
    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        return speech_service.audio_to_sign_sequence(
            tmp_path, include_landmarks=include_landmarks
        )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path) 

@app.get("/api/alphabet")
def list_alphabet():
    chart = get_alphabet_chart()
    return {
        "letters": chart,
        "real_count": sum(1 for item in chart if item["has_real_landmarks"]),
        "total": len(chart),
    }


@app.get("/api/alphabet/{letter}")
def get_alphabet_letter(letter: str):
    clean = letter.strip().lower()
    if len(clean) != 1 or not ("a" <= clean <= "z"):
        raise HTTPException(status_code=400, detail="Provide a single letter A-Z.")
    return build_fingerspell_sequence(clean, include_landmarks=True)

@app.get("/api/numerals")
def get_numerals():
    chart = get_numeral_chart()
    return {
        "numerals": chart,
        "count": len(chart),
        "real_count": sum(1 for item in chart if item["has_real_landmarks"]),
    }


@app.get("/api/numerals/{digit}")
def get_numeral_landmarks(digit: str):
    d = digit.strip()
    if len(d) != 1 or d not in "0123456789":
        raise HTTPException(status_code=400, detail="Expected a single digit 0-9.")
    return build_fingerspell_sequence(d, include_landmarks=True)

@app.post("/api/translate/predict-frames")
def predict_sign_frames(payload: PredictFramesRequest):
    seq = extract_normalized_sequence(payload.frames, target_len=30, require_hands=True)

    # 1. PyTorch SignTransformer probabilities
    inp = torch.tensor(np.array([seq]), dtype=torch.float32, device=device)
    with torch.no_grad():
        probs = F.softmax(sign_model(inp), dim=1)[0].cpu().numpy()

    # 2. Take top-10 Transformer candidates + combine with DTW score for robustness
    top_k_indices = np.argsort(probs)[::-1][:10]
    combined = []

    for idx in top_k_indices:
        sign_name = idx_to_label[int(idx)]
        tf_conf = float(probs[idx]) * 100.0
        try:
            dtw_res = coach_service.evaluate_attempt(seq, sign_name)
            dtw_score = float(dtw_res["score"])
        except Exception:
            dtw_score = 0.0

        # Hybrid score: 60% SignTransformer + 40% DTW
        final_score = round(0.6 * tf_conf + 0.4 * dtw_score, 1)
        combined.append({"sign": sign_name, "confidence": final_score})

    combined.sort(key=lambda x: x["confidence"], reverse=True)
    top6 = combined[:6]
    best = top6[0] if top6 else {"sign": "unknown", "confidence": 0.0}

    return {
        "prediction": best["sign"],
        "confidence": best["confidence"],
        "top_predictions": top6,
    }
@app.post("/api/nlp/tts")
def text_to_speech(payload: TTSRequest):
    audio_bytes = nlp_service.synthesize_mp3(payload.text, language=payload.language)
    return Response(content=audio_bytes, media_type="audio/mpeg")
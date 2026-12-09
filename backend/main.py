from contextlib import asynccontextmanager
import base64
import os
import tempfile
from typing import List

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.database import Base, engine, get_db
from backend.models import User, PracticeAttempt, UserProgress
from backend.services.nlp_tts import GlossToSpeechService
from backend.services.learning_coach import LearningCoachService, sm2_schedule
from backend.services.speech_to_sign import SpeechToSignService

# Initialize AI services once at startup
nlp_service = GlossToSpeechService()
coach_service = LearningCoachService()
speech_service = SpeechToSignService()
mp_holistic = mp.solutions.holistic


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
    glosses: list[str]
    speak: bool = False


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


# --- Helper: Extract Shoulder-Normalized (30, 225) Landmarks from Webcam Frames ---
def extract_normalized_sequence(frames_b64: List[str], target_len: int = 30) -> np.ndarray:
    seq = []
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

            pose = np.zeros((33, 3), dtype=np.float32)
            lh = np.zeros((21, 3), dtype=np.float32)
            rh = np.zeros((21, 3), dtype=np.float32)

            if res.pose_landmarks:
                pose = np.array(
                    [[lm.x, lm.y, lm.z] for lm in res.pose_landmarks.landmark],
                    dtype=np.float32,
                )
            if res.left_hand_landmarks:
                lh = np.array(
                    [[lm.x, lm.y, lm.z] for lm in res.left_hand_landmarks.landmark],
                    dtype=np.float32,
                )
            if res.right_hand_landmarks:
                rh = np.array(
                    [[lm.x, lm.y, lm.z] for lm in res.right_hand_landmarks.landmark],
                    dtype=np.float32,
                )

            # Shoulder normalization (matches prepare_dataset.py)
            left_sh, right_sh = pose[11], pose[12]
            center = (left_sh + right_sh) / 2.0
            scale = float(np.linalg.norm(left_sh[:2] - right_sh[:2]))
            if scale < 1e-4:
                scale = 1.0

            pose = (pose - center) / scale
            if res.left_hand_landmarks:
                lh = (lh - center) / scale
            if res.right_hand_landmarks:
                rh = (rh - center) / scale

            seq.append(np.concatenate([pose.flatten(), lh.flatten(), rh.flatten()]))

    if not seq:
        return np.zeros((target_len, 225), dtype=np.float32)

    seq_arr = np.array(seq, dtype=np.float32)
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
    sentence = nlp_service.glosses_to_sentence(payload.glosses)
    if payload.speak and sentence:
        nlp_service.speak_async(sentence)
    return {"glosses": payload.glosses, "sentence": sentence}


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


@app.get("/api/users/{user_id}/progress")
def get_user_progress(user_id: int, db: Session = Depends(get_db)):
    items = db.query(UserProgress).filter(UserProgress.user_id == user_id).all()
    return [
        {
            "sign_name": p.sign_name,
            "last_score": p.last_score,
            "repetitions": p.repetitions,
            "interval_days": p.interval_days,
            "next_review_date": p.next_review_date,
        }
        for p in items
    ]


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

@app.post("/api/translate/predict-frames")
def predict_sign_frames(payload: PredictFramesRequest):
    seq = extract_normalized_sequence(payload.frames, target_len=30)

    # Compare against all 50 signs in coach_service to get top-3 predictions
    scores = []
    for sign_name in coach_service.label_map.keys():
        try:
            res = coach_service.evaluate_attempt(seq, sign_name)
            scores.append({"sign": sign_name, "confidence": round(float(res["score"]), 1)})
        except Exception:
            continue

    scores.sort(key=lambda x: x["confidence"], reverse=True)
    top3 = scores[:3]
    best = top3[0] if top3 else {"sign": "unknown", "confidence": 0.0}

    return {
        "prediction": best["sign"],
        "confidence": best["confidence"],
        "top_predictions": top3,
    }
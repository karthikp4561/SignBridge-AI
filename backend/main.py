from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.database import Base, engine, get_db
from backend.models import User, PracticeAttempt, UserProgress
from backend.services.nlp_tts import GlossToSpeechService
from backend.services.learning_coach import LearningCoachService, sm2_schedule

import os
import tempfile
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from backend.services.speech_to_sign import SpeechToSignService

# Initialize AI services once at startup
nlp_service = GlossToSpeechService()
coach_service = LearningCoachService()
speech_service = SpeechToSignService()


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

class TextToSignRequest(BaseModel):
    text: str
    include_landmarks: bool = False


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

    # Save attempt
    attempt = PracticeAttempt(
        user_id=user.id,
        sign_name=payload.target_sign,
        score=result["score"],
        feedback=result["feedback"],
        region_errors=result["region_errors"],
    )
    db.add(attempt)

    # Update SM-2 spaced repetition progress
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
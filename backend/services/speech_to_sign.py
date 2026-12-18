import json
import re
import av
import numpy as np
from faster_whisper import WhisperModel
from backend.services.isl_fingerspelling import build_fingerspell_sequence  

DATA_DIR = "data/processed"

# Common English filler words dropped in ISL glossing
STOP_WORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were",
    "to", "of", "in", "on", "at", "for", "with", "be",
}


def _decode_audio_16k(audio_path: str, sampling_rate: int = 16000) -> np.ndarray:
    """Decode audio or video files to 16 kHz mono float32 without metadata_errors."""
    chunks = []
    resampler = av.AudioResampler(format="s16", layout="mono", rate=sampling_rate)

    with av.open(audio_path, mode="r") as container:
        if not container.streams.audio:
            raise ValueError("No audio track found in the uploaded file.")

        for frame in container.decode(audio=0):
            frame.pts = None
            resampled = resampler.resample(frame)
            if resampled:
                frames = resampled if isinstance(resampled, list) else [resampled]
                for rf in frames:
                    chunks.append(rf.to_ndarray().reshape(-1))

        flushed = resampler.resample(None)
        if flushed:
            frames = flushed if isinstance(flushed, list) else [flushed]
            for rf in frames:
                chunks.append(rf.to_ndarray().reshape(-1))

    if not chunks:
        raise ValueError("Could not decode any audio samples from the uploaded file.")

    audio = np.concatenate(chunks, axis=0)
    return audio.astype(np.float32) / 32768.0


class SpeechToSignService:
    def __init__(self, data_dir=DATA_DIR, whisper_model_size="base"):
        with open(f"{data_dir}/label_map.json", "r") as f:
            self.label_map = json.load(f)
        self.X_ref = np.load(f"{data_dir}/X_train.npy")
        self.y_ref = np.load(f"{data_dir}/y_train.npy")

        # Lazy-load Whisper on first audio request so server startup stays instant
        self.whisper_model_size = whisper_model_size
        self._whisper = None

    @property
    def whisper(self) -> WhisperModel:
        if self._whisper is None:
            self._whisper = WhisperModel(
                self.whisper_model_size,
                device="cpu",
                compute_type="int8",
            )
        return self._whisper

    def _match_sign(self, word: str) -> str | None:
        """Match a word to one of the trained ISL signs."""
        if word in self.label_map:
            return word
        # Simple substring match for compound labels like 'biglarge'
        for label in self.label_map:
            if len(word) >= 3 and (word in label or label in word):
                return label
        return None

    def get_sign_landmarks(self, sign_name: str) -> list[list[float]]:
        """Return a representative (30, 225) landmark sequence for frontend animation."""
        idx = self.label_map[sign_name]
        sample = self.X_ref[self.y_ref == idx][0]
        return sample.tolist()

    def text_to_sign_sequence(self, text: str, include_landmarks: bool = False) -> dict:
        words = re.findall(r"[a-zA-Z]+", text.lower())
        gloss_items = []

        for word in words:
            if word in STOP_WORDS:
                continue
            matched = self._match_sign(word)
            if matched:
                item = {"word": word, "type": "sign", "gloss": matched}
                if include_landmarks:
                    item["landmarks"] = self.get_sign_landmarks(matched)
                gloss_items.append(item)
            else:
                gloss_items.append(
                    build_fingerspell_sequence(word, include_landmarks=include_landmarks)
                )

        return {
            "input_text": text,
            "gloss_sequence": [
                g["gloss"] if g["type"] == "sign" else f"FS:{g['word'].upper()}"
                for g in gloss_items
            ],
            "items": gloss_items,
        }

    def transcribe_audio(self, audio_path: str) -> str:
        audio = _decode_audio_16k(audio_path, sampling_rate=16000)
        segments, _ = self.whisper.transcribe(audio, beam_size=5)
        return " ".join(seg.text.strip() for seg in segments).strip()

    def audio_to_sign_sequence(self, audio_path: str, include_landmarks: bool = False) -> dict:
        transcript = self.transcribe_audio(audio_path)
        result = self.text_to_sign_sequence(transcript, include_landmarks=include_landmarks)
        result["transcript"] = transcript
        return result
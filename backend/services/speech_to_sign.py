import json
import re
import numpy as np
from faster_whisper import WhisperModel

DATA_DIR = "data/processed"

# Common English filler words dropped in ISL glossing
STOP_WORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were",
    "to", "of", "in", "on", "at", "for", "with", "be",
}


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
        """Match a word to one of the 50 trained ISL signs."""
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
                gloss_items.append({
                    "word": word,
                    "type": "fingerspell",
                    "letters": list(word),
                })

        return {
            "input_text": text,
            "gloss_sequence": [
                g["gloss"] if g["type"] == "sign" else f"FS:{g['word'].upper()}"
                for g in gloss_items
            ],
            "items": gloss_items,
        }

    def transcribe_audio(self, audio_path: str) -> str:
        segments, _ = self.whisper.transcribe(audio_path, beam_size=5)
        return " ".join(seg.text.strip() for seg in segments).strip()

    def audio_to_sign_sequence(self, audio_path: str, include_landmarks: bool = False) -> dict:
        transcript = self.transcribe_audio(audio_path)
        result = self.text_to_sign_sequence(transcript, include_landmarks=include_landmarks)
        result["transcript"] = transcript
        return result
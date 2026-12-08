import os
import threading
import pyttsx3

try:
    from google import genai
except ImportError:
    genai = None


class GlossToSpeechService:
    def __init__(self, model_name="gemini-2.5-flash"):
        self.model_name = model_name
        self.cache = {}
        api_key = os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=api_key) if (genai and api_key) else None

    def glosses_to_sentence(self, glosses: list[str]) -> str:
        if not glosses:
            return ""
        key = " ".join(glosses).strip().lower()
        if key in self.cache:
            return self.cache[key]

        # Try Gemini API if key is configured
        if self.client:
            try:
                prompt = (
                    "Convert this Indian Sign Language (ISL) gloss sequence into a short, "
                    "natural, grammatically correct English sentence. Return ONLY the sentence.\n"
                    f"Glosses: {key}"
                )
                resp = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                )
                sentence = resp.text.strip()
                self.cache[key] = sentence
                return sentence
            except Exception as e:
                print(f"[LLM fallback] Gemini API error: {e}")

        # Offline template fallback
        sentence = " ".join(glosses).capitalize() + "."
        self.cache[key] = sentence
        return sentence

    def speak_async(self, text: str):
        """Speak text in a background thread so the webcam feed doesn't freeze."""
        if not text:
            return

        def _run():
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:
                pass
            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
            engine.say(text)
            engine.runAndWait()

        threading.Thread(target=_run, daemon=True).start()
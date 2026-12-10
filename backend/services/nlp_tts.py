import io
import os
import threading
import pyttsx3

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from google import genai
except ImportError:
    genai = None

try:
    from deep_translator import MyMemoryTranslator, GoogleTranslator
except ImportError:
    MyMemoryTranslator = None
    GoogleTranslator = None

try:
    from gtts import gTTS
except ImportError:
    gTTS = None

LANG_CODES = {
    "english": "en",
    "hindi": "hi",
    "malayalam": "ml",
    "tamil": "ta",
}

MYMEMORY_CODES = {
    "english": "en-GB",
    "hindi": "hi-IN",
    "malayalam": "ml-IN",
    "tamil": "ta-IN",
}

# Verified ISL gloss dictionary to prevent subtitle-idiom mistranslations
ISL_GLOSS_DICT = {
    # People & Family
    "boy": {"hindi": "लड़का", "malayalam": "ആൺകുട്ടി", "tamil": "சிறுவன்"},
    "girl": {"hindi": "लड़की", "malayalam": "പെൺകുട്ടി", "tamil": "சிறுமி"},
    "man": {"hindi": "आदमी", "malayalam": "പുരുഷൻ", "tamil": "ஆண்"},
    "woman": {"hindi": "महिला", "malayalam": "സ്ത്രീ", "tamil": "பெண்"},
    "child": {"hindi": "बच्चा", "malayalam": "കുട്ടി", "tamil": "குழந்தை"},
    "baby": {"hindi": "शिशु", "malayalam": "കുഞ്ഞ്", "tamil": "குழந்தை"},
    "mother": {"hindi": "माँ", "malayalam": "അമ്മ", "tamil": "அம்மா"},
    "father": {"hindi": "पिता", "malayalam": "അച്ഛൻ", "tamil": "அப்பா"},
    "brother": {"hindi": "भाई", "malayalam": "സഹോദരൻ", "tamil": "சகோதரன்"},
    "sister": {"hindi": "बहन", "malayalam": "സഹോദരി", "tamil": "சகோதரி"},
    "friend": {"hindi": "दोस्त", "malayalam": "സുഹൃത്ത്", "tamil": "நண்பர்"},
    "doctor": {"hindi": "डॉक्टर", "malayalam": "ഡോക്ടർ", "tamil": "மருத்துவர்"},
    "teacher": {"hindi": "शिक्षक", "malayalam": "അധ്യാപകൻ", "tamil": "ஆசிரியர்"},
    "student": {"hindi": "छात्र", "malayalam": "വിദ്യാർത്ഥി", "tamil": "மாணவர்"},
    # Greetings & Common Expressions
    "hello": {"hindi": "नमस्ते", "malayalam": "നമസ്കാരം", "tamil": "வணக்கம்"},
    "thank you": {"hindi": "धन्यवाद", "malayalam": "നന്ദി", "tamil": "நன்றி"},
    "sorry": {"hindi": "माफ़ कीजिए", "malayalam": "ക്ഷമിക്കണം", "tamil": "மன்னிக்கவும்"},
    "please": {"hindi": "कृपया", "malayalam": "ദയവായി", "tamil": "தயவுசெய்து"},
    "yes": {"hindi": "हाँ", "malayalam": "അതെ", "tamil": "ஆம்"},
    "no": {"hindi": "नहीं", "malayalam": "അല്ല", "tamil": "இல்லை"},
    "alright": {"hindi": "ठीक है", "malayalam": "ശരി", "tamil": "சரி"},
    "good morning": {"hindi": "सुप्रभात", "malayalam": "സുപ്രഭാതം", "tamil": "காலை வணக்கம்"},
    "good night": {"hindi": "शुभ रात्रि", "malayalam": "ശുഭരാത്രി", "tamil": "இனிய இரவு"},
    # Adjectives
    "happy": {"hindi": "खुश", "malayalam": "സന്തോഷം", "tamil": "மகிழ்ச்சி"},
    "sad": {"hindi": "दुखी", "malayalam": "സങ്കടം", "tamil": "சோகம்"},
    "good": {"hindi": "अच्छा", "malayalam": "നല്ലത്", "tamil": "நல்லது"},
    "bad": {"hindi": "बुरा", "malayalam": "മോശം", "tamil": "கெட்டது"},
    "loud": {"hindi": "ज़ोर से", "malayalam": "ഉച്ചത്തിൽ", "tamil": "சத்தமாக"},
    "quiet": {"hindi": "शांत", "malayalam": "നിശബ്ദം", "tamil": "அமைதியாக"},
    "beautiful": {"hindi": "सुंदर", "malayalam": "മനോഹരം", "tamil": "அழகான"},
    "ugly": {"hindi": "बदसूरत", "malayalam": "വിരൂപമായ", "tamil": "அசிங்கமான"},
    "deaf": {"hindi": "बहरा", "malayalam": "ബധിരൻ", "tamil": "காது கேளாதவர்"},
    "blind": {"hindi": "अंधा", "malayalam": "അന്ധൻ", "tamil": "பார்வையற்றவர்"},
    "big": {"hindi": "बड़ा", "malayalam": "വലുത്", "tamil": "பெரியது"},
    "small": {"hindi": "छोटा", "malayalam": "ചെറുത്", "tamil": "சிறியது"},
    "tall": {"hindi": "लंबा", "malayalam": "ഉയരമുള്ള", "tamil": "உயரமான"},
    "short": {"hindi": "छोटा", "malayalam": "കുറിയ", "tamil": "குட்டையான"},
    "hot": {"hindi": "गरम", "malayalam": "ചൂടുള്ള", "tamil": "சூடான"},
    "cold": {"hindi": "ठंडा", "malayalam": "തണുത്ത", "tamil": "குளிர்ந்த"},
    "new": {"hindi": "नया", "malayalam": "പുതിയ", "tamil": "புதிய"},
    "old": {"hindi": "पुराना", "malayalam": "പഴയ", "tamil": "பழைய"},
    "young": {"hindi": "जवान", "malayalam": "ചെറുപ്പമായ", "tamil": "இளமையான"},
    "clean": {"hindi": "साफ़", "malayalam": "വൃത്തിയുള്ള", "tamil": "சுத்தமான"},
    "dirty": {"hindi": "गंदा", "malayalam": "വൃത്തികെട്ട", "tamil": "அழுக்கான"},
    # Colors
    "red": {"hindi": "लाल", "malayalam": "ചുവപ്പ്", "tamil": "சிவப்பு"},
    "blue": {"hindi": "नीला", "malayalam": "നീല", "tamil": "நீலம்"},
    "green": {"hindi": "हरा", "malayalam": "പച്ച", "tamil": "பச்சை"},
    "yellow": {"hindi": "पीला", "malayalam": "മഞ്ഞ", "tamil": "மஞ்சள்"},
    "black": {"hindi": "काला", "malayalam": "കറുപ്പ്", "tamil": "கருப்பு"},
    "white": {"hindi": "सफ़ेद", "malayalam": "വെള്ള", "tamil": "வெள்ளை"},
    "grey": {"hindi": "स्लेटी", "malayalam": "ചാരനിറം", "tamil": "சாம்பல்"},
    "brown": {"hindi": "भूरा", "malayalam": "തവിട്ട്", "tamil": "பழுப்பு"},
    "orange": {"hindi": "नारंगी", "malayalam": "ഓറഞ്ച്", "tamil": "ஆரஞ்சு"},
    "pink": {"hindi": "गुलाबी", "malayalam": "പിങ്ക്", "tamil": "இளஞ்சிவப்பு"},
    # Transport, Places & Objects
    "train": {"hindi": "रेलगाड़ी", "malayalam": "തീവണ്ടി", "tamil": "ரயில்"},
    "bus": {"hindi": "बस", "malayalam": "ബസ്", "tamil": "பேருந்து"},
    "car": {"hindi": "कार", "malayalam": "കാർ", "tamil": "மகிழுந்து"},
    "house": {"hindi": "घर", "malayalam": "വീട്", "tamil": "வீடு"},
    "school": {"hindi": "स्कूल", "malayalam": "സ്കൂൾ", "tamil": "பள்ளி"},
    "hospital": {"hindi": "अस्पताल", "malayalam": "ആശുപത്രി", "tamil": "மருத்துவமனை"},
    "water": {"hindi": "पानी", "malayalam": "വെള്ളം", "tamil": "தண்ணீர்"},
    "food": {"hindi": "खाना", "malayalam": "ഭക്ഷണം", "tamil": "உணவு"},
    "book": {"hindi": "किताब", "malayalam": "പുസ്തകം", "tamil": "புத்தகம்"},
    "dog": {"hindi": "कुत्ता", "malayalam": "നായ", "tamil": "நாய்"},
    "cat": {"hindi": "बिल्ली", "malayalam": "പൂച്ച", "tamil": "பூனை"},
    "today": {"hindi": "आज", "malayalam": "ഇന്ന്", "tamil": "இன்று"},
    "tomorrow": {"hindi": "कल", "malayalam": "നാളെ", "tamil": "நாளை"},
}


def _has_non_ascii(text: str) -> bool:
    return any(ord(ch) > 127 for ch in text)


class GlossToSpeechService:
    def __init__(self, model_name="gemini-2.5-flash"):
        self.model_name = model_name
        self.cache = {}
        api_key = os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=api_key) if (genai and api_key) else None

    def glosses_to_sentence(self, glosses: list[str], language: str = "English") -> str:
        if not glosses:
            return ""

        gloss_str = " ".join(glosses).strip()
        lang_key = language.lower().strip()
        cache_key = (gloss_str.lower(), lang_key)
        if cache_key in self.cache:
            return self.cache[cache_key]

        base_sentence = gloss_str.capitalize() + "."
        if lang_key == "english":
            self.cache[cache_key] = base_sentence
            return base_sentence

        # 1. Exact lookup for single-word ISL glosses (avoids subtitle idioms like "Boy." -> "हे भगवान।")
        if len(glosses) == 1:
            single_word = glosses[0].lower().strip()
            if single_word in ISL_GLOSS_DICT and lang_key in ISL_GLOSS_DICT[single_word]:
                exact = ISL_GLOSS_DICT[single_word][lang_key] + "।" if lang_key == "hindi" else ISL_GLOSS_DICT[single_word][lang_key] + "."
                self.cache[cache_key] = exact
                return exact

        # 2. Try Gemini API if GEMINI_API_KEY is configured (best for multi-word grammar)
        if self.client:
            try:
                prompt = (
                    f"Convert these Indian Sign Language (ISL) glosses into a single short, "
                    f"natural, grammatically correct sentence in {language}. "
                    f"Return ONLY the translated sentence in {language} script, with no quotes or explanation.\n"
                    f"Glosses: {gloss_str}"
                )
                resp = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                )
                sentence = resp.text.strip()
                if sentence and _has_non_ascii(sentence):
                    self.cache[cache_key] = sentence
                    return sentence
            except Exception as e:
                print(f"[LLM fallback] Gemini API error: {e}")

        # 3. Try MyMemoryTranslator for multi-word sequences
        mm_target = MYMEMORY_CODES.get(lang_key)
        if MyMemoryTranslator is not None and mm_target:
            try:
                translated = MyMemoryTranslator(source="en-GB", target=mm_target).translate(gloss_str)
                if translated and _has_non_ascii(translated):
                    self.cache[cache_key] = translated
                    return translated
            except Exception as e:
                print(f"[MyMemory fallback] Error translating to {language}: {e}")

        # 4. Try GoogleTranslator as secondary API fallback
        target_code = LANG_CODES.get(lang_key, "en")
        if GoogleTranslator is not None:
            try:
                translated = GoogleTranslator(source="en", target=target_code).translate(gloss_str)
                if translated and _has_non_ascii(translated):
                    self.cache[cache_key] = translated
                    return translated
            except Exception as e:
                print(f"[GoogleTranslator fallback] Error translating to {language}: {e}")

        # 5. Offline word-by-word dictionary fallback
        words = [ISL_GLOSS_DICT.get(g.lower().strip(), {}).get(lang_key, g) for g in glosses]
        end_punct = "।" if lang_key == "hindi" else "."
        offline_sentence = " ".join(words) + end_punct
        self.cache[cache_key] = offline_sentence
        return offline_sentence

    def synthesize_mp3(self, text: str, language: str = "English") -> bytes:
        """Generate native MP3 audio bytes for English, Hindi, Malayalam, or Tamil."""
        if not text or gTTS is None:
            return b""
        try:
            lang_code = LANG_CODES.get(language.lower().strip(), "en")
            tld = "co.in" if lang_code == "en" else "com"
            buf = io.BytesIO()
            tts = gTTS(text=text, lang=lang_code, tld=tld)
            tts.write_to_fp(buf)
            return buf.getvalue()
        except Exception as e:
            print(f"[TTS error] Could not synthesize {language}: {e}")
            return b""

    def speak_async(self, text: str):
        """Offline fallback TTS for English."""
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
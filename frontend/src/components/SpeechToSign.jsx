import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  Loader2,
  Mic,
  MicOff,
  Pause,
  Play,
  Radio,
  Send,
  SkipForward,
  Upload,
  Volume2,
} from "lucide-react";
import {
  audioToSign,
  fetchAlphabetChart,
  fetchAlphabetLetter,
  fetchNumeralChart,
  fetchNumeralDigit,
  textToSign,
} from "../api";
import SignCanvas from "./SignCanvas";
import SignAvatar3D from "./SignAvatar3D";
import BlenderAvatar3D from "./BlenderAvatar3D";

const EXAMPLES = [
  "The boy saw a big bird on the boat",
  "Warm weather is alright today",
  "A boy is on the train",
  "Room B204",
];

const SPEECH_LANGS = [
  { code: "en-IN", label: "English (India)" },
  { code: "en-US", label: "English (US)" },
  { code: "en-GB", label: "English (UK)" },
];

function getSpeechRecognitionCtor() {
  if (typeof window === "undefined") return null;
  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

export default function SpeechToSign() {
  const speechSupported = Boolean(getSpeechRecognitionCtor());

  const [inputText, setInputText] = useState(EXAMPLES[0]);
  const [result, setResult] = useState(null);
  const [activeIdx, setActiveIdx] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [viewMode, setViewMode] = useState("3d");
  const [avatarStyle, setAvatarStyle] = useState("classic");
  const [isPlaying, setIsPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [activeLetterIdx, setActiveLetterIdx] = useState(0);
  const [showAlphabetChart, setShowAlphabetChart] = useState(false);
  const [chartTab, setChartTab] = useState("alpha");
  const [alphabetChart, setAlphabetChart] = useState([]);
  const [numeralChart, setNumeralChart] = useState([]);
  const [alphaLoading, setAlphaLoading] = useState(false);
  const [alphaError, setAlphaError] = useState("");

  // Live Stream speech receiver state
  const [speechLang, setSpeechLang] = useState("en-IN");
  const [autoTranslate, setAutoTranslate] = useState(true);
  const [isListening, setIsListening] = useState(false);
  const [liveStatus, setLiveStatus] = useState("");
  const [interimTranscript, setInterimTranscript] = useState("");
  const [liveHistory, setLiveHistory] = useState([]);

  // Refs to avoid stale closures and cleanly stop recognition on unmount
  const mountedRef = useRef(true);
  const recognitionRef = useRef(null);
  const isListeningRef = useRef(false);
  const fatalSpeechErrorRef = useRef(false);
  const restartTimerRef = useRef(null);
  const autoTranslateRef = useRef(autoTranslate);
  const speechLangRef = useRef(speechLang);
  const interimRef = useRef("");
  const translateInFlightRef = useRef(false);
  const queuedTextRef = useRef("");

  useEffect(() => {
    autoTranslateRef.current = autoTranslate;
  }, [autoTranslate]);

  useEffect(() => {
    speechLangRef.current = speechLang;
  }, [speechLang]);

  const queueLiveTranslation = useCallback(async (text) => {
    const clean = text.trim();
    if (!clean) return;

    if (translateInFlightRef.current) {
      queuedTextRef.current = clean;
      return;
    }

    translateInFlightRef.current = true;
    if (mountedRef.current) {
      setLoading(true);
      setError("");
      setLiveStatus(`Translating "${clean}"...`);
    }

    try {
      const data = await textToSign(clean, true);
      if (mountedRef.current) {
        setResult(data);
        setActiveIdx(0);
        setIsPlaying(true);
        setLiveStatus(`Signed: "${clean}"`);
      }
    } catch (err) {
      if (mountedRef.current) {
        const msg = err?.message || "Could not translate spoken text.";
        setError(
          msg.includes("Failed to fetch")
            ? "Failed to reach /api/sign/from-text. Check that the FastAPI uvicorn terminal is running."
            : msg
        );
      }
    } finally {
      translateInFlightRef.current = false;
      const next = queuedTextRef.current;
      if (next && mountedRef.current) {
        queuedTextRef.current = "";
        queueLiveTranslation(next);
      } else if (mountedRef.current) {
        setLoading(false);
      }
    }
  }, []);

  const stopLiveStream = useCallback(
    (flushPending = false) => {
      isListeningRef.current = false;
      if (restartTimerRef.current) {
        clearTimeout(restartTimerRef.current);
        restartTimerRef.current = null;
      }
      if (recognitionRef.current) {
        const rec = recognitionRef.current;
        rec.onstart = null;
        rec.onresult = null;
        rec.onerror = null;
        rec.onend = null;
        try {
          rec.stop();
        } catch {
          // Ignore if already stopped
        }
        recognitionRef.current = null;
      }

      const pending = interimRef.current.trim();
      interimRef.current = "";

      if (mountedRef.current) {
        setIsListening(false);
        setInterimTranscript("");
        if (!flushPending) {
          setLiveStatus("");
        }
      }

      if (flushPending && pending && mountedRef.current) {
        setInputText(pending);
        setLiveHistory((prev) => [...prev.slice(-4), pending]);
        if (autoTranslateRef.current) {
          queueLiveTranslation(pending);
        }
      }
    },
    [queueLiveTranslation]
  );

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      stopLiveStream(false);
    };
  }, [stopLiveStream]);

  const launchRecognition = useCallback(() => {
    const SpeechRecognitionCtor = getSpeechRecognitionCtor();
    if (!SpeechRecognitionCtor) {
      setError("Live speech streaming requires Chrome or Edge.");
      return;
    }

    const recognition = new SpeechRecognitionCtor();
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;
    recognition.lang = speechLangRef.current;

    recognition.onstart = () => {
      if (mountedRef.current) {
        setLiveStatus(`Listening (${speechLangRef.current}) — speak clearly...`);
      }
    };

    recognition.onresult = (event) => {
      let interim = "";
      let finalChunk = "";

      for (let i = event.resultIndex; i < event.results.length; i++) {
        const res = event.results[i];
        const transcript = res[0]?.transcript || "";
        if (res.isFinal) {
          finalChunk += `${transcript} `;
        } else {
          interim += transcript;
        }
      }

      const cleanInterim = interim.trim();
      const cleanFinal = finalChunk.trim();

      if (cleanFinal && mountedRef.current) {
        interimRef.current = "";
        setInterimTranscript("");
        setInputText(cleanFinal);
        setLiveHistory((prev) => [...prev.slice(-4), cleanFinal]);
        setLiveStatus(`Heard: "${cleanFinal}"`);
        if (autoTranslateRef.current) {
          queueLiveTranslation(cleanFinal);
        }
      } else if (cleanInterim && mountedRef.current) {
        interimRef.current = cleanInterim;
        setInterimTranscript(cleanInterim);
        setInputText(cleanInterim);
        setLiveStatus("Receiving speech...");
      }
    };

    recognition.onerror = (event) => {
      if (event.error === "no-speech") {
        if (mountedRef.current) {
          setLiveStatus("No speech detected yet — check your mic mute or speak closer.");
        }
        return;
      }
      if (event.error === "aborted") {
        return;
      }

      fatalSpeechErrorRef.current = true;
      stopLiveStream(false);

      if (!mountedRef.current) return;
      if (event.error === "not-allowed" || event.error === "service-not-allowed") {
        setError("Microphone permission denied. Allow mic access in the address bar and retry.");
      } else if (event.error === "audio-capture") {
        setError("No working microphone detected. Check Windows Sound → Input.");
      } else if (event.error === "network") {
        setError("Live speech recognition needs an internet connection in this browser.");
      } else {
        setError(`Speech recognition error: "${event.error}". Try starting the mic again.`);
      }
    };

    recognition.onend = () => {
      if (isListeningRef.current && !fatalSpeechErrorRef.current && mountedRef.current) {
        restartTimerRef.current = setTimeout(() => {
          if (!isListeningRef.current || !mountedRef.current) return;
          launchRecognition();
        }, 250);
      }
    };

    recognitionRef.current = recognition;
    try {
      recognition.start();
    } catch (err) {
      stopLiveStream(false);
      setError(`Could not start Live Mic (${err?.message || "unknown error"}).`);
    }
  }, [queueLiveTranslation, stopLiveStream]);

  function startLiveStream() {
    setError("");
    setInterimTranscript("");
    interimRef.current = "";
    fatalSpeechErrorRef.current = false;
    isListeningRef.current = true;
    setIsListening(true);
    setLiveStatus("Starting microphone...");
    launchRecognition();
  }

  async function handleTranslateText(e) {
    e?.preventDefault();
    if (!inputText.trim()) return;
    setLoading(true);
    setError("");
    try {
      const data = await textToSign(inputText, true);
      setResult(data);
      setActiveIdx(0);
      setIsPlaying(true);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleAudioUpload(e) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    stopLiveStream(false);
    setLoading(true);
    setError("");
    try {
      const data = await audioToSign(file, true);
      const transcript = data.transcript || "";
      setInputText(transcript);
      if (transcript.trim()) {
        setLiveHistory((prev) => [...prev.slice(-4), transcript.trim()]);
      }
      setResult(data);
      setActiveIdx(0);
      setIsPlaying(true);
    } catch (err) {
      const msg = err?.message || "Audio upload failed.";
      setError(
        msg.includes("Failed to fetch")
          ? "Failed to reach /api/sign/from-audio. Check the uvicorn PowerShell terminal for details."
          : msg
      );
    } finally {
      setLoading(false);
    }
  }

  const handleSequenceNext = useCallback(() => {
    if (!result?.items?.length) return;
    setActiveIdx((prev) => (prev + 1) % result.items.length);
  }, [result]);

  const activeItem = result?.items?.[activeIdx] || null;
  const activeFrames = activeItem?.landmarks || activeItem?.frames || [];
  const isFingerspell = Boolean(activeItem && activeItem.type !== "sign");
  const canRender3D = viewMode === "3d" && (!isFingerspell || activeFrames.length > 0);

  const letterSegments = useMemo(() => {
    if (!isFingerspell) return [];
    if (activeItem?.letter_segments?.length) return activeItem.letter_segments;
    return (activeItem?.letters || []).map((l, i) => ({
      letter: l.toUpperCase(),
      kind: /^\d$/.test(l) ? "numeral" : "letter",
      index: i,
      start_frame: i,
      end_frame: i,
      source: "parametric",
    }));
  }, [isFingerspell, activeItem]);

  useEffect(() => {
    setActiveLetterIdx(0);
  }, [activeItem]);

  const handleFrameChange = useCallback(
    (rawIdx) => {
      if (!isFingerspell || !letterSegments.length) return;
      const found = letterSegments.find(
        (seg) => rawIdx >= seg.start_frame && rawIdx <= seg.end_frame
      );
      if (found) {
        setActiveLetterIdx((prev) => (prev === found.index ? prev : found.index));
      }
    },
    [isFingerspell, letterSegments]
  );

  async function loadChartTab(tab) {
    if (tab === "alpha" && alphabetChart.length > 0) return;
    if (tab === "numeral" && numeralChart.length > 0) return;

    setAlphaLoading(true);
    setAlphaError("");
    try {
      if (tab === "alpha") {
        const data = await fetchAlphabetChart();
        setAlphabetChart(data.letters || []);
      } else {
        const data = await fetchNumeralChart();
        setNumeralChart(data.numerals || data.digits || data.letters || []);
      }
    } catch (err) {
      setAlphaError(
        err.message ||
          (tab === "alpha"
            ? "Failed to load A–Z alphabet chart."
            : "Failed to load 0–9 numeral chart.")
      );
    } finally {
      setAlphaLoading(false);
    }
  }

  async function handleToggleAlphabetChart() {
    const next = !showAlphabetChart;
    setShowAlphabetChart(next);
    if (next) {
      await loadChartTab(chartTab);
    }
  }

  async function handleSwitchChartTab(tab) {
    setChartTab(tab);
    setAlphaError("");
    await loadChartTab(tab);
  }

  async function handlePickSymbol(symbol, kind) {
    setAlphaLoading(true);
    setAlphaError("");
    try {
      const seq =
        kind === "numeral"
          ? await fetchNumeralDigit(symbol)
          : await fetchAlphabetLetter(symbol);
      setResult({
        input_text: symbol,
        gloss_sequence: [`FS:${symbol}`],
        items: [seq],
      });
      setActiveIdx(0);
      setActiveLetterIdx(0);
      setViewMode("3d");
      setIsPlaying(true);
      setError("");
    } catch (err) {
      setAlphaError(
        err.message ||
          `Failed to load ${kind === "numeral" ? "numeral" : "letter"} ${symbol}.`
      );
    } finally {
      setAlphaLoading(false);
    }
  }

  const activeLetterSeg = letterSegments[activeLetterIdx] || letterSegments[0] || null;
  const activeChart = chartTab === "numeral" ? numeralChart : alphabetChart;
  const realSymbolCount = activeChart.filter((c) => c.has_real_landmarks).length;
  const hasDigits = letterSegments.some((s) => s.kind === "numeral");
  const hasLetters = letterSegments.some((s) => s.kind !== "numeral");
  const isPureNumeral = hasDigits && !hasLetters;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
      {/* Left Column: Live Audio Receiver, Text Input & Gloss Sequence */}
      <div className="lg:col-span-5 flex flex-col gap-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">Speech &amp; Text to ISL</h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Speak live into your microphone, upload audio, or type English (and numbers) to animate 3D ISL signs.
          </p>
        </div>

        {/* Live Audio Receiver Card */}
        <div
          className={`p-3.5 rounded-2xl border transition ${
            isListening
              ? "bg-red-50/40 border-red-200 shadow-2xs"
              : "bg-[#FAF9F6] border-slate-200/80"
          } flex flex-col gap-3`}
        >
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-600">
              <Radio
                className={`w-3.5 h-3.5 ${
                  isListening ? "text-red-500 animate-pulse" : "text-teal-600"
                }`}
              />
              Live Audio Receiver
            </span>

            <select
              value={speechLang}
              disabled={isListening}
              onChange={(e) => setSpeechLang(e.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 disabled:opacity-60 focus:outline-none focus:ring-2 focus:ring-teal-500/30"
            >
              {SPEECH_LANGS.map((lang) => (
                <option key={lang.code} value={lang.code}>
                  {lang.label}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2.5">
            {!isListening ? (
              <button
                type="button"
                onClick={startLiveStream}
                disabled={!speechSupported}
                className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-slate-900 text-white text-xs font-semibold hover:bg-slate-800 disabled:opacity-40 transition cursor-pointer shrink-0"
              >
                <Mic className="w-3.5 h-3.5" />
                Start Live Mic
              </button>
            ) : (
              <button
                type="button"
                onClick={() => stopLiveStream(true)}
                className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-red-600 text-white text-xs font-semibold hover:bg-red-700 transition cursor-pointer shrink-0"
              >
                <MicOff className="w-3.5 h-3.5" />
                Stop Listening
              </button>
            )}

            <div className="flex-1 h-9 px-3 rounded-xl bg-white border border-slate-200/80 flex items-center gap-2 text-[11px] text-slate-500 truncate">
              <span
                className={`w-2 h-2 rounded-full shrink-0 ${
                  isListening ? "bg-red-500 animate-ping" : "bg-slate-300"
                }`}
              />
              <span className="truncate">
                {!speechSupported
                  ? "Use Chrome or Edge for live mic"
                  : isListening
                    ? interimTranscript
                      ? `"${interimTranscript}"`
                      : "Mic active — speak now"
                    : "Click Start Live Mic"}
              </span>
            </div>
          </div>

          <div className="flex items-center justify-between gap-2 text-[11px]">
            <label className="inline-flex items-center gap-1.5 font-medium text-slate-600 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={autoTranslate}
                onChange={(e) => setAutoTranslate(e.target.checked)}
                className="accent-teal-600 rounded"
              />
              Auto-sign on pause
            </label>

            {liveStatus && (
              <span className="inline-flex items-center gap-1 text-slate-500 truncate max-w-[240px]">
                <AlertCircle className="w-3 h-3 text-teal-600 shrink-0" />
                <span className="truncate">{liveStatus}</span>
              </span>
            )}
          </div>

          {liveHistory.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 pt-1.5 border-t border-slate-200/70">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400 mr-0.5">
                Recent:
              </span>
              {liveHistory.map((phrase, idx) => (
                <button
                  key={`${phrase}-${idx}`}
                  type="button"
                  onClick={() => {
                    setInputText(phrase);
                    queueLiveTranslation(phrase);
                  }}
                  className="text-[11px] px-2 py-0.5 rounded-lg bg-white border border-slate-200 text-slate-600 hover:border-teal-400 hover:text-teal-700 transition truncate max-w-[200px] cursor-pointer"
                  title={`Re-sign: ${phrase}`}
                >
                  {phrase}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Manual Text Input & File Upload */}
        <form onSubmit={handleTranslateText} className="flex flex-col gap-3">
          <textarea
            rows={2}
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            placeholder="Type an English sentence, room/bus number, or speak using Live Mic above..."
            className="w-full rounded-xl border border-slate-200 bg-slate-50/50 p-3 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-teal-500/30 focus:border-teal-500"
          />

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="submit"
              disabled={loading}
              className="flex items-center gap-2 px-4 py-2 rounded-xl bg-teal-600 text-white text-sm font-medium hover:bg-teal-700 disabled:opacity-50 transition cursor-pointer"
            >
              {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
              Translate to Sign
            </button>

            <label className="flex items-center gap-2 px-4 py-2 rounded-xl bg-white border border-slate-200 text-slate-700 text-sm font-medium hover:bg-slate-50 transition cursor-pointer">
              <Upload className="w-4 h-4 text-teal-600" />
              Upload Audio
              <input
                type="file"
                accept="audio/*"
                onChange={handleAudioUpload}
                className="hidden"
              />
            </label>
          </div>
        </form>

        {/* Quick Example Chips */}
        <div className="flex flex-wrap gap-1.5">
          {EXAMPLES.map((ex) => (
            <button
              key={ex}
              type="button"
              onClick={() => setInputText(ex)}
              className="text-xs px-2.5 py-1 rounded-lg bg-slate-100 text-slate-600 hover:bg-teal-50 hover:text-teal-700 transition cursor-pointer"
            >
              {ex}
            </button>
          ))}
        </div>

        {error && (
          <div className="p-3 rounded-xl bg-red-50 border border-red-200 text-xs text-red-700">
            {error}
          </div>
        )}

        {/* Gloss Sequence Output */}
        {result && (
          <div className="p-4 rounded-2xl bg-slate-50 border border-slate-200/80 flex flex-col gap-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                ISL Gloss Sequence
              </span>
              <span className="text-xs text-slate-400">
                Click any chip to inspect
              </span>
            </div>

            <div className="flex flex-wrap gap-2">
              {result.items.map((item, idx) => {
                const isSelected = idx === activeIdx;
                const isSign = item.type === "sign";
                return (
                  <button
                    key={`${item.word}-${idx}`}
                    type="button"
                    onClick={() => setActiveIdx(idx)}
                    className={`px-3 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                      isSelected
                        ? isSign
                          ? "bg-teal-600 text-white border-teal-600 shadow-xs"
                          : "bg-amber-500 text-white border-amber-500 shadow-xs"
                        : isSign
                          ? "bg-white text-teal-700 border-teal-200 hover:bg-teal-50"
                          : "bg-amber-50 text-amber-700 border-amber-200 hover:bg-amber-100"
                    }`}
                  >
                    {isSign ? item.gloss : `FS: ${item.word.toUpperCase()}`}
                  </button>
                );
              })}
            </div>

            {result.transcript && (
              <div className="flex items-center gap-2 text-xs text-slate-500 pt-1 border-t border-slate-200">
                <Volume2 className="w-3.5 h-3.5 text-teal-600 shrink-0" />
                <span>Transcript: &ldquo;{result.transcript}&rdquo;</span>
              </div>
            )}
          </div>
        )}
      </div>  

      {/* Right Column: 3D Avatar / 2D Landmark Animation Stage */}
      <div className="lg:col-span-7 flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-800">
            {canRender3D
              ? isFingerspell
                ? isPureNumeral
                  ? "Interactive 3D ISL Numerals"
                  : "Interactive 3D Fingerspelling"
                : "Interactive 3D Sign Avatar"
              : "2D Sign Animation Stage"}
          </h3>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleToggleAlphabetChart}
              className={`px-3 py-1.5 rounded-xl text-xs font-medium border transition cursor-pointer ${
                showAlphabetChart
                  ? "bg-amber-500 text-white border-amber-600 shadow-2xs"
                  : "bg-amber-50 text-amber-800 border-amber-200 hover:bg-amber-100"
              }`}
            >
              A–Z / 0–9 Chart
            </button>

            <div className="flex items-center gap-1.5 bg-slate-100 p-1 rounded-xl">
              <button
                type="button"
                onClick={() => setViewMode("3d")}
                className={`px-3 py-1 rounded-lg text-xs font-medium transition cursor-pointer ${
                  viewMode === "3d"
                    ? "bg-teal-600 text-white shadow-2xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                3D Avatar
              </button>
              <button
                type="button"
                onClick={() => setViewMode("2d")}
                className={`px-3 py-1 rounded-lg text-xs font-medium transition cursor-pointer ${
                  viewMode === "2d"
                    ? "bg-teal-600 text-white shadow-2xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                2D Skeleton
              </button>
              {viewMode === "3d" && (
  <div className="flex items-center gap-1 bg-slate-100 p-1 rounded-xl">
    <button
      type="button"
      onClick={() => setAvatarStyle("classic")}
      className={`px-2.5 py-1 rounded-lg text-xs font-medium transition cursor-pointer ${
        avatarStyle === "classic"
          ? "bg-slate-900 text-white shadow-2xs"
          : "text-slate-600 hover:text-slate-900"
      }`}
    >
      Classic
    </button>
    <button
      type="button"
      onClick={() => setAvatarStyle("blender")}
      className={`px-2.5 py-1 rounded-lg text-xs font-medium transition cursor-pointer ${
        avatarStyle === "blender"
          ? "bg-slate-900 text-white shadow-2xs"
          : "text-slate-600 hover:text-slate-900"
      }`}
    >
      Realistic
    </button>
  </div>
)}
            </div>
          </div>
        </div>

        {showAlphabetChart && (
          <div className="p-3 rounded-2xl bg-amber-50/70 border border-amber-200/80 flex flex-col gap-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-1 bg-amber-100/80 p-0.5 rounded-xl">
                <button
                  type="button"
                  onClick={() => handleSwitchChartTab("alpha")}
                  className={`px-2.5 py-1 rounded-lg font-semibold transition cursor-pointer ${
                    chartTab === "alpha"
                      ? "bg-white text-amber-900 shadow-2xs"
                      : "text-amber-700 hover:text-amber-900"
                  }`}
                >
                  A–Z Letters
                </button>
                <button
                  type="button"
                  onClick={() => handleSwitchChartTab("numeral")}
                  className={`px-2.5 py-1 rounded-lg font-semibold transition cursor-pointer ${
                    chartTab === "numeral"
                      ? "bg-white text-amber-900 shadow-2xs"
                      : "text-amber-700 hover:text-amber-900"
                  }`}
                >
                  0–9 Numerals
                </button>
              </div>

              <span className="text-amber-700">
                {alphaLoading
                  ? "Loading..."
                  : activeChart.length
                    ? `${realSymbolCount}/${activeChart.length} real MediaPipe`
                    : ""}
              </span>
            </div>

            {alphaError && (
              <p className="text-xs text-red-600">{alphaError}</p>
            )}

            {activeChart.length > 0 && (
              <div
                className={
                  chartTab === "numeral"
                    ? "grid grid-cols-5 sm:grid-cols-10 gap-1.5"
                    : "grid grid-cols-7 sm:grid-cols-[repeat(13,minmax(0,1fr))] gap-1"
                }
              >
                {activeChart.map((entry) => {
                  const selected =
                    isFingerspell &&
                    activeItem?.word?.toUpperCase() === entry.letter;
                  const entryKind =
                    entry.kind || (chartTab === "numeral" ? "numeral" : "letter");
                  return (
                    <button
                      key={entry.letter}
                      type="button"
                      onClick={() => handlePickSymbol(entry.letter, entryKind)}
                      title={`${entry.letter} (${entry.two_handed ? "2-hand" : "1-hand"}): ${entry.hint}`}
                      className={`${
                        chartTab === "numeral" ? "py-1.5" : "py-1"
                      } rounded-lg text-xs font-semibold border transition cursor-pointer ${
                        selected
                          ? "bg-amber-600 text-white border-amber-700 shadow-2xs"
                          : entry.has_real_landmarks
                            ? "bg-white text-slate-800 border-amber-300 hover:bg-amber-100"
                            : "bg-slate-50 text-slate-500 border-slate-200 hover:bg-slate-100"
                      }`}
                    >
                      {entry.letter}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {canRender3D ? (
          <>
            {isFingerspell && (
              <div className="px-3 py-2 rounded-xl bg-amber-50 border border-amber-200 text-xs text-amber-900 flex flex-col gap-1.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span>
                    {isPureNumeral
                      ? `3D ISL numeral playback for "${activeItem.word}".`
                      : hasDigits
                        ? `3D fingerspelling & numerals for "${activeItem.word}" (outside the 112-sign vocabulary).`
                        : `3D fingerspelling for "${activeItem.word}" (outside the 112-sign vocabulary).`}
                  </span>
                  <div className="flex flex-wrap items-center gap-1">
                    {letterSegments.map((seg) => {
                      const isCurrent = activeLetterSeg?.index === seg.index;
                      return (
                        <span
                          key={`${seg.letter}-${seg.index}`}
                          title={seg.hint || seg.source}
                          className={`px-1.5 py-0.5 rounded-md border font-semibold transition ${
                            isCurrent
                              ? "bg-amber-500 text-white border-amber-600 scale-105 shadow-2xs"
                              : "bg-white text-amber-800 border-amber-300"
                          }`}
                        >
                          {seg.letter}
                        </span>
                      );
                    })}
                  </div>
                </div>
                {activeLetterSeg?.hint && (
                  <p className="text-[11px] text-amber-800/90">
                    <span className="font-semibold">{activeLetterSeg.letter}</span>
                    {activeLetterSeg.kind === "numeral"
                      ? ` (numeral${typeof activeLetterSeg.two_handed === "boolean" ? `, ${activeLetterSeg.two_handed ? "2-hand" : "1-hand"}` : ""})`
                      : activeLetterSeg.two_handed === false
                        ? " (1-hand)"
                        : " (2-hand)"}
                    : {activeLetterSeg.hint}
                  </p>
                )}
              </div>
            )}

            {avatarStyle === "blender" ? (
  <BlenderAvatar3D
    frames={activeFrames}
    signLabel={
      isFingerspell
        ? `${isPureNumeral ? "Numeral" : "Fingerspell"}: ${(activeItem?.word || "").toUpperCase()}`
        : activeItem?.gloss || activeItem?.word || ""
    }
    isPlaying={isPlaying}
    speed={speed}
    onFrameChange={handleFrameChange}
  />
) : (
  <SignAvatar3D
    frames={activeFrames}
    signLabel={
      isFingerspell
        ? `${isPureNumeral ? "Numeral" : "Fingerspell"}: ${(activeItem?.word || "").toUpperCase()}`
        : activeItem?.gloss || activeItem?.word || ""
    }
    isPlaying={isPlaying}
    speed={speed}
    onFrameChange={handleFrameChange}
  />
)}

            <div className="flex flex-wrap items-center justify-between gap-2 p-2.5 rounded-xl bg-slate-50 border border-slate-200/80">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setIsPlaying((p) => !p)}
                  disabled={!activeFrames.length}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 text-white text-xs font-medium hover:bg-slate-800 disabled:opacity-40 transition cursor-pointer"
                >
                  {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  {isPlaying ? "Pause" : "Play"}
                </button>

                {result?.items?.length > 1 && (
                  <button
                    type="button"
                    onClick={handleSequenceNext}
                    className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-white border border-slate-200 text-slate-700 text-xs font-medium hover:bg-slate-100 transition cursor-pointer"
                  >
                    <SkipForward className="w-3.5 h-3.5 text-teal-600" />
                    Next Sign
                  </button>
                )}
              </div>

              <div className="flex items-center gap-1">
                <span className="text-[11px] font-medium text-slate-500 mr-1">Speed:</span>
                {[0.2, 0.3, 0.5, 1, 1.5].map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => setSpeed(s)}
                    className={`px-2 py-1 rounded-lg text-xs font-medium transition cursor-pointer ${
                      speed === s
                        ? "bg-teal-600 text-white"
                        : "bg-white border border-slate-200 text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    {s}x
                  </button>
                ))}
              </div>
            </div>
          </>
        ) : (
          <>
            {viewMode === "3d" && isFingerspell && (
              <div className="px-3 py-1.5 rounded-xl bg-amber-50 border border-amber-200 text-xs text-amber-800">
                Showing 2D fingerspelling chart for &ldquo;{activeItem.word}&rdquo; (not in the 112-sign 3D vocabulary).
              </div>
            )}
            <SignCanvas item={activeItem} onComplete={handleSequenceNext} />
          </>
        )}
      </div>
    </div>
  );
}
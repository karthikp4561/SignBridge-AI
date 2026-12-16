import { useEffect, useRef, useState } from "react";
import {
  Camera,
  CameraOff,
  CircleDot,
  Eye,
  Loader2,
  PauseCircle,
  Radio,
  Sparkles,
  Trash2,
  Undo2,
  Volume2,
  X,
} from "lucide-react";
import { glossesToSentence, predictSignFrames, speakRegionalText } from "../api";
import WebcamOverlay from "./WebcamOverlay";

const LANGUAGES = [
  { name: "English", code: "en-IN", native: "English" },
  { name: "Hindi", code: "hi-IN", native: "हिन्दी" },
  { name: "Malayalam", code: "ml-IN", native: "മലയാളം" },
  { name: "Tamil", code: "ta-IN", native: "தமிழ்" },
];

const WINDOW_SIZE = 30;
const SAMPLE_INTERVAL_MS = 65; // ~15.4 FPS -> 30 frames = ~1.95s window
const INFERENCE_GAP_MS = 280;

export default function LiveTranslator() {
  const videoRef = useRef(null);
  const streamRef = useRef(null);

  // Continuous live-mode refs (avoid stale closures in async loop & button handlers)
  const liveActiveRef = useRef(false);
  const samplerTimerRef = useRef(null);
  const ringBufferRef = useRef([]);
  const streakSignRef = useRef("");
  const streakCountRef = useRef(0);
  const lastCommittedSignRef = useRef("");
  const idleStreakRef = useRef(0);
  const hasUnprocessedGlossRef = useRef(false);

  const [cameraOn, setCameraOn] = useState(false);
  const [cameras, setCameras] = useState([]);
  const [selectedCamera, setSelectedCamera] = useState("");

  // Single-capture & live-continuous states
  const [liveMode, setLiveMode] = useState(false);
  const [bufferCount, setBufferCount] = useState(0);
  const [liveHud, setLiveHud] = useState({ sign: "", confidence: 0, status: "idle" });
  const [minConfidence, setMinConfidence] = useState(50);
  const [autoSpeak, setAutoSpeak] = useState(true);
  const [showOverlay, setShowOverlay] = useState(true);

  const [recording, setRecording] = useState(false);
  const [countdown, setCountdown] = useState(null);
  const [predicting, setPredicting] = useState(false);
  const [capturedCount, setCapturedCount] = useState(0);

  const [lastResult, setLastResult] = useState(null);
  const [glosses, setGlosses] = useState([]);
  const [sentence, setSentence] = useState("");
  const [language, setLanguage] = useState("English");
  const [generatingSentence, setGeneratingSentence] = useState(false);
  const [error, setError] = useState("");

  // Keep refs synced synchronously with React state
  const glossesRef = useRef(glosses);
  const languageRef = useRef(language);
  const minConfidenceRef = useRef(minConfidence);
  const autoSpeakRef = useRef(autoSpeak);

  useEffect(() => {
    glossesRef.current = glosses;
  }, [glosses]);

  useEffect(() => {
    languageRef.current = language;
  }, [language]);

  useEffect(() => {
    minConfidenceRef.current = minConfidence;
  }, [minConfidence]);

  useEffect(() => {
    autoSpeakRef.current = autoSpeak;
  }, [autoSpeak]);

  async function loadCameras() {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoDevices = devices.filter((d) => d.kind === "videoinput");
      setCameras(videoDevices);
      if (videoDevices.length && !selectedCamera) {
        setSelectedCamera(videoDevices[0].deviceId);
      }
    } catch {
      // Ignore enumeration errors before permission is granted
    }
  }

  useEffect(() => {
    loadCameras();
    navigator.mediaDevices?.addEventListener?.("devicechange", loadCameras);
    return () => {
      navigator.mediaDevices?.removeEventListener?.("devicechange", loadCameras);
      haltLiveLoop();
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
    };
  }, []);

  function speakFallback(text, langName) {
    if (!text || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const langObj = LANGUAGES.find((l) => l.name === langName) || LANGUAGES[0];
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = langObj.code;
    utterance.rate = 0.95;
    window.speechSynthesis.speak(utterance);
  }

  async function translateGlossList(targetGlosses, shouldSpeak) {
    if (!targetGlosses || targetGlosses.length === 0) return;
    const targetLang = languageRef.current;
    setGeneratingSentence(true);
    try {
      const res = await glossesToSentence(targetGlosses, false, targetLang);
      const translated = res.sentence || "";
      setSentence(translated);
      if (shouldSpeak && translated) {
        try {
          await speakRegionalText(translated, targetLang);
        } catch {
          speakFallback(translated, targetLang);
        }
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setGeneratingSentence(false);
    }
  }

  function haltLiveLoop() {
    liveActiveRef.current = false;
    if (samplerTimerRef.current) {
      clearInterval(samplerTimerRef.current);
      samplerTimerRef.current = null;
    }
    ringBufferRef.current = [];
    streakSignRef.current = "";
    streakCountRef.current = 0;
    lastCommittedSignRef.current = "";
    idleStreakRef.current = 0;
    setLiveMode(false);
    setBufferCount(0);
    setLiveHud({ sign: "", confidence: 0, status: "idle" });
  }

  async function stopLiveMode(triggerAutoSpeak = true) {
    haltLiveLoop();
    if (
      triggerAutoSpeak &&
      hasUnprocessedGlossRef.current &&
      glossesRef.current.length > 0
    ) {
      hasUnprocessedGlossRef.current = false;
      await translateGlossList(glossesRef.current, autoSpeakRef.current);
    }
  }

  async function startCamera(deviceId = selectedCamera) {
    setError("");
    haltLiveLoop();
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    try {
      const videoConstraints =
        typeof deviceId === "string" && deviceId
          ? { deviceId: { exact: deviceId }, width: 640, height: 480 }
          : { width: 640, height: 480 };

      const stream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
      setCameraOn(true);
      await loadCameras();
    } catch {
      setError("Camera access denied or selected webcam is unavailable.");
    }
  }

  async function stopCamera() {
    await stopLiveMode(true);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCameraOn(false);
  }

  function appendGloss(signWord) {
    if (!signWord || signWord === "unknown") return;
    const next = [...glossesRef.current, signWord];
    glossesRef.current = next;
    hasUnprocessedGlossRef.current = true;
    setGlosses(next);
  }

  async function startLiveMode() {
    if (!cameraOn || !videoRef.current || liveActiveRef.current) return;
    setError("");
    haltLiveLoop();

    liveActiveRef.current = true;
    setLiveMode(true);
    setLiveHud({ sign: "", confidence: 0, status: "buffering" });

    const offscreen = document.createElement("canvas");
    offscreen.width = 320;
    offscreen.height = 240;
    const ctx = offscreen.getContext("2d");

    samplerTimerRef.current = setInterval(() => {
      if (!liveActiveRef.current || !videoRef.current) return;
      if (videoRef.current.readyState < 2) return;

      ctx.drawImage(videoRef.current, 0, 0, 320, 240);
      const frameUrl = offscreen.toDataURL("image/jpeg", 0.72);
      const buf = ringBufferRef.current;
      buf.push(frameUrl);
      if (buf.length > WINDOW_SIZE) {
        buf.shift();
      }
      setBufferCount(buf.length);
    }, SAMPLE_INTERVAL_MS);

    while (liveActiveRef.current) {
      if (ringBufferRef.current.length < WINDOW_SIZE) {
        await new Promise((r) => setTimeout(r, 150));
        continue;
      }

      const snapshot = [...ringBufferRef.current];
      try {
        const res = await predictSignFrames(snapshot);
        if (!liveActiveRef.current) break;

        setLastResult(res);
        const topMatch = res?.top_predictions?.[0];
        const predSign =
          res?.prediction && res.prediction !== "unknown"
            ? res.prediction
            : topMatch?.sign || "unknown";
        const predConf = Number(topMatch?.confidence ?? 0);
        const threshold = minConfidenceRef.current;

        if (predSign !== "unknown" && predConf >= threshold) {
          idleStreakRef.current = 0;

          if (streakSignRef.current === predSign) {
            streakCountRef.current += 1;
          } else {
            streakSignRef.current = predSign;
            streakCountRef.current = 1;
          }

          if (streakCountRef.current >= 2 && lastCommittedSignRef.current !== predSign) {
            lastCommittedSignRef.current = predSign;
            appendGloss(predSign);
            setLiveHud({ sign: predSign, confidence: predConf, status: "committed" });
          } else {
            setLiveHud({
              sign: predSign,
              confidence: predConf,
              status: lastCommittedSignRef.current === predSign ? "locked" : "verifying",
            });
          }
        } else {
          streakSignRef.current = "";
          streakCountRef.current = 0;
          idleStreakRef.current += 1;

          setLiveHud({
            sign: predSign !== "unknown" ? predSign : "",
            confidence: predConf,
            status: "listening",
          });

          if (idleStreakRef.current >= 2) {
            lastCommittedSignRef.current = "";

            if (hasUnprocessedGlossRef.current && glossesRef.current.length > 0) {
              hasUnprocessedGlossRef.current = false;
              await translateGlossList(glossesRef.current, autoSpeakRef.current);
            }
          }
        }
      } catch (err) {
        if (liveActiveRef.current) {
          setError(err.message);
        }
      }

      await new Promise((r) => setTimeout(r, INFERENCE_GAP_MS));
    }
  }

  async function handleCaptureSign() {
    if (!cameraOn || !videoRef.current) return;
    haltLiveLoop();
    setError("");
    setCapturedCount(0);

    for (let c = 3; c >= 1; c--) {
      setCountdown(c);
      await new Promise((r) => setTimeout(r, 700));
    }
    setCountdown(null);
    setRecording(true);

    const offscreen = document.createElement("canvas");
    offscreen.width = 480;
    offscreen.height = 360;
    const ctx = offscreen.getContext("2d");
    const frames = [];

    for (let i = 0; i < WINDOW_SIZE; i++) {
      ctx.drawImage(videoRef.current, 0, 0, 480, 360);
      frames.push(offscreen.toDataURL("image/jpeg", 0.8));
      setCapturedCount(i + 1);
      await new Promise((r) => setTimeout(r, 60));
    }

    setRecording(false);
    setPredicting(true);

    try {
      const res = await predictSignFrames(frames);
      setLastResult(res);
      if (res.prediction && res.prediction !== "unknown") {
        appendGloss(res.prediction);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setPredicting(false);
    }
  }

  async function handleBuildSentence(speak = false) {
    if (!glossesRef.current.length) return;
    setError("");
    hasUnprocessedGlossRef.current = false;
    await translateGlossList(glossesRef.current, speak);
  }

  function removeGloss(idx) {
    const next = glossesRef.current.filter((_, i) => i !== idx);
    glossesRef.current = next;
    hasUnprocessedGlossRef.current = next.length > 0;
    setGlosses(next);
  }

  function undoLastGloss() {
    const next = glossesRef.current.slice(0, -1);
    glossesRef.current = next;
    hasUnprocessedGlossRef.current = next.length > 0;
    setGlosses(next);
    lastCommittedSignRef.current = "";
  }

  function clearAll() {
    glossesRef.current = [];
    setGlosses([]);
    setSentence("");
    setLastResult(null);
    lastCommittedSignRef.current = "";
    hasUnprocessedGlossRef.current = false;
  }

  const topMatches = lastResult?.top_predictions?.slice(0, 6) || [];

  return (
    <div className="flex flex-col gap-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-slate-100">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Live ISL Translator — Continuous Sign to Text & Speech
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Use <strong>Start Live Continuous</strong> for hands-free sentence signing, or capture individual signs step-by-step.
          </p>
        </div>

        {/* Continuous Mode Sensitivity & Auto-Speak Controls */}
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <div className="flex items-center gap-1.5 bg-slate-50 border border-slate-200 px-2.5 py-1.5 rounded-xl">
            <span className="text-slate-500 font-medium">Confidence:</span>
            {[50, 60, 70, 80].map((pct) => (
              <button
                key={pct}
                type="button"
                onClick={() => setMinConfidence(pct)}
                className={`px-2 py-0.5 rounded-lg font-semibold transition cursor-pointer ${
                  minConfidence === pct
                    ? "bg-teal-600 text-white"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {pct}%
              </button>
            ))}
          </div>

          <label className="flex items-center gap-1.5 bg-slate-50 border border-slate-200 px-3 py-1.5 rounded-xl cursor-pointer select-none">
            <input
              type="checkbox"
              checked={autoSpeak}
              onChange={(e) => setAutoSpeak(e.target.checked)}
              className="accent-teal-600 rounded"
            />
            <span className="font-medium text-slate-700">Auto-Speak on Pause</span>
          </label>
        </div>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-red-50 border border-red-200 text-xs text-red-700">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Webcam Feed & Top-6 Predictions */}
        <div className="lg:col-span-7 flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <h3 className="text-sm font-semibold text-slate-800">Webcam Input</h3>
              <button
                type="button"
                onClick={() => setShowOverlay((v) => !v)}
                className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-lg text-[11px] font-medium border transition cursor-pointer ${
                  showOverlay
                    ? "bg-teal-50 border-teal-200 text-teal-700"
                    : "bg-slate-50 border-slate-200 text-slate-500 hover:text-slate-800"
                }`}
              >
                <Eye className="w-3 h-3" />
                {showOverlay ? "Guide On" : "Guide Off"}
              </button>
            </div>

            {liveMode && (
              <span className="flex items-center gap-1.5 text-xs font-semibold text-teal-700">
                <Radio className="w-3.5 h-3.5 animate-pulse text-red-500" />
                Live Sliding Window ({bufferCount}/{WINDOW_SIZE} frames)
              </span>
            )}
            {recording && (
              <span className="flex items-center gap-1.5 text-xs font-semibold text-red-600">
                <CircleDot className="w-3.5 h-3.5 animate-pulse" />
                Capturing {capturedCount}/{WINDOW_SIZE} frames
              </span>
            )}
          </div>

          <div className="relative h-[340px] rounded-2xl border border-slate-200 bg-slate-900 overflow-hidden flex items-center justify-center">
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className={`w-full h-full object-cover scale-x-[-1] ${cameraOn ? "block" : "hidden"}`}
            />

            <WebcamOverlay
              videoRef={videoRef}
              cameraOn={cameraOn}
              enabled={showOverlay}
              statusPosition="bottom"
            />

            {!cameraOn && (
              <div className="flex flex-col items-center gap-3 text-slate-400">
                <CameraOff className="w-10 h-10 opacity-60" />
                <p className="text-xs">Camera is currently off</p>
              </div>
            )}

            {/* Live Continuous HUD Overlay */}
            {cameraOn && liveMode && (
              <div className="absolute top-3 left-3 right-3 flex items-center justify-between gap-2 pointer-events-none">
                <span className="px-3 py-1 rounded-xl bg-slate-950/80 backdrop-blur-xs border border-white/15 text-xs font-semibold text-white flex items-center gap-2">
                  <span className="w-2 h-2 rounded-full bg-red-500 animate-ping" />
                  {liveHud.status === "buffering"
                    ? `Warming up buffer (${bufferCount}/${WINDOW_SIZE})...`
                    : liveHud.status === "committed"
                      ? `Added: ${liveHud.sign.toUpperCase()} (${liveHud.confidence}%)`
                      : liveHud.status === "verifying"
                        ? `Confirming: ${liveHud.sign} (${liveHud.confidence}%)...`
                        : liveHud.status === "locked"
                          ? `Holding: ${liveHud.sign} (lower hands for next sign)`
                          : "Listening for sign..."}
                </span>
              </div>
            )}

            {countdown !== null && (
              <div className="absolute inset-0 bg-slate-900/50 flex items-center justify-center">
                <span className="text-7xl font-bold text-white drop-shadow-md">
                  {countdown}
                </span>
              </div>
            )}

            {predicting && (
              <div className="absolute inset-0 bg-slate-900/60 flex flex-col items-center justify-center gap-2 text-white">
                <Loader2 className="w-8 h-8 animate-spin text-teal-400" />
                <span className="text-xs font-medium">Recognizing sign...</span>
              </div>
            )}
          </div>

          {/* Camera Controls & Webcam Selector */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            {!cameraOn ? (
              <button
                onClick={() => startCamera()}
                className="flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-900 text-white text-xs font-medium hover:bg-slate-800 transition cursor-pointer"
              >
                <Camera className="w-4 h-4" />
                Start Camera
              </button>
            ) : (
              <div className="flex flex-wrap items-center gap-2">
                {!liveMode ? (
                  <button
                    onClick={startLiveMode}
                    disabled={recording || predicting || countdown !== null}
                    className="flex items-center gap-2 px-4 py-2 rounded-xl bg-teal-600 text-white text-xs font-semibold hover:bg-teal-700 disabled:opacity-50 transition cursor-pointer"
                  >
                    <Radio className="w-4 h-4" />
                    Start Live Continuous
                  </button>
                ) : (
                  <button
                    onClick={() => stopLiveMode(true)}
                    className="flex items-center gap-2 px-4 py-2 rounded-xl bg-amber-600 text-white text-xs font-semibold hover:bg-amber-700 transition cursor-pointer"
                  >
                    <PauseCircle className="w-4 h-4" />
                    Pause & Speak
                  </button>
                )}

                <button
                  onClick={handleCaptureSign}
                  disabled={liveMode || recording || predicting || countdown !== null}
                  className="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-white border border-slate-200 text-slate-700 text-xs font-medium hover:bg-slate-50 disabled:opacity-50 transition cursor-pointer"
                >
                  <CircleDot className="w-3.5 h-3.5 text-teal-600" />
                  {recording ? "Capturing..." : "Single Sign (3s)"}
                </button>

                <button
                  onClick={stopCamera}
                  className="px-3 py-2 rounded-xl bg-white border border-slate-200 text-slate-600 text-xs font-medium hover:bg-slate-50 transition cursor-pointer"
                >
                  Stop Camera
                </button>
              </div>
            )}

            {cameras.length > 0 && (
              <select
                value={selectedCamera}
                onChange={(e) => {
                  const newId = e.target.value;
                  setSelectedCamera(newId);
                  if (cameraOn) startCamera(newId);
                }}
                className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 max-w-[200px] truncate focus:outline-none focus:ring-2 focus:ring-teal-500/30"
              >
                {cameras.map((cam, idx) => (
                  <option key={cam.deviceId} value={cam.deviceId}>
                    {cam.label || `Camera ${idx + 1}`}
                  </option>
                ))}
              </select>
            )}
          </div>

          {/* Top-6 Predictions */}
          {topMatches.length > 0 && (
            <div className="p-4 rounded-2xl bg-[#FAF9F6] border border-slate-200/80 flex flex-col gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Top {topMatches.length} Matches (Click to append)
              </span>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                {topMatches.map((p, idx) => (
                  <button
                    key={`${p.sign}-${idx}`}
                    onClick={() => appendGloss(p.sign)}
                    className="p-2.5 rounded-xl bg-white border border-slate-200 hover:border-teal-400 text-left transition cursor-pointer"
                  >
                    <div className="flex items-center justify-between gap-1">
                      <p className="text-xs font-semibold text-slate-900 capitalize truncate">
                        {p.sign}
                      </p>
                      <span className="text-[10px] font-mono text-slate-400">#{idx + 1}</span>
                    </div>
                    <p className="text-[11px] font-medium text-teal-700 mt-0.5">
                      {p.confidence}% match
                    </p>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Right: Gloss Buffer & Sentence Translation */}
        <div className="lg:col-span-5 flex flex-col gap-4">
          <div className="p-4 rounded-2xl bg-[#FAF9F6] border border-slate-200/80 flex flex-col gap-3 min-h-[160px]">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Captured Gloss Sequence ({glosses.length})
              </span>
              {glosses.length > 0 && (
                <div className="flex items-center gap-3">
                  <button
                    onClick={undoLastGloss}
                    className="flex items-center gap-1 text-xs text-slate-600 hover:text-teal-700 transition cursor-pointer"
                  >
                    <Undo2 className="w-3.5 h-3.5" />
                    Undo
                  </button>
                  <button
                    onClick={clearAll}
                    className="flex items-center gap-1 text-xs text-slate-500 hover:text-red-600 transition cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    Clear
                  </button>
                </div>
              )}
            </div>

            {glosses.length === 0 ? (
              <p className="text-xs text-slate-400 my-auto text-center py-6">
                Start live mode or capture signs to build a sentence sequence.
              </p>
            ) : (
              <div className="flex flex-wrap gap-2">
                {glosses.map((g, idx) => (
                  <span
                    key={`${g}-${idx}`}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-teal-50 border border-teal-200 text-teal-800 text-xs font-semibold capitalize"
                  >
                    <span className="text-[10px] text-teal-500 font-mono">{idx + 1}.</span>
                    {g}
                    <button
                      onClick={() => removeGloss(idx)}
                      className="hover:text-red-600 cursor-pointer"
                      title="Remove gloss"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  </span>
                ))}
              </div>
            )}
          </div>

          {/* Regional Language Selector */}
          <div className="flex flex-col gap-1.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Output Language
            </span>
            <div className="grid grid-cols-4 gap-1.5">
              {LANGUAGES.map((lang) => (
                <button
                  key={lang.name}
                  onClick={() => setLanguage(lang.name)}
                  className={`py-1.5 px-2 rounded-xl text-xs font-medium transition cursor-pointer ${
                    language === lang.name
                      ? "bg-teal-600 text-white shadow-2xs"
                      : "bg-white border border-slate-200 text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {lang.native}
                </button>
              ))}
            </div>
          </div>

          {/* Action Buttons */}
          <div className="flex flex-wrap gap-2">
            <button
              onClick={() => handleBuildSentence(false)}
              disabled={!glosses.length || generatingSentence}
              className="flex-1 flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-teal-600 text-white text-xs font-medium hover:bg-teal-700 disabled:opacity-50 transition cursor-pointer"
            >
              {generatingSentence ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Sparkles className="w-4 h-4" />
              )}
              {generatingSentence ? "Translating..." : `Translate to ${language}`}
            </button>

            <button
              onClick={() => handleBuildSentence(true)}
              disabled={!glosses.length || generatingSentence}
              className="flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-white border border-slate-200 text-slate-700 text-xs font-medium hover:bg-slate-50 disabled:opacity-50 transition cursor-pointer"
            >
              <Volume2 className="w-4 h-4 text-teal-600" />
              Speak Aloud
            </button>
          </div>

          {/* Generated Natural Sentence */}
          <div className="p-5 rounded-2xl bg-white border border-teal-200/80 shadow-xs flex-1 flex flex-col justify-between min-h-[140px]">
            <span className="text-xs font-semibold uppercase tracking-wider text-teal-700">
              Translated Sentence ({language})
            </span>
            <p className="text-base font-medium text-slate-900 mt-2">
              {sentence || (
                <span className="text-slate-400 text-sm font-normal">
                  Sign two or more words in Live Continuous mode and pause—or click Translate to{" "}
                  {language}.
                </span>
              )}
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
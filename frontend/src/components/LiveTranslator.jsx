import { useEffect, useRef, useState } from "react";
import {
  Camera,
  CameraOff,
  CircleDot,
  Loader2,
  Sparkles,
  Trash2,
  Volume2,
  X,
} from "lucide-react";
import { glossesToSentence, predictSignFrames, speakRegionalText } from "../api";

export default function LiveTranslator() {
  const videoRef = useRef(null);
  const streamRef = useRef(null);

  const [cameraOn, setCameraOn] = useState(false);
  const [cameras, setCameras] = useState([]);
  const [selectedCamera, setSelectedCamera] = useState("");

  const [recording, setRecording] = useState(false);
  const [countdown, setCountdown] = useState(null);
  const [predicting, setPredicting] = useState(false);
  const [capturedCount, setCapturedCount] = useState(0);

  const [lastResult, setLastResult] = useState(null);
  const [glosses, setGlosses] = useState([]);
  const [sentence, setSentence] = useState("");
  const LANGUAGES = [
  { name: "English", code: "en-IN", native: "English" },
  { name: "Hindi", code: "hi-IN", native: "हिन्दी" },
  { name: "Malayalam", code: "ml-IN", native: "മലയാളം" },
  { name: "Tamil", code: "ta-IN", native: "தமிழ்" },
];
const [language, setLanguage] = useState("English");
  const [generatingSentence, setGeneratingSentence] = useState(false);
  const [error, setError] = useState("");

  // List connected webcams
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
      stopCamera();
    };
  }, []);

  async function startCamera(deviceId = selectedCamera) {
    setError("");
    stopCamera();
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

      // Refresh device list so full webcam names appear after permission is granted
      await loadCameras();
    } catch {
      setError("Camera access denied or selected webcam is unavailable.");
    }
  }

  function stopCamera() {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCameraOn(false);
  }

  async function handleCaptureSign() {
  if (!cameraOn || !videoRef.current) return;
  setError("");
  setCapturedCount(0);

  // 3-2-1 countdown so you can get your hands off the mouse and into position
  for (let c = 3; c >= 1; c--) {
    setCountdown(c);
    await new Promise((r) => setTimeout(r, 700));
  }
  setCountdown(null);
  setRecording(true);

  const offscreen = document.createElement("canvas");
  offscreen.width = 640;
  offscreen.height = 480;
  const ctx = offscreen.getContext("2d");
  const frames = [];

  for (let i = 0; i < 30; i++) {
    ctx.drawImage(videoRef.current, 0, 0, 640, 480);
    frames.push(offscreen.toDataURL("image/jpeg", 0.85));
    setCapturedCount(i + 1);
    await new Promise((r) => setTimeout(r, 60));
  }

  setRecording(false);
  setPredicting(true);

  try {
    const res = await predictSignFrames(frames);
    setLastResult(res);
    if (res.prediction && res.prediction !== "unknown") {
      setGlosses((prev) => [...prev, res.prediction]);
    }
  } catch (err) {
    setError(err.message);
  } finally {
    setPredicting(false);
  }
}
  function speakInBrowser(text, langName) {
  if (!text || !("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const langObj = LANGUAGES.find((l) => l.name === langName) || LANGUAGES[0];
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = langObj.code;
  utterance.rate = 0.95;
  window.speechSynthesis.speak(utterance);
 }

  async function handleBuildSentence(speak = false) {
  if (!glosses.length) return;
  setError("");
  setGeneratingSentence(true);
  try {
    const res = await glossesToSentence(glosses, false, language);
    const translated = res.sentence || "";
    setSentence(translated);
    if (speak && translated) {
      await speakRegionalText(translated, language);
    }
  } catch (err) {
    setError(err.message);
  } finally {
    setGeneratingSentence(false);
  }
}

  function removeGloss(idx) {
    setGlosses((prev) => prev.filter((_, i) => i !== idx));
  }

  function clearAll() {
    setGlosses([]);
    setSentence("");
    setLastResult(null);
  }

  return (
    <div className="flex flex-col gap-6">
      {/* Header */}
      <div className="pb-4 border-b border-slate-100">
        <h2 className="text-lg font-semibold text-slate-900">
          Live ISL Translator — Sign to Text & Speech
        </h2>
        <p className="text-xs text-slate-500 mt-0.5">
          Perform signs on camera to build a gloss sequence, then convert it into a natural English sentence and speak it aloud.
        </p>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-red-50 border border-red-200 text-xs text-red-700">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Webcam Feed & Top-3 Predictions */}
        <div className="lg:col-span-7 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-800">Webcam Input</h3>
            {recording && (
              <span className="flex items-center gap-1.5 text-xs font-semibold text-red-600">
                <CircleDot className="w-3.5 h-3.5 animate-pulse" />
                Capturing {capturedCount}/30 frames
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

            {!cameraOn && (
              <div className="flex flex-col items-center gap-3 text-slate-400">
                <CameraOff className="w-10 h-10 opacity-60" />
                <p className="text-xs">Camera is currently off</p>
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
              <div className="flex items-center gap-2">
                <button
                  onClick={handleCaptureSign}
                  disabled={recording || predicting || countdown !== null}
                  className="flex items-center gap-2 px-4 py-2 rounded-xl bg-teal-600 text-white text-xs font-medium hover:bg-teal-700 disabled:opacity-50 transition cursor-pointer"
                >
                  <CircleDot className="w-4 h-4" />
                  {recording ? "Capturing..." : "Capture Sign"}
                </button>
                <button
                  onClick={stopCamera}
                  className="px-3.5 py-2 rounded-xl bg-white border border-slate-200 text-slate-700 text-xs font-medium hover:bg-slate-50 transition cursor-pointer"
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
                className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 max-w-[220px] truncate focus:outline-none focus:ring-2 focus:ring-teal-500/30"
              >
                {cameras.map((cam, idx) => (
                  <option key={cam.deviceId} value={cam.deviceId}>
                    {cam.label || `Camera ${idx + 1}`}
                  </option>
                ))}
              </select>
            )}
          </div>

          {/* Top-3 Predictions */}
          {lastResult?.top_predictions?.length > 0 && (
            <div className="p-4 rounded-2xl bg-[#FAF9F6] border border-slate-200/80 flex flex-col gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Top Matches (Click to add)
              </span>
              <div className="grid grid-cols-3 gap-2">
                {lastResult.top_predictions.map((p) => (
                  <button
                    key={p.sign}
                    onClick={() => setGlosses((prev) => [...prev, p.sign])}
                    className="p-2.5 rounded-xl bg-white border border-slate-200 hover:border-teal-400 text-left transition cursor-pointer"
                  >
                    <p className="text-xs font-semibold text-slate-900 capitalize">
                      {p.sign}
                    </p>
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
                Captured Gloss Buffer
              </span>
              {glosses.length > 0 && (
                <button
                  onClick={clearAll}
                  className="flex items-center gap-1 text-xs text-slate-500 hover:text-red-600 transition cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Clear
                </button>
              )}
            </div>

            {glosses.length === 0 ? (
              <p className="text-xs text-slate-400 my-auto text-center py-6">
                Captured signs will appear here in sequence.
              </p>
            ) : (
              <div className="flex flex-wrap gap-2">
                {glosses.map((g, idx) => (
                  <span
                    key={`${g}-${idx}`}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-teal-50 border border-teal-200 text-teal-800 text-xs font-semibold capitalize"
                  >
                    {g}
                    <button
                      onClick={() => removeGloss(idx)}
                      className="hover:text-red-600 cursor-pointer"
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
                  Capture one or more signs and click Translate to {language}.
                </span>
              )}
            </p>
          </div>
          </div>
      </div>
    </div>
  );
}
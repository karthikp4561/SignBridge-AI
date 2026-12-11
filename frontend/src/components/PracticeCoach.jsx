import { useEffect, useRef, useState } from "react";
import {
  Calendar,
  Camera,
  CameraOff,
  CheckCircle2,
  CircleDot,
  Lightbulb,
  Loader2,
  Pause,
  Play,
  RotateCcw,
} from "lucide-react";
import { evaluateSignFrames, fetchSigns, textToSign } from "../api";
import SignCanvas from "./SignCanvas";
import SignAvatar3D from "./SignAvatar3D";

export default function PracticeCoach() {
  const [signs, setSigns] = useState([]);
  const [selectedSign, setSelectedSign] = useState("good");
  const [refItem, setRefItem] = useState(null);
  const [viewMode, setViewMode] = useState("3d");
  const [isPlaying, setIsPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);

  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const [cameraOn, setCameraOn] = useState(false);
  const [cameras, setCameras] = useState([]);
  const [selectedCamera, setSelectedCamera] = useState("");

  const [countdown, setCountdown] = useState(null);
  const [recording, setRecording] = useState(false);
  const [evaluating, setEvaluating] = useState(false);
  const [capturedCount, setCapturedCount] = useState(0);
  const [evaluation, setEvaluation] = useState(null);
  const [error, setError] = useState("");

  // Load 55 available signs
  useEffect(() => {
    fetchSigns()
      .then((data) => {
        const list = data.signs || data || [];
        setSigns(list);
        if (list.length && !list.includes("good")) {
          setSelectedSign(list[0]);
        }
      })
      .catch(() => setError("Could not load sign list from backend."));
  }, []);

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
    };
  }, []);

  // Load reference landmark animation whenever target sign changes
  useEffect(() => {
    if (!selectedSign) return;
    setEvaluation(null);
    setIsPlaying(true);
    textToSign(selectedSign, true)
      .then((data) => {
        const match = data.items?.find((i) => i.type === "sign");
        setRefItem(match || null);
      })
      .catch(() => setRefItem(null));
  }, [selectedSign]);

  // Clean up webcam on unmount
  useEffect(() => {
    return () => stopCamera();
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

  async function handleStartPractice() {
    if (!cameraOn || !videoRef.current) return;
    setError("");
    setEvaluation(null);
    setCapturedCount(0);

    // 3-2-1 countdown
    for (let c = 3; c >= 1; c--) {
      setCountdown(c);
      await new Promise((r) => setTimeout(r, 800));
    }
    setCountdown(null);
    setRecording(true);

    // Capture 30 lightweight frames (~2 seconds)
    const offscreen = document.createElement("canvas");
    offscreen.width = 320;
    offscreen.height = 240;
    const ctx = offscreen.getContext("2d");
    const frames = [];

    for (let i = 0; i < 30; i++) {
      ctx.drawImage(videoRef.current, 0, 0, 320, 240);
      frames.push(offscreen.toDataURL("image/jpeg", 0.7));
      setCapturedCount(i + 1);
      await new Promise((r) => setTimeout(r, 65));
    }

    setRecording(false);
    setEvaluating(true);

    try {
      const res = await evaluateSignFrames(1, selectedSign, frames);
      setEvaluation(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setEvaluating(false);
    }
  }

  const refFrames = refItem?.landmarks || refItem?.frames || [];
  const score = Math.round(evaluation?.score ?? 0);
  const ringOffset = 251.2 - (251.2 * score) / 100;
  const regionScores = evaluation?.region_scores || {};

  return (
    <div className="flex flex-col gap-6">
      {/* Top Bar: Sign Selector */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-100">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Practice Session — Adaptive Learning Coach
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Inspect the 3D reference sign on the left, then perform it on camera for DTW scoring and feedback.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <label className="text-xs font-medium text-slate-600">Target Sign:</label>
          <select
            value={selectedSign}
            onChange={(e) => setSelectedSign(e.target.value)}
            className="rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-sm font-medium text-slate-800 focus:outline-none focus:ring-2 focus:ring-teal-500/30 focus:border-teal-500"
          >
            {signs.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-red-50 border border-red-200 text-xs text-red-700">
          {error}
        </div>
      )}

      {/* Side-by-Side Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Left: Reference Sign Animation (3D Avatar / 2D Skeleton) */}
        <div className="flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-slate-800">
              {viewMode === "3d" ? "3D Reference Sign Avatar" : "2D Reference Skeleton"}
            </h3>

            <div className="flex items-center gap-1 bg-slate-100 p-1 rounded-xl">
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
            </div>
          </div>

          {viewMode === "3d" ? (
            <>
              <SignAvatar3D
                frames={refFrames}
                signLabel={selectedSign}
                isPlaying={isPlaying}
                speed={speed}
              />

              {/* 3D Playback & Speed Controls */}
              <div className="flex flex-wrap items-center justify-between gap-2 p-2.5 rounded-xl bg-slate-50 border border-slate-200/80">
                <button
                  type="button"
                  onClick={() => setIsPlaying((p) => !p)}
                  disabled={!refFrames.length}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 text-white text-xs font-medium hover:bg-slate-800 disabled:opacity-40 transition cursor-pointer"
                >
                  {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  {isPlaying ? "Pause" : "Play"}
                </button>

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
            <SignCanvas item={refItem} />
          )}
        </div>

        {/* Right: Live Webcam Practice */}
        <div className="flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-800">Your Live Webcam Practice</h3>
            {recording && (
              <span className="flex items-center gap-1.5 text-xs font-semibold text-red-600">
                <CircleDot className="w-3.5 h-3.5 animate-pulse" />
                Recording {capturedCount}/30 frames
              </span>
            )}
          </div>

          <div className="relative h-[400px] rounded-2xl border border-slate-200 bg-slate-900 overflow-hidden flex items-center justify-center">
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

            {evaluating && (
              <div className="absolute inset-0 bg-slate-900/60 flex flex-col items-center justify-center gap-2 text-white">
                <Loader2 className="w-8 h-8 animate-spin text-teal-400" />
                <span className="text-xs font-medium">Analyzing landmarks with DTW...</span>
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
                  onClick={handleStartPractice}
                  disabled={recording || evaluating || countdown !== null}
                  className="flex items-center gap-2 px-4 py-2 rounded-xl bg-teal-600 text-white text-xs font-medium hover:bg-teal-700 disabled:opacity-50 transition cursor-pointer"
                >
                  <CircleDot className="w-4 h-4" />
                  {recording ? "Recording..." : "Record Practice"}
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
        </div>
      </div>

      {/* Bottom Card: Evaluation & Coach Feedback */}
      {evaluation && (
        <div className="mt-2 p-5 rounded-2xl bg-[#FAF9F6] border border-slate-200/80 grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
          {/* Circular Score Ring */}
          <div className="lg:col-span-3 flex items-center gap-4">
            <div className="relative w-24 h-24 shrink-0">
              <svg className="w-24 h-24 -rotate-90" viewBox="0 0 96 96">
                <circle cx="48" cy="48" r="40" fill="none" stroke="#E2E8F0" strokeWidth="8" />
                <circle
                  cx="48"
                  cy="48"
                  r="40"
                  fill="none"
                  stroke={score >= 75 ? "#0D9488" : score >= 50 ? "#F59E0B" : "#EF4444"}
                  strokeWidth="8"
                  strokeLinecap="round"
                  strokeDasharray="251.2"
                  strokeDashoffset={ringOffset}
                />
              </svg>
              <div className="absolute inset-0 flex flex-col items-center justify-center">
                <span className="text-xl font-bold text-slate-900">{score}</span>
                <span className="text-[10px] text-slate-400">/ 100</span>
              </div>
            </div>
            <div>
              <p className="text-xs font-medium text-slate-500">Overall Score</p>
              <p className="text-sm font-semibold text-teal-700 mt-0.5 flex items-center gap-1">
                <CheckCircle2 className="w-4 h-4" />
                {score >= 80 ? "Great Match" : score >= 60 ? "Good Progress" : "Keep Practicing"}
              </p>
            </div>
          </div>

          {/* Region Pills */}
          <div className="lg:col-span-3 flex flex-col gap-2">
            {[
              { label: "Right Hand", val: regionScores.right_hand },
              { label: "Left Hand", val: regionScores.left_hand },
              { label: "Posture", val: regionScores.posture ?? regionScores.pose },
            ].map(({ label, val }) => (
              <div
                key={label}
                className="flex items-center justify-between px-3 py-1.5 rounded-xl bg-white border border-slate-200 text-xs"
              >
                <span className="font-medium text-slate-700">{label}</span>
                <span className="font-semibold text-teal-700">
                  {val !== undefined ? `${Math.round(val)}%` : "—"}
                </span>
              </div>
            ))}
          </div>

          {/* Feedback & SM-2 Schedule */}
          <div className="lg:col-span-6 flex flex-col gap-2.5">
            <div className="p-3.5 rounded-xl bg-white border border-slate-200 text-xs text-slate-700 flex items-start gap-2.5">
              <Lightbulb className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
              <div>
                <span className="font-semibold text-slate-900">Coach Feedback: </span>
                {Array.isArray(evaluation.feedback)
                  ? evaluation.feedback.join(" ")
                  : evaluation.feedback || "Solid attempt!"}
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 rounded-xl bg-white border border-slate-200 text-xs text-slate-600">
              <span className="flex items-center gap-2">
                <Calendar className="w-4 h-4 text-teal-600" />
                Next Review: In{" "}
                <strong className="text-slate-900">
                  {evaluation.sm2?.interval_days ?? 1} day(s)
                </strong>{" "}
                · Ease Factor: {evaluation.sm2?.ease_factor?.toFixed(2) ?? "2.50"}
              </span>

              <button
                onClick={handleStartPractice}
                className="flex items-center gap-1 text-teal-700 font-semibold hover:underline cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Practice Again
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
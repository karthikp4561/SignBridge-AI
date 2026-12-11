import { useEffect, useMemo, useRef, useState } from "react";
import {
  Calendar,
  Camera,
  CameraOff,
  CheckCircle2,
  ChevronRight,
  CircleDot,
  Layers,
  Lightbulb,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  X,
} from "lucide-react";
import { evaluateSignFrames, fetchSigns, fetchUserProgress, textToSign } from "../api";
import SignCanvas from "./SignCanvas";
import SignAvatar3D from "./SignAvatar3D";

const TRACK_DEFINITIONS = [
  {
    id: "greetings",
    title: "Greetings & Basics",
    keywords: [
      "hello",
      "goodmorning",
      "good",
      "thank you",
      "thanks",
      "please",
      "sorry",
      "yes",
      "no",
      "alright",
      "welcome",
      "bye",
      "namaste",
    ],
  },
  {
    id: "people",
    title: "People & Family",
    keywords: [
      "boy",
      "girl",
      "man",
      "woman",
      "father",
      "mother",
      "brother",
      "sister",
      "friend",
      "teacher",
      "student",
      "baby",
      "family",
      "person",
      "child",
      "doctor",
      "police",
      "you",
      "i",
      "we",
      "they",
    ],
  },
  {
    id: "descriptions",
    title: "Feelings & Qualities",
    keywords: [
      "happy",
      "sad",
      "beautiful",
      "ugly",
      "loud",
      "quiet",
      "big",
      "small",
      "hot",
      "cold",
      "bad",
      "new",
      "old",
      "fast",
      "slow",
      "clean",
      "dirty",
      "sick",
      "hungry",
      "thirsty",
      "who",
      "what",
      "where",
      "when",
      "why",
      "how",
    ],
  },
  {
    id: "travel",
    title: "Travel, Places & Time",
    keywords: [
      "train",
      "boat",
      "car",
      "bus",
      "aeroplane",
      "airplane",
      "bicycle",
      "bike",
      "home",
      "house",
      "school",
      "college",
      "hospital",
      "market",
      "shop",
      "office",
      "today",
      "tomorrow",
      "yesterday",
      "morning",
      "night",
      "time",
      "day",
      "week",
      "year",
    ],
  },
  {
    id: "everyday",
    title: "Everyday Actions & Objects",
    keywords: [], // Catch-all for remaining signs in the 55-sign model
  },
];

export default function PracticeCoach({
  initialSign = "",
  reviewQueue = [],
  onClearQueue,
}) {
  const [signs, setSigns] = useState([]);
  const [progressMap, setProgressMap] = useState({});
  const [activeTrack, setActiveTrack] = useState("all");
  const [selectedSign, setSelectedSign] = useState(initialSign || "good");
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

  async function refreshProgressMap() {
    try {
      const data = await fetchUserProgress(1);
      if (Array.isArray(data)) {
        const map = {};
        data.forEach((entry) => {
          map[entry.sign_name] = entry;
        });
        setProgressMap(map);
      }
    } catch {
      // Non-blocking if user has no attempts yet
    }
  }

  // Load 55 available signs and user mastery progress
  useEffect(() => {
    fetchSigns()
      .then((data) => {
        const list = data.signs || data || [];
        setSigns(list);
        if (!initialSign && list.length && !list.includes("good")) {
          setSelectedSign(list[0]);
        }
      })
      .catch(() => setError("Could not load sign list from backend."));

    refreshProgressMap();
  }, []);

  // Sync incoming sign from Review & Progress dashboard
  useEffect(() => {
    if (initialSign) {
      setSelectedSign(initialSign);
      setActiveTrack(reviewQueue.length > 0 ? "due" : "all");
    }
  }, [initialSign, reviewQueue]);

  // Classify all 55 signs into guided curriculum modules
  const tracks = useMemo(() => {
    const assigned = new Set();
    const built = TRACK_DEFINITIONS.map((def) => {
      if (def.id === "everyday") {
        return { ...def, signs: [] };
      }
      const matched = signs.filter((s) => {
        const norm = s.toLowerCase().trim();
        if (def.keywords.includes(norm)) {
          assigned.add(s);
          return true;
        }
        return false;
      });
      return { ...def, signs: matched };
    });

    const everydayTrack = built.find((t) => t.id === "everyday");
    if (everydayTrack) {
      everydayTrack.signs = signs.filter((s) => !assigned.has(s));
    }

    return built.filter((t) => t.signs.length > 0);
  }, [signs]);

  // Active filtered list of signs for dropdown & Next Sign stepping
  const filteredSigns = useMemo(() => {
    if (activeTrack === "due" && reviewQueue.length > 0) {
      return reviewQueue;
    }
    if (activeTrack === "all") {
      return signs;
    }
    const found = tracks.find((t) => t.id === activeTrack);
    return found ? found.signs : signs;
  }, [activeTrack, reviewQueue, signs, tracks]);

  const currentIdx = filteredSigns.indexOf(selectedSign);
  const nextSign =
    filteredSigns.length > 1
      ? filteredSigns[(currentIdx >= 0 ? currentIdx + 1 : 0) % filteredSigns.length]
      : null;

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

    for (let c = 3; c >= 1; c--) {
      setCountdown(c);
      await new Promise((r) => setTimeout(r, 800));
    }
    setCountdown(null);
    setRecording(true);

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
      await refreshProgressMap();
    } catch (err) {
      setError(err.message);
    } finally {
      setEvaluating(false);
    }
  }

  function handleSelectTrack(trackId) {
    setActiveTrack(trackId);
    if (trackId === "due" && reviewQueue.length > 0) {
      if (!reviewQueue.includes(selectedSign)) setSelectedSign(reviewQueue[0]);
      return;
    }
    if (trackId === "all") return;
    const found = tracks.find((t) => t.id === trackId);
    if (found && found.signs.length > 0 && !found.signs.includes(selectedSign)) {
      const firstUnmastered =
        found.signs.find((s) => (progressMap[s]?.last_score || 0) < 80) || found.signs[0];
      setSelectedSign(firstUnmastered);
    }
  }

  const refFrames = refItem?.landmarks || refItem?.frames || [];
  const score = Math.round(evaluation?.score ?? 0);
  const ringOffset = 251.2 - (251.2 * score) / 100;
  const regionScores = evaluation?.region_scores || {};
  const totalMastered = signs.filter((s) => (progressMap[s]?.last_score || 0) >= 80).length;

  return (
    <div className="flex flex-col gap-6">
      {/* Top Bar: Title, Target Sign & Next Sign Stepper */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-100">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Practice Session — Guided Curriculum & Learning Coach
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Choose a lesson module below, inspect the 60 FPS 3D avatar, and perform the sign for DTW feedback.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="text-xs font-medium text-slate-600">Target Sign:</label>
          <select
            value={selectedSign}
            onChange={(e) => setSelectedSign(e.target.value)}
            className="rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-sm font-medium text-slate-800 capitalize focus:outline-none focus:ring-2 focus:ring-teal-500/30 focus:border-teal-500"
          >
            {filteredSigns.map((s) => {
              const mastered = (progressMap[s]?.last_score || 0) >= 80;
              return (
                <option key={s} value={s}>
                  {s} {mastered ? "✓" : ""}
                </option>
              );
            })}
          </select>

          {nextSign && (
            <button
              type="button"
              onClick={() => setSelectedSign(nextSign)}
              className="flex items-center gap-1 px-3 py-2 rounded-xl bg-white border border-slate-200 text-xs font-semibold text-slate-700 hover:border-teal-500 hover:text-teal-700 transition cursor-pointer"
              title={`Advance to ${nextSign}`}
            >
              Next: <span className="capitalize">{nextSign}</span>
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Guided Lesson Tracks Strip */}
      {tracks.length > 0 && (
        <div className="flex flex-col gap-2.5">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              <Layers className="w-3.5 h-3.5 text-teal-600" />
              Guided ISL Lesson Tracks
            </span>
            <span className="text-xs text-slate-500">
              Overall Mastery:{" "}
              <strong className="text-teal-700">
                {totalMastered} / {signs.length}
              </strong>
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
            {/* All Signs Pill */}
            <button
              type="button"
              onClick={() => handleSelectTrack("all")}
              className={`p-3 rounded-xl border text-left transition cursor-pointer flex flex-col justify-between gap-2 ${
                activeTrack === "all"
                  ? "bg-teal-50/90 border-teal-500 shadow-2xs"
                  : "bg-[#FAF9F6] border-slate-200/80 hover:border-slate-300"
              }`}
            >
              <span className="text-xs font-semibold text-slate-900">All Vocabulary</span>
              <div>
                <div className="flex justify-between text-[11px] text-slate-500 mb-1">
                  <span>
                    {totalMastered}/{signs.length} mastered
                  </span>
                </div>
                <div className="w-full h-1.5 rounded-full bg-slate-200 overflow-hidden">
                  <div
                    className="h-full bg-teal-600 rounded-full transition-all"
                    style={{
                      width: `${signs.length ? Math.round((totalMastered / signs.length) * 100) : 0}%`,
                    }}
                  />
                </div>
              </div>
            </button>

            {/* Curriculum Tracks */}
            {tracks.map((track) => {
              const masteredInTrack = track.signs.filter(
                (s) => (progressMap[s]?.last_score || 0) >= 80
              ).length;
              const pct = Math.round((masteredInTrack / track.signs.length) * 100);
              const isSelected = activeTrack === track.id;

              return (
                <button
                  key={track.id}
                  type="button"
                  onClick={() => handleSelectTrack(track.id)}
                  className={`p-3 rounded-xl border text-left transition cursor-pointer flex flex-col justify-between gap-2 ${
                    isSelected
                      ? "bg-teal-50/90 border-teal-500 shadow-2xs"
                      : "bg-[#FAF9F6] border-slate-200/80 hover:border-slate-300"
                  }`}
                >
                  <span className="text-xs font-semibold text-slate-900 line-clamp-1">
                    {track.title}
                  </span>
                  <div>
                    <div className="flex justify-between text-[11px] text-slate-500 mb-1">
                      <span>
                        {masteredInTrack}/{track.signs.length} mastered
                      </span>
                      <span className="font-semibold text-teal-700">{pct}%</span>
                    </div>
                    <div className="w-full h-1.5 rounded-full bg-slate-200 overflow-hidden">
                      <div
                        className="h-full bg-teal-600 rounded-full transition-all"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                </button>
              );
            })}
          </div>

          {/* Active SM-2 Due Review Queue Pill */}
          {reviewQueue.length > 0 && (
            <div className="flex items-center justify-between px-3.5 py-2 rounded-xl bg-amber-50 border border-amber-200 text-xs">
              <div className="flex items-center gap-2 text-amber-900">
                <Calendar className="w-4 h-4 text-amber-600 shrink-0" />
                <span>
                  <strong>SM-2 Due Queue Active:</strong>{" "}
                  {reviewQueue
                    .map((s) => (s === selectedSign ? `[${s}]` : s))
                    .join(" → ")}
                </span>
              </div>
              <button
                type="button"
                onClick={() => {
                  setActiveTrack("all");
                  onClearQueue?.();
                }}
                className="flex items-center gap-1 text-amber-800 hover:text-amber-950 font-semibold cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
                Exit Queue
              </button>
            </div>
          )}
        </div>
      )}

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

              <div className="flex items-center gap-3">
                <button
                  onClick={handleStartPractice}
                  className="flex items-center gap-1 text-slate-600 font-semibold hover:text-slate-900 cursor-pointer"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  Retry
                </button>

                {nextSign && (
                  <button
                    onClick={() => setSelectedSign(nextSign)}
                    className="flex items-center gap-1 text-teal-700 font-semibold hover:underline capitalize cursor-pointer"
                  >
                    Next ({nextSign})
                    <ChevronRight className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
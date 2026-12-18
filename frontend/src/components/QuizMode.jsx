import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Award,
  Camera,
  CameraOff,
  CheckCircle2,
  ChevronRight,
  CircleDot,
  Eye,
  EyeOff,
  Flame,
  HelpCircle,
  Layers,
  Lightbulb,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Trophy,
  XCircle,
} from "lucide-react";
import { evaluateSignFrames, fetchSigns, textToSign } from "../api";
import SignAvatar3D from "./SignAvatar3D";
import SignCanvas from "./SignCanvas";
import WebcamOverlay from "./WebcamOverlay";

const STORAGE_KEY = "signbridge_quiz_stats_v1";
const PASS_SCORE = 60; // Default Sign-Back DTW pass threshold

const TRACK_DEFINITIONS = [
  {
    id: "greetings",
    title: "Greetings & Basics",
    keywords: [
      "hello",
      "goodmorning",
      "goodevening",
      "goodnight",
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
      "cool",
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
      "location",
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
    keywords: [],
  },
];

function formatSignLabel(raw) {
  if (!raw) return "—";
  return raw.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function shuffleArray(list) {
  const copy = [...list];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function loadSavedStats() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { bestStreak: 0, totalCorrect: 0, totalAnswered: 0 };
    const parsed = JSON.parse(raw);
    return {
      bestStreak: Number(parsed.bestStreak) || 0,
      totalCorrect: Number(parsed.totalCorrect) || 0,
      totalAnswered: Number(parsed.totalAnswered) || 0,
    };
  } catch {
    return { bestStreak: 0, totalCorrect: 0, totalAnswered: 0 };
  }
}

function saveStats(stats) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(stats));
  } catch {
    // Ignore storage errors in restricted contexts
  }
}

function buildOptions(target, trackSigns, allSigns, distractorMode) {
  const poolPrimary =
    distractorMode === "track" && trackSigns.length >= 4
      ? trackSigns.filter((s) => s !== target)
      : allSigns.filter((s) => s !== target);

  const chosen = shuffleArray(poolPrimary).slice(0, 3);

  // Fill from the full vocabulary if the active track has fewer than 4 signs
  if (chosen.length < 3) {
    const backup = shuffleArray(
      allSigns.filter((s) => s !== target && !chosen.includes(s))
    );
    chosen.push(...backup.slice(0, 3 - chosen.length));
  }

  return shuffleArray([target, ...chosen]);
}

export default function QuizMode({ onPracticeSign, onPracticeMissed }) {
  const [signs, setSigns] = useState([]);
  const [loadingList, setLoadingList] = useState(true);
  const [error, setError] = useState("");

  // Quiz settings
  const [quizMode, setQuizMode] = useState("mcq"); // "mcq" | "signback"
  const [activeTrack, setActiveTrack] = useState("all");
  const [distractorMode, setDistractorMode] = useState("track"); // "track" | "all"
  const [sessionLength, setSessionLength] = useState(10); // 0 = Endless, 5, 10

  // Current round state
  const [targetSign, setTargetSign] = useState("");
  const [refItem, setRefItem] = useState(null);
  const [loadingSign, setLoadingSign] = useState(false);
  const [options, setOptions] = useState([]);
  const [selectedOption, setSelectedOption] = useState(null);
  const [isRevealed, setIsRevealed] = useState(false);
  const [showHint, setShowHint] = useState(false);
  const [replayTick, setReplayTick] = useState(0);

  // Avatar display controls
  const [viewMode, setViewMode] = useState("3d");
  const [isPlaying, setIsPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [showGhostAnswer, setShowGhostAnswer] = useState(false);

  // Score & session tracking
  const [streak, setStreak] = useState(0);
  const [savedStats, setSavedStats] = useState(() => loadSavedStats());
  const [sessionRounds, setSessionRounds] = useState([]);
  const [sessionComplete, setSessionComplete] = useState(false);

  // Sign-Back webcam state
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

  const bagRef = useRef([]);
  const requestIdRef = useRef(0);
  const mountedRef = useRef(true);

  const tracks = useMemo(() => {
    const assigned = new Set();
    const built = TRACK_DEFINITIONS.map((def) => {
      if (def.id === "everyday") return { ...def, signs: [] };
      const matched = signs.filter((s) => {
        if (def.keywords.includes(s.toLowerCase().trim())) {
          assigned.add(s);
          return true;
        }
        return false;
      });
      return { ...def, signs: matched };
    });
    const everyday = built.find((t) => t.id === "everyday");
    if (everyday) {
      everyday.signs = signs.filter((s) => !assigned.has(s));
    }
    return built.filter((t) => t.signs.length > 0);
  }, [signs]);

  const getTrackInfoForSign = useCallback(
    (signName) => {
      const found = tracks.find((t) => t.signs.includes(signName));
      return found || { id: "everyday", title: "General Vocabulary", signs };
    },
    [tracks, signs]
  );

  const activePool = useMemo(() => {
    if (activeTrack === "all") return signs;
    const found = tracks.find((t) => t.id === activeTrack);
    return found?.signs?.length ? found.signs : signs;
  }, [activeTrack, tracks, signs]);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (mountedRef.current) setCameraOn(false);
  }, []);

  const loadCameras = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoDevices = devices.filter((d) => d.kind === "videoinput");
      if (mountedRef.current) {
        setCameras(videoDevices);
        setSelectedCamera((prev) =>
          prev && videoDevices.some((d) => d.deviceId === prev)
            ? prev
            : videoDevices[0]?.deviceId || ""
        );
      }
    } catch {
      // Ignore before permission is granted
    }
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
      if (!mountedRef.current) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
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

  useEffect(() => {
    mountedRef.current = true;
    loadCameras();
    fetchSigns()
      .then((data) => {
        const list = Array.isArray(data?.signs)
          ? data.signs
          : Array.isArray(data)
            ? data
            : [];
        if (mountedRef.current) setSigns(list);
      })
      .catch(() => {
        if (mountedRef.current) setError("Could not load sign vocabulary from backend.");
      })
      .finally(() => {
        if (mountedRef.current) setLoadingList(false);
      });

    return () => {
      mountedRef.current = false;
      stopCamera();
    };
  }, [loadCameras, stopCamera]);

  const recordOutcome = useCallback(
    (signName, correct, extra = {}) => {
      setSessionRounds((prev) => [...prev, { sign: signName, correct, ...extra }]);
      setStreak((prevStreak) => {
        const nextStreak = correct ? prevStreak + 1 : 0;
        setSavedStats((prevStats) => {
          const updated = {
            bestStreak: Math.max(prevStats.bestStreak, nextStreak),
            totalCorrect: prevStats.totalCorrect + (correct ? 1 : 0),
            totalAnswered: prevStats.totalAnswered + 1,
          };
          saveStats(updated);
          return updated;
        });
        return nextStreak;
      });
    },
    []
  );

  const loadRound = useCallback(
    async (pool, allSignsList, dMode) => {
      if (!pool.length) return;
      if (bagRef.current.length === 0) {
        bagRef.current = shuffleArray(pool);
      }

      const nextSign = bagRef.current.pop();
      const reqId = ++requestIdRef.current;

      setTargetSign(nextSign);
      setSelectedOption(null);
      setIsRevealed(false);
      setShowHint(false);
      setEvaluation(null);
      setShowGhostAnswer(false);
      setIsPlaying(true);
      setLoadingSign(true);
      setError("");

      const trackForSign = tracks.find((t) => t.signs.includes(nextSign));
      const sameTrackList = trackForSign ? trackForSign.signs : pool;
      setOptions(buildOptions(nextSign, sameTrackList, allSignsList, dMode));

      try {
        const data = await textToSign(nextSign, true);
        if (reqId !== requestIdRef.current || !mountedRef.current) return;
        const match = data.items?.find((i) => i.type === "sign") || null;
        setRefItem(match);
      } catch (err) {
        if (reqId !== requestIdRef.current || !mountedRef.current) return;
        setRefItem(null);
        setError(err.message || `Could not load landmark frames for "${nextSign}".`);
      } finally {
        if (reqId === requestIdRef.current && mountedRef.current) {
          setLoadingSign(false);
        }
      }
    },
    [tracks]
  );

  // Start or restart session when vocabulary loads or settings change
  useEffect(() => {
    if (!signs.length || !activePool.length) return;
    bagRef.current = shuffleArray(activePool);
    setSessionRounds([]);
    setSessionComplete(false);
    setStreak(0);
    loadRound(activePool, signs, distractorMode);
    // Intentionally reset only when pool/mode/sessionLength/distractor changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [signs.length, activeTrack, quizMode, sessionLength, distractorMode]);

  useEffect(() => {
    if (quizMode !== "signback") {
      stopCamera();
    }
  }, [quizMode, stopCamera]);

  const handleSelectOption = useCallback(
    (choice) => {
      if (isRevealed || !targetSign || loadingSign) return;
      const correct = choice === targetSign;
      setSelectedOption(choice);
      setIsRevealed(true);
      recordOutcome(targetSign, correct, { picked: choice });
    },
    [isRevealed, targetSign, loadingSign, recordOutcome]
  );

  const handleGiveUpReveal = () => {
    if (isRevealed || !targetSign) return;
    setIsRevealed(true);
    setSelectedOption("__skipped__");
    recordOutcome(targetSign, false, { skipped: true });
  };

  const handleNextOrFinish = useCallback(() => {
    if (sessionLength > 0 && sessionRounds.length >= sessionLength) {
      setSessionComplete(true);
      stopCamera();
      return;
    }
    loadRound(activePool, signs, distractorMode);
  }, [sessionLength, sessionRounds.length, activePool, signs, distractorMode, loadRound, stopCamera]);

  const handleRestartSession = () => {
    bagRef.current = shuffleArray(activePool);
    setSessionRounds([]);
    setSessionComplete(false);
    setStreak(0);
    loadRound(activePool, signs, distractorMode);
  };

  const handleReplaySign = useCallback(() => {
    setReplayTick((t) => t + 1);
    setIsPlaying(true);
  }, []);

  const handleResetSavedStats = () => {
    const cleared = { bestStreak: 0, totalCorrect: 0, totalAnswered: 0 };
    setSavedStats(cleared);
    saveStats(cleared);
  };

  async function handleSignBackRecord() {
    if (!cameraOn || !videoRef.current || !targetSign || recording || evaluating) return;
    setError("");
    setEvaluation(null);
    setCapturedCount(0);

    for (let c = 3; c >= 1; c--) {
      setCountdown(c);
      await new Promise((r) => setTimeout(r, 800));
    }
    if (!mountedRef.current || !videoRef.current) {
      setCountdown(null);
      return;
    }
    setCountdown(null);
    setRecording(true);

    const offscreen = document.createElement("canvas");
    offscreen.width = 320;
    offscreen.height = 240;
    const ctx = offscreen.getContext("2d");
    const frames = [];

    for (let i = 0; i < 30; i++) {
      if (!videoRef.current || !mountedRef.current) break;
      ctx.drawImage(videoRef.current, 0, 0, 320, 240);
      frames.push(offscreen.toDataURL("image/jpeg", 0.7));
      setCapturedCount(i + 1);
      await new Promise((r) => setTimeout(r, 65));
    }

    setRecording(false);
    if (frames.length < 10) return;

    setEvaluating(true);
    try {
      const res = await evaluateSignFrames(1, targetSign, frames);
      if (!mountedRef.current) return;
      const score = Math.round(res.score ?? 0);
      setEvaluation(res);
      if (!isRevealed) {
        setIsRevealed(true);
        recordOutcome(targetSign, score >= PASS_SCORE, { score });
      }
    } catch (err) {
      if (mountedRef.current) setError(err.message || "Evaluation failed.");
    } finally {
      if (mountedRef.current) setEvaluating(false);
    }
  }

  // Keyboard shortcuts for Multiple Choice mode (1-4 answer, R replay, Enter next)
  useEffect(() => {
    const onKeyDown = (e) => {
      if (sessionComplete || quizMode !== "mcq") return;
      const tag = e.target?.tagName?.toLowerCase();
      if (tag === "input" || tag === "select" || tag === "textarea") return;

      if (!isRevealed && ["1", "2", "3", "4"].includes(e.key)) {
        const idx = Number(e.key) - 1;
        if (options[idx]) handleSelectOption(options[idx]);
      } else if (isRevealed && e.key === "Enter") {
        e.preventDefault();
        handleNextOrFinish();
      } else if (e.key === "r" || e.key === "R") {
        handleReplaySign();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    sessionComplete,
    quizMode,
    isRevealed,
    options,
    handleSelectOption,
    handleNextOrFinish,
    handleReplaySign,
  ]);

  const rawFrames = refItem?.landmarks || refItem?.frames || [];
  // Shallow-copy on replayTick so SignAvatar3D resets frameFloat without remounting WebGL
  const displayFrames = useMemo(
    () => (rawFrames.length ? [...rawFrames] : []),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [refItem, replayTick]
  );

  const safeCanvasItem = useMemo(() => {
    if (!refItem) return null;
    if (isRevealed) return refItem;
    return { ...refItem, gloss: "???", word: "???" };
  }, [refItem, isRevealed]);

  const sessionCorrect = sessionRounds.filter((r) => r.correct).length;
  const sessionAccuracy = sessionRounds.length
    ? Math.round((sessionCorrect / sessionRounds.length) * 100)
    : 0;
  const missedSigns = useMemo(
    () => Array.from(new Set(sessionRounds.filter((r) => !r.correct).map((r) => r.sign))),
    [sessionRounds]
  );
  const currentRoundNumber = sessionComplete
    ? sessionRounds.length
    : Math.min(
        sessionRounds.length + (isRevealed ? 0 : 1),
        sessionLength || sessionRounds.length + 1
      );
  const isFinalRoundDone =
    sessionLength > 0 && isRevealed && sessionRounds.length >= sessionLength;
  const trackHint = getTrackInfoForSign(targetSign).title;

  if (loadingList) {
    return (
      <div className="flex flex-col items-center justify-center py-20 text-slate-500 gap-2">
        <Loader2 className="w-6 h-6 animate-spin text-teal-600" />
        <span className="text-xs font-medium">Loading 112-sign quiz library...</span>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-5">
      {/* Header & Stats Strip */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-4 border-b border-slate-100">
        <div>
          <h2 className="text-lg font-semibold text-slate-900 flex items-center gap-2">
            <HelpCircle className="w-5 h-5 text-teal-600" />
            Read the Sign — 3D Avatar Quiz Mode
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Watch the mystery 3D sign with labels hidden, then identify it or sign it back on webcam.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="px-3 py-1.5 rounded-xl bg-teal-50 border border-teal-200/80 text-xs font-semibold text-teal-800">
            Session: {sessionCorrect}/{sessionRounds.length} ({sessionAccuracy}%)
          </div>
          <div className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-amber-50 border border-amber-200/80 text-xs font-semibold text-amber-800">
            <Flame className="w-3.5 h-3.5 text-amber-500" />
            Streak: {streak}
          </div>
          <div className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-purple-50 border border-purple-200/80 text-xs font-semibold text-purple-800">
            <Trophy className="w-3.5 h-3.5 text-purple-600" />
            Best: {savedStats.bestStreak}
          </div>
          {savedStats.totalAnswered > 0 && (
            <button
              type="button"
              onClick={handleResetSavedStats}
              className="px-2.5 py-1.5 rounded-xl bg-white border border-slate-200 text-[11px] font-medium text-slate-500 hover:text-slate-800 cursor-pointer"
              title="Reset saved all-time best streak & accuracy"
            >
              Reset Stats
            </button>
          )}
        </div>
      </div>

      {/* Controls Toolbar: Mode Switch, Track, Difficulty & Session Length */}
      <div className="p-3 rounded-2xl bg-[#FAF9F6] border border-slate-200/80 flex flex-wrap items-center justify-between gap-3">
        {/* Challenge Mode Toggle */}
        <div className="inline-flex items-center bg-slate-200/70 p-1 rounded-xl text-xs font-semibold">
          <button
            type="button"
            onClick={() => setQuizMode("mcq")}
            className={`px-3 py-1.5 rounded-lg transition cursor-pointer ${
              quizMode === "mcq"
                ? "bg-white text-slate-900 shadow-2xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Multiple Choice (4 Options)
          </button>
          <button
            type="button"
            onClick={() => setQuizMode("signback")}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg transition cursor-pointer ${
              quizMode === "signback"
                ? "bg-white text-slate-900 shadow-2xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <Camera className="w-3.5 h-3.5" />
            Sign-Back Webcam
          </button>
        </div>

        {/* Filters */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <label className="inline-flex items-center gap-1.5 text-slate-600 font-medium">
            <Layers className="w-3.5 h-3.5 text-teal-600" />
            <select
              value={activeTrack}
              onChange={(e) => setActiveTrack(e.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-medium text-slate-800 focus:outline-none focus:ring-2 focus:ring-teal-500/30"
            >
              <option value="all">All Vocabulary ({signs.length})</option>
              {tracks.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.title} ({t.signs.length})
                </option>
              ))}
            </select>
          </label>

          {quizMode === "mcq" && (
            <select
              value={distractorMode}
              onChange={(e) => setDistractorMode(e.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-medium text-slate-800 focus:outline-none focus:ring-2 focus:ring-teal-500/30"
              title="Distractor choice difficulty"
            >
              <option value="track">Smart Distractors (Same Track)</option>
              <option value="all">Random Distractors (All Signs)</option>
            </select>
          )}

          <select
            value={sessionLength}
            onChange={(e) => setSessionLength(Number(e.target.value))}
            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-medium text-slate-800 focus:outline-none focus:ring-2 focus:ring-teal-500/30"
          >
            <option value={5}>5-Sign Sprint</option>
            <option value={10}>10-Sign Quiz</option>
            <option value={0}>Endless Mode</option>
          </select>
        </div>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-red-50 border border-red-200 text-xs text-red-700">
          {error}
        </div>
      )}

      {/* Session Summary Card */}
      {sessionComplete ? (
        <div className="rounded-2xl border border-slate-200 bg-[#FAF9F6] p-8 flex flex-col items-center text-center gap-5">
          <div className="w-14 h-14 rounded-2xl bg-teal-600 text-white flex items-center justify-center shadow-sm">
            <Award className="w-8 h-8" />
          </div>
          <div>
            <h3 className="text-xl font-bold text-slate-900">Quiz Session Complete!</h3>
            <p className="text-sm text-slate-500 mt-1">
              You scored <strong>{sessionCorrect} / {sessionRounds.length}</strong> ({sessionAccuracy}%)
              {savedStats.totalAnswered > 0 && (
                <>
                  {" "}· All-time accuracy:{" "}
                  <strong>
                    {Math.round((savedStats.totalCorrect / savedStats.totalAnswered) * 100)}%
                  </strong>{" "}
                  across {savedStats.totalAnswered} rounds
                </>
              )}
            </p>
          </div>

          <div className="w-full max-w-xl grid grid-cols-2 sm:grid-cols-5 gap-2">
            {sessionRounds.map((r, i) => (
              <div
                key={`${r.sign}-${i}`}
                className={`px-2.5 py-2 rounded-xl border text-xs font-semibold flex flex-col items-center gap-0.5 ${
                  r.correct
                    ? "bg-emerald-50 border-emerald-200 text-emerald-800"
                    : "bg-red-50 border-red-200 text-red-800"
                }`}
              >
                <span className="truncate max-w-full">{formatSignLabel(r.sign)}</span>
                <span className="text-[10px] font-medium opacity-80">
                  {typeof r.score === "number"
                    ? `${r.score}%`
                    : r.correct
                      ? "Correct"
                      : r.skipped
                        ? "Skipped"
                        : "Missed"}
                </span>
              </div>
            ))}
          </div>

          <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
            <button
              type="button"
              onClick={handleRestartSession}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-teal-600 text-white text-sm font-semibold hover:bg-teal-700 transition cursor-pointer"
            >
              <RotateCcw className="w-4 h-4" />
              Play Again
            </button>

            {missedSigns.length > 0 && onPracticeMissed && (
              <button
                type="button"
                onClick={() => onPracticeMissed(missedSigns)}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-indigo-600 text-white text-sm font-semibold hover:bg-indigo-700 transition cursor-pointer"
              >
                <Sparkles className="w-4 h-4" />
                Practice Missed Signs ({missedSigns.length})
              </button>
            )}
          </div>
        </div>
      ) : (
        /* Main Two-Column Quiz Workspace */
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left Column: Hidden-Label 3D Sign Avatar Stage */}
          <div className="lg:col-span-6 flex flex-col gap-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <h3 className="text-sm font-semibold text-slate-800">
                  {sessionLength > 0
                    ? `Round ${currentRoundNumber} of ${sessionLength}`
                    : `Round ${currentRoundNumber}`}
                </h3>
                {!isRevealed && (
                  <span className="px-2 py-0.5 rounded-full bg-purple-50 border border-purple-200 text-[10px] font-semibold text-purple-700">
                    Label Hidden
                  </span>
                )}
              </div>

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

            <div className="relative">
              {viewMode === "3d" ? (
                <SignAvatar3D
                  frames={displayFrames}
                  signLabel={targetSign}
                  hideLabel={!isRevealed}
                  isPlaying={isPlaying}
                  speed={speed}
                  focusPart="full"
                />
              ) : (
                <SignCanvas item={safeCanvasItem} />
              )}

              {loadingSign && (
                <div className="absolute inset-0 rounded-2xl bg-white/75 backdrop-blur-[1px] flex items-center justify-center gap-2 text-xs font-medium text-slate-600">
                  <Loader2 className="w-5 h-5 animate-spin text-teal-600" />
                  Loading next mystery sign...
                </div>
              )}
            </div>

            {/* Playback & Replay Bar */}
            <div className="flex flex-wrap items-center justify-between gap-2 p-2.5 rounded-xl bg-slate-50 border border-slate-200/80">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setIsPlaying((p) => !p)}
                  disabled={!displayFrames.length}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 text-white text-xs font-medium hover:bg-slate-800 disabled:opacity-40 transition cursor-pointer"
                >
                  {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  {isPlaying ? "Pause" : "Play"}
                </button>

                <button
                  type="button"
                  onClick={handleReplaySign}
                  disabled={!displayFrames.length}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-white border border-slate-200 text-slate-700 text-xs font-medium hover:border-teal-400 hover:text-teal-700 disabled:opacity-40 transition cursor-pointer"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  Replay
                </button>
              </div>

              <div className="flex items-center gap-1">
                <span className="text-[11px] font-medium text-slate-500 mr-1">Speed:</span>
                {[0.25, 0.5, 1, 1.5].map((s) => (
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
          </div>

          {/* Right Column: Multiple Choice OR Sign-Back Webcam */}
          <div className="lg:col-span-6 flex flex-col gap-4">
            {quizMode === "mcq" ? (
              <>
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900">
                      Which ISL sign is the avatar performing?
                    </h3>
                    <p className="text-[11px] text-slate-500 mt-0.5">
                      Press keys <strong>1–4</strong> to answer, <strong>R</strong> to replay,{" "}
                      <strong>Enter</strong> for next.
                    </p>
                  </div>

                  {!isRevealed && (
                    <button
                      type="button"
                      onClick={() => setShowHint((h) => !h)}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-amber-50 border border-amber-200 text-[11px] font-semibold text-amber-800 hover:bg-amber-100 transition cursor-pointer shrink-0"
                    >
                      {showHint ? <EyeOff className="w-3.5 h-3.5" /> : <Lightbulb className="w-3.5 h-3.5" />}
                      {showHint ? "Hide Hint" : "Hint"}
                    </button>
                  )}
                </div>

                {showHint && !isRevealed && (
                  <div className="px-3.5 py-2.5 rounded-xl bg-amber-50/70 border border-amber-200 text-xs text-amber-900 flex items-center gap-2">
                    <Lightbulb className="w-4 h-4 text-amber-600 shrink-0" />
                    <span>
                      Category: <strong>{trackHint}</strong> · Starts with{" "}
                      <strong>&ldquo;{targetSign?.[0]?.toUpperCase()}&rdquo;</strong>
                    </span>
                  </div>
                )}

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {options.map((opt, idx) => {
                    const isPicked = selectedOption === opt;
                    const isCorrectOpt = opt === targetSign;

                    let styleClass =
                      "bg-white border-slate-200 text-slate-800 hover:border-teal-500 hover:bg-teal-50/40";
                    if (isRevealed) {
                      if (isCorrectOpt) {
                        styleClass = "bg-emerald-50 border-emerald-500 text-emerald-900";
                      } else if (isPicked && !isCorrectOpt) {
                        styleClass = "bg-red-50 border-red-400 text-red-900";
                      } else {
                        styleClass = "bg-slate-50 border-slate-200 text-slate-400";
                      }
                    }

                    return (
                      <button
                        key={opt}
                        type="button"
                        disabled={isRevealed || loadingSign}
                        onClick={() => handleSelectOption(opt)}
                        className={`p-4 rounded-2xl border-2 text-left transition flex items-center justify-between gap-2 cursor-pointer disabled:cursor-default ${styleClass}`}
                      >
                        <div className="flex items-center gap-3 min-w-0">
                          <span className="w-7 h-7 rounded-lg bg-slate-100 text-slate-600 text-xs font-bold flex items-center justify-center shrink-0">
                            {idx + 1}
                          </span>
                          <span className="text-sm font-semibold truncate">
                            {formatSignLabel(opt)}
                          </span>
                        </div>
                        {isRevealed && isCorrectOpt && (
                          <CheckCircle2 className="w-5 h-5 text-emerald-600 shrink-0" />
                        )}
                        {isRevealed && isPicked && !isCorrectOpt && (
                          <XCircle className="w-5 h-5 text-red-500 shrink-0" />
                        )}
                      </button>
                    );
                  })}
                </div>

                {!isRevealed ? (
                  <div className="flex items-center justify-end">
                    <button
                      type="button"
                      onClick={handleGiveUpReveal}
                      disabled={loadingSign}
                      className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 hover:text-slate-800 cursor-pointer"
                    >
                      <Eye className="w-3.5 h-3.5" />
                      Skip &amp; Reveal Answer
                    </button>
                  </div>
                ) : (
                  <div
                    className={`p-4 rounded-2xl border flex flex-col gap-3 ${
                      selectedOption === targetSign
                        ? "bg-emerald-50/70 border-emerald-200"
                        : "bg-red-50/60 border-red-200"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="flex items-start gap-2.5">
                        {selectedOption === targetSign ? (
                          <CheckCircle2 className="w-5 h-5 text-emerald-600 shrink-0 mt-0.5" />
                        ) : (
                          <XCircle className="w-5 h-5 text-red-600 shrink-0 mt-0.5" />
                        )}
                        <div>
                          <p className="text-sm font-bold text-slate-900">
                            {selectedOption === targetSign
                              ? `Correct! That sign is "${formatSignLabel(targetSign)}".`
                              : selectedOption === "__skipped__"
                                ? `Revealed: "${formatSignLabel(targetSign)}".`
                                : `Not quite — that sign is "${formatSignLabel(targetSign)}".`}
                          </p>
                          <p className="text-xs text-slate-600 mt-0.5">
                            Track: {trackHint} · Watch the replay on the left to reinforce the handshape.
                          </p>
                        </div>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                      {onPracticeSign && (
                        <button
                          type="button"
                          onClick={() => onPracticeSign(targetSign)}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white border border-slate-200 text-xs font-semibold text-teal-700 hover:border-teal-400 transition cursor-pointer"
                        >
                          Practice &ldquo;{formatSignLabel(targetSign)}&rdquo; in Coach
                        </button>
                      )}

                      <button
                        type="button"
                        onClick={handleNextOrFinish}
                        className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-teal-600 text-white text-xs font-semibold hover:bg-teal-700 transition cursor-pointer ml-auto"
                      >
                        {isFinalRoundDone ? "View Results" : "Next Mystery Sign"}
                        <ChevronRight className="w-4 h-4" />
                      </button>
                    </div>
                  </div>
                )}
              </>
            ) : (
              /* Sign-Back Webcam Verification Mode */
              <>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-900">
                      Sign Back the Mystery Gesture
                    </h3>
                    <p className="text-[11px] text-slate-500 mt-0.5">
                      Copy the 3D avatar on your webcam — scoring {PASS_SCORE}%+ passes the round.
                    </p>
                  </div>

                  {isRevealed && (
                    <button
                      type="button"
                      onClick={() => setShowGhostAnswer((v) => !v)}
                      className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-semibold border transition cursor-pointer ${
                        showGhostAnswer
                          ? "bg-purple-600 text-white border-purple-600"
                          : "bg-white text-purple-700 border-purple-200 hover:border-purple-400"
                      }`}
                    >
                      <Sparkles className="w-3 h-3" />
                      Ghost Guide
                    </button>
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
                    enabled={true}
                    showFraming={true}
                    statusPosition="top"
                    ghostFrames={showGhostAnswer && isRevealed ? displayFrames : []}
                    showGhost={showGhostAnswer && isRevealed}
                    ghostOpacity={0.55}
                    ghostPlaying={isPlaying}
                    ghostSpeed={speed}
                    ghostFocusPart="full"
                  />

                  {!cameraOn && (
                    <div className="flex flex-col items-center gap-3 text-slate-400">
                      <CameraOff className="w-10 h-10 opacity-60" />
                      <p className="text-xs">Start your camera to verify by signing back</p>
                    </div>
                  )}

                  {countdown !== null && (
                    <div className="absolute inset-0 bg-slate-900/45 flex items-center justify-center pointer-events-none">
                      <span className="text-7xl font-bold text-white drop-shadow-md">
                        {countdown}
                      </span>
                    </div>
                  )}

                  {evaluating && (
                    <div className="absolute inset-0 bg-slate-900/60 flex flex-col items-center justify-center gap-2 text-white">
                      <Loader2 className="w-8 h-8 animate-spin text-teal-400" />
                      <span className="text-xs font-medium">Scoring with DTW...</span>
                    </div>
                  )}
                </div>

                {/* Webcam Controls */}
                <div className="flex flex-wrap items-center justify-between gap-2">
                  {!cameraOn ? (
                    <button
                      type="button"
                      onClick={() => startCamera()}
                      className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-900 text-white text-xs font-medium hover:bg-slate-800 transition cursor-pointer"
                    >
                      <Camera className="w-4 h-4" />
                      Start Camera
                    </button>
                  ) : (
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={handleSignBackRecord}
                        disabled={recording || evaluating || countdown !== null || loadingSign}
                        className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-teal-600 text-white text-xs font-medium hover:bg-teal-700 disabled:opacity-50 transition cursor-pointer"
                      >
                        <CircleDot className="w-4 h-4" />
                        {recording ? `Recording ${capturedCount}/30...` : "Record Sign-Back"}
                      </button>
                      <button
                        type="button"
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

                {!isRevealed ? (
                  <div className="flex justify-end">
                    <button
                      type="button"
                      onClick={handleGiveUpReveal}
                      className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 hover:text-slate-800 cursor-pointer"
                    >
                      <Eye className="w-3.5 h-3.5" />
                      Skip &amp; Reveal Sign Name
                    </button>
                  </div>
                ) : (
                  <div
                    className={`p-4 rounded-2xl border flex flex-col gap-2.5 ${
                      (evaluation ? Math.round(evaluation.score ?? 0) >= PASS_SCORE : false)
                        ? "bg-emerald-50/70 border-emerald-200"
                        : "bg-amber-50/70 border-amber-200"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <p className="text-sm font-bold text-slate-900">
                        Sign Revealed: &ldquo;{formatSignLabel(targetSign)}&rdquo;
                      </p>
                      {evaluation && (
                        <span
                          className={`px-2.5 py-0.5 rounded-full text-xs font-bold border ${
                            Math.round(evaluation.score ?? 0) >= PASS_SCORE
                              ? "bg-emerald-100 text-emerald-800 border-emerald-300"
                              : "bg-red-100 text-red-800 border-red-300"
                          }`}
                        >
                          DTW Score: {Math.round(evaluation.score ?? 0)}%
                        </span>
                      )}
                    </div>

                    {evaluation?.feedback && (
                      <p className="text-xs text-slate-700">
                        {Array.isArray(evaluation.feedback)
                          ? evaluation.feedback.join(" ")
                          : evaluation.feedback}
                      </p>
                    )}

                    <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                      {onPracticeSign && (
                        <button
                          type="button"
                          onClick={() => onPracticeSign(targetSign)}
                          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white border border-slate-200 text-xs font-semibold text-teal-700 hover:border-teal-400 transition cursor-pointer"
                        >
                          Open in Practice Coach
                        </button>
                      )}

                      <button
                        type="button"
                        onClick={handleNextOrFinish}
                        className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-teal-600 text-white text-xs font-semibold hover:bg-teal-700 transition cursor-pointer ml-auto"
                      >
                        {isFinalRoundDone ? "View Results" : "Next Mystery Sign"}
                        <ChevronRight className="w-4 h-4" />
                      </button>
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
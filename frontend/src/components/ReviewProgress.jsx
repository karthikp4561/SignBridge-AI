import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowDownRight,
  ArrowUpDown,
  ArrowUpRight,
  Award,
  Calendar,
  CheckCircle2,
  Download,
  Flame,
  Hand,
  Layers,
  List,
  Loader2,
  RefreshCw,
  Search,
  TrendingUp,
} from "lucide-react";
import { fetchSigns, fetchUserProgress } from "../api";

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

const REGION_DISPLAY = {
  left_hand: "Left Hand",
  right_hand: "Right Hand",
  pose: "Posture",
  posture: "Posture",
};

const REGION_TIPS = {
  "Left Hand": "Region errors are concentrated in left hand finger shapes and positioning.",
  "Right Hand": "Region errors are concentrated in right hand trajectory and finger clarity.",
  Posture: "Region errors are concentrated in shoulder framing and arm posture.",
};

function formatSignLabel(raw) {
  if (!raw) return "—";
  return raw.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function getTodayUtcStr() {
  return new Date().toISOString().slice(0, 10);
}

function isDueNow(dateStr) {
  if (!dateStr) return false;
  return dateStr.slice(0, 10) <= getTodayUtcStr();
}

function getStatusMeta(score) {
  if (score < 50) {
    return {
      label: "Urgent",
      badgeClass: "bg-red-50 text-red-700 border-red-200",
      barClass: "bg-red-500",
      showAlert: true,
    };
  }
  if (score < 60) {
    return {
      label: "Needs Practice",
      badgeClass: "bg-orange-50 text-orange-700 border-orange-200",
      barClass: "bg-orange-500",
      showAlert: false,
    };
  }
  if (score < 70) {
    return {
      label: "Developing",
      badgeClass: "bg-amber-50 text-amber-700 border-amber-200",
      barClass: "bg-amber-400",
      showAlert: false,
    };
  }
  if (score < 80) {
    return {
      label: "Near Mastery",
      badgeClass: "bg-emerald-50 text-emerald-700 border-emerald-200",
      barClass: "bg-emerald-500",
      showAlert: false,
    };
  }
  return {
    label: "Mastered",
    badgeClass: "bg-teal-50 text-teal-700 border-teal-200",
    barClass: "bg-teal-600",
    showAlert: false,
  };
}

function formatLastPracticed(isoString) {
  if (!isoString) {
    return { text: "Not recorded", relative: "", isStale: false };
  }
  const dt = new Date(isoString);
  if (Number.isNaN(dt.getTime())) {
    return { text: "Not recorded", relative: "", isStale: false };
  }

  const formatted = dt
    .toLocaleString("en-GB", {
      day: "2-digit",
      month: "short",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      hour12: true,
    })
    .replace(/\b(am|pm)\b/i, (m) => m.toUpperCase());

  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const startOfDate = new Date(dt.getFullYear(), dt.getMonth(), dt.getDate());
  const diffDays = Math.round((startOfToday - startOfDate) / (1000 * 60 * 60 * 24));

  let relative = "";
  if (diffDays <= 0) relative = "Today";
  else if (diffDays === 1) relative = "Yesterday";
  else relative = `${diffDays} days ago`;

  return {
    text: formatted,
    relative,
    isStale: diffDays >= 7,
  };
}

function formatNextReviewDate(dateStr) {
  if (!dateStr) return "—";
  const dt = new Date(`${dateStr.slice(0, 10)}T00:00:00`);
  if (Number.isNaN(dt.getTime())) return dateStr;
  return dt.toLocaleDateString("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
  });
}

function escapeCsv(val) {
  const s = String(val ?? "");
  if (s.includes(",") || s.includes('"') || s.includes("\n")) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export default function ReviewProgress({ onPracticeSign, onStartReviewQueue }) {
  const [progress, setProgress] = useState([]);
  const [totalSigns, setTotalSigns] = useState(112);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");

  const [filterTab, setFilterTab] = useState("all");
  const [sortBy, setSortBy] = useState("lowest");
  const [viewMode, setViewMode] = useState("list");
  const [searchQuery, setSearchQuery] = useState("");

  async function loadData(isManual = false) {
    if (isManual) setRefreshing(true);
    else setLoading(true);
    setError("");

    try {
      const [progData, signsData] = await Promise.all([
        fetchUserProgress(1),
        fetchSigns().catch(() => null),
      ]);
      setProgress(Array.isArray(progData) ? progData : []);
      if (signsData) {
        const count =
          typeof signsData.count === "number"
            ? signsData.count
            : Array.isArray(signsData.signs)
              ? signsData.signs.length
              : 112;
        setTotalSigns(count);
      }
    } catch (err) {
      setError(err.message || "Could not load progress data.");
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }

  useEffect(() => {
    loadData(false);
  }, []);

  const stats = useMemo(() => {
    const practicedCount = progress.length;
    const unpracticed = Math.max(0, totalSigns - practicedCount);
    const coveragePct = totalSigns > 0 ? Math.round((practicedCount / totalSigns) * 100) : 0;

    const avgScore =
      practicedCount > 0
        ? Math.round(
            progress.reduce((sum, p) => sum + (Number(p.last_score) || 0), 0) / practicedCount
          )
        : 0;

    const criticalItems = progress.filter((p) => (p.last_score || 0) < 50);
    const developingItems = progress.filter(
      (p) => (p.last_score || 0) >= 50 && (p.last_score || 0) < 80
    );
    const masteredItems = progress.filter((p) => (p.last_score || 0) >= 80);
    const needsAttentionItems = progress.filter((p) => (p.last_score || 0) < 80);
    const dueItems = progress.filter((p) => isDueNow(p.next_review_date));

    const critPct = practicedCount > 0 ? Math.round((criticalItems.length / practicedCount) * 100) : 0;
    const devPct = practicedCount > 0 ? Math.round((developingItems.length / practicedCount) * 100) : 0;
    const mastPct = practicedCount > 0 ? Math.round((masteredItems.length / practicedCount) * 100) : 0;

    // Aggregate average accuracy per body part across latest sign attempts
    const regionTotals = {};
    progress.forEach((p) => {
      const rs = p.region_scores || {};
      Object.entries(rs).forEach(([key, val]) => {
        const label = REGION_DISPLAY[key] || key;
        if (!regionTotals[label]) regionTotals[label] = { sum: 0, count: 0 };
        regionTotals[label].sum += Number(val) || 0;
        regionTotals[label].count += 1;
      });
    });

    let weakestRegion = null;
    Object.entries(regionTotals).forEach(([label, { sum, count }]) => {
      const avg = Math.round(sum / count);
      if (!weakestRegion || avg < weakestRegion.avg) {
        weakestRegion = { label, avg };
      }
    });

    // Top 3 lowest-scoring signs for the Priority Focus card
    const sortedByScoreAsc = [...progress].sort(
      (a, b) => (a.last_score || 0) - (b.last_score || 0)
    );
    const prioritySigns = (criticalItems.length > 0 ? criticalItems : needsAttentionItems)
      .slice()
      .sort((a, b) => (a.last_score || 0) - (b.last_score || 0))
      .slice(0, 3);

    // Sparkline points from real chronological attempt history
    const timeline = progress
      .flatMap((p) => p.history || [])
      .filter((h) => h && h.created_at && typeof h.score === "number")
      .sort((a, b) => a.created_at.localeCompare(b.created_at))
      .slice(-10)
      .map((h) => h.score);

    const sparkValues =
      timeline.length >= 2
        ? timeline
        : sortedByScoreAsc.length >= 2
          ? sortedByScoreAsc.slice(-6).map((p) => Number(p.last_score) || 0)
          : [avgScore, avgScore];

    return {
      practicedCount,
      unpracticed,
      coveragePct,
      avgScore,
      criticalCount: criticalItems.length,
      developingCount: developingItems.length,
      masteredCount: masteredItems.length,
      needsAttentionCount: needsAttentionItems.length,
      dueCount: dueItems.length,
      nextDueSign: dueItems[0]?.sign_name || null,
      critPct,
      devPct,
      mastPct,
      weakestRegion,
      prioritySigns,
      sparkValues,
    };
  }, [progress, totalSigns]);

  const filteredAndSorted = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const filtered = progress.filter((p) => {
      if (filterTab === "due" && !isDueNow(p.next_review_date)) return false;
      if (filterTab === "attention" && (p.last_score || 0) >= 80) return false;
      if (filterTab === "mastered" && (p.last_score || 0) < 80) return false;
      if (q && !p.sign_name.toLowerCase().includes(q)) return false;
      return true;
    });

    const sorted = [...filtered];
    if (sortBy === "lowest") {
      sorted.sort((a, b) => {
        const diff = (a.last_score || 0) - (b.last_score || 0);
        if (diff !== 0) return diff;
        return (a.last_practiced_at || "").localeCompare(b.last_practiced_at || "");
      });
    } else if (sortBy === "highest") {
      sorted.sort((a, b) => (b.last_score || 0) - (a.last_score || 0));
    } else if (sortBy === "oldest") {
      sorted.sort((a, b) =>
        (a.last_practiced_at || "0000").localeCompare(b.last_practiced_at || "0000")
      );
    } else if (sortBy === "overdue") {
      sorted.sort((a, b) => {
        const dateCmp = (a.next_review_date || "9999").localeCompare(
          b.next_review_date || "9999"
        );
        if (dateCmp !== 0) return dateCmp;
        return (a.last_score || 0) - (b.last_score || 0);
      });
    }
    return sorted;
  }, [progress, filterTab, sortBy, searchQuery]);

  const groupedTracks = useMemo(() => {
    const assigned = new Set();
    const built = TRACK_DEFINITIONS.map((def) => {
      if (def.id === "everyday") return { ...def, items: [] };
      const items = filteredAndSorted.filter((p) => {
        const norm = p.sign_name.toLowerCase().trim();
        if (def.keywords.includes(norm)) {
          assigned.add(p.sign_name);
          return true;
        }
        return false;
      });
      return { ...def, items };
    });

    const everyday = built.find((t) => t.id === "everyday");
    if (everyday) {
      everyday.items = filteredAndSorted.filter((p) => !assigned.has(p.sign_name));
    }
    return built.filter((t) => t.items.length > 0);
  }, [filteredAndSorted]);

  const sparkPath = useMemo(() => {
    const vals = stats.sparkValues;
    if (!vals || vals.length < 2) return "M 2 22 L 78 22";
    const minVal = Math.min(...vals);
    const maxVal = Math.max(...vals);
    const span = Math.max(10, maxVal - minVal);
    return vals
      .map((v, i) => {
        const x = (i / (vals.length - 1)) * 74 + 3;
        const y = 24 - ((v - minVal) / span) * 18;
        return `${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(" ");
  }, [stats.sparkValues]);

  function handleExportCsv() {
    const headers = [
      "Sign",
      "Last Score (%)",
      "Status",
      "Trend Delta",
      "Weakest Part",
      "Weakest Part Score (%)",
      "Attempts",
      "Repetitions",
      "Interval (days)",
      "Last Practiced",
      "Next Review",
    ];
    const rows = filteredAndSorted.map((p) => {
      const score = Math.round(p.last_score || 0);
      const status = getStatusMeta(score).label;
      const lp = formatLastPracticed(p.last_practiced_at);
      const nextRev = isDueNow(p.next_review_date)
        ? "Due Now"
        : formatNextReviewDate(p.next_review_date);
      return [
        formatSignLabel(p.sign_name),
        score,
        status,
        p.trend_delta !== null && p.trend_delta !== undefined ? p.trend_delta : "",
        p.weakest_part || "",
        p.weakest_score ?? "",
        p.attempts_count ?? 1,
        p.repetitions ?? 0,
        p.interval_days ?? 1,
        lp.relative ? `${lp.text} (${lp.relative})` : lp.text,
        nextRev,
      ]
        .map(escapeCsv)
        .join(",");
    });

    const csv = [headers.join(","), ...rows].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `signbridge_progress_${getTodayUtcStr()}.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center py-20 text-slate-500 gap-2">
        <Loader2 className="w-6 h-6 animate-spin text-teal-600" />
        <span className="text-xs font-medium">Loading review & progress analytics...</span>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-5">
      {/* Header Row */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-slate-900">
            Review & Progress Dashboard
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Analyze your sign mastery, SM-2 spaced repetition schedules, and priority target areas.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleExportCsv}
            disabled={progress.length === 0}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-white border border-slate-200 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40 transition cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Export Report (CSV)
          </button>

          <button
            type="button"
            onClick={() => loadData(true)}
            disabled={refreshing}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-white border border-slate-200 text-xs font-medium text-slate-700 hover:bg-slate-50 transition cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-red-50 border border-red-200 text-xs text-red-700">
          {error}
        </div>
      )}

      {/* 2-Column Insights Row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Left: Vocabulary Health & Focus Areas */}
        <div className="rounded-2xl border border-slate-200/80 bg-[#FAF9F6] p-4 flex flex-col justify-between gap-3">
          <div>
            <h3 className="text-sm font-bold text-slate-900">
              Vocabulary Health & Focus Areas
            </h3>

            {/* 3-Bucket Distribution Bar */}
            <div className="w-full h-2.5 rounded-full bg-slate-200 overflow-hidden flex mt-3">
              {stats.critPct > 0 && (
                <div
                  className="h-full bg-red-500 transition-all"
                  style={{ width: `${stats.critPct}%` }}
                />
              )}
              {stats.devPct > 0 && (
                <div
                  className="h-full bg-amber-400 transition-all"
                  style={{ width: `${stats.devPct}%` }}
                />
              )}
              {stats.mastPct > 0 && (
                <div
                  className="h-full bg-emerald-500 transition-all"
                  style={{ width: `${stats.mastPct}%` }}
                />
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-medium mt-1.5">
              <span className="text-red-600">
                Critical (below 50%): {stats.critPct}%
              </span>
              <span className="text-amber-600">
                Developing (50–79%): {stats.devPct}%
              </span>
              <span className="text-emerald-600">
                Mastered (80%+): {stats.mastPct}%
              </span>
            </div>
          </div>

          <div className="flex flex-col gap-1.5">
            {stats.weakestRegion ? (
              <>
                <span className="inline-flex items-center gap-1.5 w-fit px-3 py-1 rounded-full bg-white border border-slate-200 text-xs font-semibold text-slate-800">
                  <Hand className="w-3.5 h-3.5 text-slate-600" />
                  Weakest Body Part: {stats.weakestRegion.label} (Avg {stats.weakestRegion.avg}%)
                </span>
                <p className="text-[11px] text-slate-500">
                  {REGION_TIPS[stats.weakestRegion.label] ||
                    "Focus on smooth landmark alignment in Practice Coach."}
                </p>
              </>
            ) : (
              <p className="text-[11px] text-slate-500">
                Record a practice attempt to unlock body-part accuracy insights.
              </p>
            )}
          </div>
        </div>

        {/* Right: Priority Focus Card */}
        <div className="rounded-2xl border border-slate-200/80 bg-[#FAF9F6] p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex flex-col gap-2 min-w-0">
            <div className="flex items-center gap-2 text-sm font-bold text-slate-900">
              <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0" />
              <span>Priority Focus: Immediate Attention Needed</span>
            </div>

            {stats.prioritySigns.length > 0 ? (
              <>
                <span className="inline-flex items-center w-fit px-2.5 py-0.5 rounded-full bg-amber-50 border border-amber-200 text-[11px] font-semibold text-amber-800">
                  {stats.criticalCount > 0
                    ? `${stats.criticalCount} ${stats.criticalCount === 1 ? "Sign" : "Signs"} Below 50%`
                    : `${stats.needsAttentionCount} ${stats.needsAttentionCount === 1 ? "Sign" : "Signs"} Below 80%`}
                </span>
                <p className="text-xs text-slate-600 truncate">
                  {stats.prioritySigns
                    .map((s) => `${formatSignLabel(s.sign_name)} (${Math.round(s.last_score || 0)}%)`)
                    .join(" · ")}
                </p>
              </>
            ) : (
              <p className="text-xs text-emerald-700 font-medium">
                {progress.length > 0
                  ? "Great work — every practiced sign is at 80%+ mastery!"
                  : "Start practicing signs to surface your priority focus queue."}
              </p>
            )}
          </div>

          {stats.prioritySigns.length > 0 && (
            <button
              type="button"
              onClick={() =>
                onStartReviewQueue?.(stats.prioritySigns.map((s) => s.sign_name))
              }
              className="inline-flex items-center justify-center gap-1.5 px-4 py-2.5 rounded-xl bg-indigo-600 text-white text-xs font-semibold hover:bg-indigo-700 transition cursor-pointer shrink-0 shadow-xs"
            >
              <Flame className="w-3.5 h-3.5" />
              Drill Weakest Signs ({stats.prioritySigns.length})
            </button>
          )}
        </div>
      </div>

      {/* 4-Column KPI Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
        {/* KPI 1: Signs Practiced */}
        <div className="rounded-2xl border border-slate-200/80 bg-white p-4 flex items-start gap-3">
          <div className="w-10 h-10 rounded-xl bg-teal-50 text-teal-600 flex items-center justify-center shrink-0">
            <CheckCircle2 className="w-5 h-5" />
          </div>
          <div className="flex-1 min-w-0">
            <p className="text-xs text-slate-500 font-medium">Signs Practiced</p>
            <div className="flex items-baseline justify-between gap-2 mt-0.5">
              <span className="text-xl font-bold text-slate-900">
                {stats.practicedCount} / {totalSigns}
              </span>
              <span className="text-xs font-semibold text-teal-700">
                {stats.coveragePct}%
              </span>
            </div>
            <div className="w-full h-1.5 rounded-full bg-slate-100 overflow-hidden mt-1.5">
              <div
                className="h-full bg-teal-600 rounded-full transition-all"
                style={{ width: `${stats.coveragePct}%` }}
              />
            </div>
            <p className="text-[11px] text-slate-400 mt-1">
              {stats.unpracticed} unpracticed remaining
            </p>
          </div>
        </div>

        {/* KPI 2: Average Score + Mini Sparkline */}
        <div className="rounded-2xl border border-slate-200/80 bg-white p-4 flex items-start gap-3">
          <div className="w-10 h-10 rounded-xl bg-emerald-50 text-emerald-600 flex items-center justify-center shrink-0">
            <TrendingUp className="w-5 h-5" />
          </div>
          <div className="flex-1 min-w-0">
            <p className="text-xs text-slate-500 font-medium">Average Score</p>
            <div className="flex items-center justify-between gap-2 mt-0.5">
              <span className="text-xl font-bold text-slate-900">{stats.avgScore}%</span>
              <svg viewBox="0 0 80 28" className="w-20 h-7 shrink-0" aria-hidden="true">
                <path
                  d={sparkPath}
                  fill="none"
                  stroke="#EA580C"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            <p className="text-[11px] text-slate-400 mt-1">
              {stats.avgScore >= 80
                ? "Mastery Track"
                : stats.avgScore >= 60
                  ? "Needs Work"
                  : "Focus Needed"}{" "}
              · Target: 80%+
            </p>
          </div>
        </div>

        {/* KPI 3: Mastered */}
        <div className="rounded-2xl border border-slate-200/80 bg-white p-4 flex items-start gap-3">
          <div className="w-10 h-10 rounded-xl bg-amber-50 text-amber-600 flex items-center justify-center shrink-0">
            <Award className="w-5 h-5" />
          </div>
          <div className="flex-1 min-w-0">
            <p className="text-xs text-slate-500 font-medium">Mastered (80%+)</p>
            <p className="text-xl font-bold text-slate-900 mt-0.5">
              {stats.masteredCount} / {totalSigns}
            </p>
            <p className="text-[11px] text-slate-400 mt-1">
              Aim for 80%+ for mastery
            </p>
          </div>
        </div>

        {/* KPI 4: Due for Review */}
        <div className="rounded-2xl border border-slate-200/80 bg-white p-4 flex items-start gap-3">
          <div className="w-10 h-10 rounded-xl bg-indigo-50 text-indigo-600 flex items-center justify-center shrink-0">
            <Calendar className="w-5 h-5" />
          </div>
          <div className="flex-1 min-w-0">
            <p className="text-xs text-slate-500 font-medium">Due for Review</p>
            <p className="text-xl font-bold text-slate-900 mt-0.5">
              {stats.dueCount} {stats.dueCount === 1 ? "Sign" : "Signs"}
            </p>
            <p className="text-[11px] text-slate-400 mt-1 truncate">
              {stats.nextDueSign
                ? `SM-2 due today · Next up: ${formatSignLabel(stats.nextDueSign)}`
                : "All caught up on SM-2 reviews"}
            </p>
          </div>
        </div>
      </div>

      {/* Filter Tabs, Sort Control, View Switcher & Search */}
      <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-3 pt-1">
        {/* Filter Pills */}
        <div className="flex flex-wrap items-center gap-1.5">
          {[
            { id: "all", label: `All Practiced (${stats.practicedCount})` },
            { id: "due", label: `Due Now (${stats.dueCount})` },
            { id: "attention", label: `Needs Attention (${stats.needsAttentionCount})` },
            { id: "mastered", label: `Mastered (${stats.masteredCount})` },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setFilterTab(tab.id)}
              className={`px-3 py-1.5 rounded-full text-xs font-semibold transition cursor-pointer ${
                filterTab === tab.id
                  ? "bg-teal-600 text-white shadow-2xs"
                  : "bg-slate-100 text-slate-600 hover:bg-slate-200/80 hover:text-slate-900"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* Right Controls */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-white border border-slate-200 text-xs">
            <ArrowUpDown className="w-3.5 h-3.5 text-slate-400" />
            <span className="text-slate-500">Sorted by:</span>
            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value)}
              className="font-semibold text-slate-800 bg-transparent focus:outline-none cursor-pointer"
            >
              <option value="lowest">Lowest Score First</option>
              <option value="overdue">Most Overdue</option>
              <option value="oldest">Oldest Practiced</option>
              <option value="highest">Highest Score First</option>
            </select>
          </div>

          {sortBy === "lowest" && (
            <span className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-amber-50 border border-amber-200 text-[11px] font-semibold text-amber-800">
              <AlertTriangle className="w-3 h-3" />
              Needs Attention Priority
            </span>
          )}

          {/* Priority List / By Lesson Track Switch */}
          <div className="inline-flex items-center bg-slate-100 p-1 rounded-xl">
            <button
              type="button"
              onClick={() => setViewMode("list")}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-medium transition cursor-pointer ${
                viewMode === "list"
                  ? "bg-white text-slate-900 shadow-2xs"
                  : "text-slate-500 hover:text-slate-800"
              }`}
            >
              <List className="w-3.5 h-3.5" />
              Priority List
            </button>
            <button
              type="button"
              onClick={() => setViewMode("tracks")}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-medium transition cursor-pointer ${
                viewMode === "tracks"
                  ? "bg-white text-slate-900 shadow-2xs"
                  : "text-slate-500 hover:text-slate-800"
              }`}
            >
              <Layers className="w-3.5 h-3.5" />
              By Lesson Track
            </button>
          </div>

          {/* Search Input */}
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search signs..."
              className="pl-8 pr-3 py-1.5 rounded-xl border border-slate-200 bg-white text-xs text-slate-800 placeholder:text-slate-400 w-40 focus:outline-none focus:ring-2 focus:ring-teal-500/30 focus:border-teal-500"
            />
          </div>
        </div>
      </div>

      {/* Main Content: Priority Table or By Lesson Track */}
      {filteredAndSorted.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-[#FAF9F6] py-12 px-6 text-center">
          <p className="text-sm font-semibold text-slate-700">
            No matching signs found
          </p>
          <p className="text-xs text-slate-500 mt-1">
            {progress.length === 0
              ? "Practice your first sign in Practice & Learn to start tracking progress."
              : "Try switching filter tabs or clearing your search query."}
          </p>
        </div>
      ) : viewMode === "list" ? (
        <div className="rounded-2xl border border-slate-200/80 overflow-hidden bg-white">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse min-w-[920px]">
              <thead>
                <tr className="bg-[#FAF9F6] border-b border-slate-200/80 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                  <th className="py-3 px-4">Sign</th>
                  <th className="py-3 px-3">Last Score / Accuracy</th>
                  <th className="py-3 px-3">Trend</th>
                  <th className="py-3 px-3">Weakest Part</th>
                  <th className="py-3 px-3">Repetitions</th>
                  <th className="py-3 px-3">Interval</th>
                  <th className="py-3 px-3">Last Practiced</th>
                  <th className="py-3 px-3">Next Review</th>
                  <th className="py-3 px-4 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-xs">
                {filteredAndSorted.map((row) => {
                  const score = Math.round(row.last_score || 0);
                  const meta = getStatusMeta(score);
                  const lp = formatLastPracticed(row.last_practiced_at);
                  const due = isDueNow(row.next_review_date);
                  const isUrgentDue = due && score < 50;

                  return (
                    <tr
                      key={row.sign_name}
                      className="hover:bg-slate-50/70 transition-colors"
                    >
                      {/* Sign + Status Badge */}
                      <td className="py-3 px-4">
                        <div className="flex items-center gap-2">
                          <span className="font-semibold text-slate-900">
                            {formatSignLabel(row.sign_name)}
                          </span>
                          <span
                            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold border ${meta.badgeClass}`}
                          >
                            {meta.showAlert && <AlertTriangle className="w-2.5 h-2.5" />}
                            {meta.label}
                          </span>
                        </div>
                      </td>

                      {/* Last Score Progress Bar */}
                      <td className="py-3 px-3">
                        <div className="flex items-center gap-2.5">
                          <div className="w-24 h-2 rounded-full bg-slate-100 overflow-hidden shrink-0">
                            <div
                              className={`h-full rounded-full ${meta.barClass}`}
                              style={{ width: `${Math.min(100, Math.max(4, score))}%` }}
                            />
                          </div>
                          <span className="font-semibold text-slate-800 w-9">
                            {score}%
                          </span>
                        </div>
                      </td>

                      {/* Trend Delta */}
                      <td className="py-3 px-3">
                        {row.trend_delta === null ||
                        row.trend_delta === undefined ||
                        row.trend_delta === 0 ? (
                          <span className="text-slate-400 font-medium">—</span>
                        ) : row.trend_delta > 0 ? (
                          <span className="inline-flex items-center gap-0.5 font-semibold text-emerald-600">
                            <ArrowUpRight className="w-3.5 h-3.5" />+{row.trend_delta}%
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-0.5 font-semibold text-red-600">
                            <ArrowDownRight className="w-3.5 h-3.5" />
                            {row.trend_delta}%
                          </span>
                        )}
                      </td>

                      {/* Weakest Part */}
                      <td className="py-3 px-3 text-slate-700 font-medium">
                        {row.weakest_part
                          ? `${row.weakest_part} (${row.weakest_score}%)`
                          : "—"}
                      </td>

                      {/* Repetitions */}
                      <td className="py-3 px-3 text-slate-600 font-medium">
                        {row.repetitions ?? 0}x
                      </td>

                      {/* Interval */}
                      <td className="py-3 px-3 text-slate-600">
                        {row.interval_days ?? 1} day(s)
                      </td>

                      {/* Last Practiced Date & Relative Tag */}
                      <td className="py-3 px-3">
                        <span
                          className={
                            lp.isStale
                              ? "text-amber-700 font-medium"
                              : "text-slate-600"
                          }
                        >
                          {lp.text}
                          {lp.relative ? (
                            <span className="text-slate-400 ml-1">({lp.relative})</span>
                          ) : null}
                        </span>
                      </td>

                      {/* Next Review */}
                      <td className="py-3 px-3">
                        {due ? (
                          <span
                            className={`inline-flex px-2.5 py-0.5 rounded-full text-[11px] font-semibold border ${
                              isUrgentDue
                                ? "bg-red-50 text-red-700 border-red-200"
                                : "bg-amber-50 text-amber-800 border-amber-200"
                            }`}
                          >
                            Due Now
                          </span>
                        ) : (
                          <span className="text-slate-600 font-medium">
                            {formatNextReviewDate(row.next_review_date)}
                          </span>
                        )}
                      </td>

                      {/* Action */}
                      <td className="py-3 px-4 text-right">
                        <button
                          type="button"
                          onClick={() => onPracticeSign?.(row.sign_name)}
                          className="font-semibold text-teal-700 hover:text-teal-900 hover:underline cursor-pointer"
                        >
                          Practice
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {groupedTracks.map((track) => {
            const masteredInTrack = track.items.filter((i) => (i.last_score || 0) >= 80).length;
            const avgTrackScore = Math.round(
              track.items.reduce((s, i) => s + (i.last_score || 0), 0) / track.items.length
            );
            return (
              <div
                key={track.id}
                className="rounded-2xl border border-slate-200/80 bg-[#FAF9F6] p-4 flex flex-col gap-3"
              >
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h4 className="text-sm font-bold text-slate-900">{track.title}</h4>
                    <p className="text-[11px] text-slate-500">
                      {track.items.length} shown · {masteredInTrack} mastered · Avg {avgTrackScore}%
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      onStartReviewQueue?.(track.items.map((i) => i.sign_name))
                    }
                    className="px-2.5 py-1 rounded-lg bg-white border border-slate-200 text-[11px] font-semibold text-teal-700 hover:border-teal-400 cursor-pointer"
                  >
                    Drill Track
                  </button>
                </div>

                <div className="flex flex-col gap-2">
                  {track.items.map((row) => {
                    const score = Math.round(row.last_score || 0);
                    const meta = getStatusMeta(score);
                    const lp = formatLastPracticed(row.last_practiced_at);
                    return (
                      <div
                        key={row.sign_name}
                        className="flex items-center justify-between gap-3 px-3 py-2 rounded-xl bg-white border border-slate-200/80 text-xs"
                      >
                        <div className="min-w-0">
                          <div className="flex items-center gap-2">
                            <span className="font-semibold text-slate-900 truncate">
                              {formatSignLabel(row.sign_name)}
                            </span>
                            <span
                              className={`px-1.5 py-0.5 rounded-full text-[10px] font-semibold border ${meta.badgeClass}`}
                            >
                              {score}%
                            </span>
                          </div>
                          <p className="text-[11px] text-slate-400 truncate mt-0.5">
                            Last: {lp.relative || lp.text}
                            {row.weakest_part ? ` · Focus: ${row.weakest_part}` : ""}
                          </p>
                        </div>

                        <button
                          type="button"
                          onClick={() => onPracticeSign?.(row.sign_name)}
                          className="font-semibold text-teal-700 hover:underline shrink-0 cursor-pointer"
                        >
                          Practice
                        </button>
                      </div>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
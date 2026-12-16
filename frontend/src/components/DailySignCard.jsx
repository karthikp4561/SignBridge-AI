import { useEffect, useState } from "react";
import {
  Flame,
  Sparkles,
  Clock,
  Play,
  CheckCircle2,
  RotateCcw,
} from "lucide-react";
import { fetchDailySummary } from "../api";

function formatSignLabel(raw) {
  if (!raw) return "—";
  return raw.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export default function DailySignCard({
  userId = 1,
  refreshKey = "",
  onPracticeSign,
  onStartReviewQueue,
}) {
  const [summary, setSummary] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    fetchDailySummary(userId)
      .then((data) => {
        if (active) {
          setSummary(data);
          setLoading(false);
        }
      })
      .catch(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [userId, refreshKey]);

  if (loading || !summary) return null;

  const {
    streak_days,
    practiced_today,
    due_count,
    due_signs,
    mastered_count,
    total_signs,
    sign_of_the_day,
    sotd_completed_today,
    sotd_last_score,
  } = summary;

  return (
    <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
      {/* Card 1: Daily Practice Streak */}
      <div className="bg-white rounded-2xl border border-slate-200/80 shadow-xs p-4 flex items-center justify-between">
        <div className="flex items-center gap-3.5">
          <div
            className={`w-11 h-11 rounded-xl flex items-center justify-center ${
              streak_days > 0
                ? "bg-orange-50 text-orange-600 border border-orange-200/80"
                : "bg-slate-100 text-slate-500"
            }`}
          >
            <Flame className="w-5 h-5" />
          </div>
          <div>
            <p className="text-xs font-medium text-slate-500 uppercase tracking-wider">
              Daily Streak
            </p>
            <div className="flex items-baseline gap-2 mt-0.5">
              <span className="text-2xl font-bold text-slate-900">
                {streak_days} {streak_days === 1 ? "Day" : "Days"}
              </span>
              <span
                className={`text-xs font-medium px-2 py-0.5 rounded-full ${
                  practiced_today
                    ? "bg-emerald-50 text-emerald-700"
                    : "bg-amber-50 text-amber-700"
                }`}
              >
                {practiced_today ? "Done today" : "Practice today"}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Card 2: SM-2 Due Reviews & Mastery */}
      <div className="bg-white rounded-2xl border border-slate-200/80 shadow-xs p-4 flex items-center justify-between gap-3">
        <div className="flex items-center gap-3.5">
          <div className="w-11 h-11 rounded-xl bg-indigo-50 text-indigo-600 border border-indigo-200/80 flex items-center justify-center">
            <Clock className="w-5 h-5" />
          </div>
          <div>
            <p className="text-xs font-medium text-slate-500 uppercase tracking-wider">
              Due Reviews
            </p>
            <p className="text-xl font-bold text-slate-900 mt-0.5">
              {due_count} {due_count === 1 ? "Sign" : "Signs"}
            </p>
            <p className="text-xs text-slate-500">
              Mastered: {mastered_count} / {total_signs}
            </p>
          </div>
        </div>

        {due_count > 0 && (
          <button
            onClick={() => onStartReviewQueue?.(due_signs)}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold bg-indigo-600 text-white hover:bg-indigo-700 transition-colors cursor-pointer shrink-0"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Review Now
          </button>
        )}
      </div>

      {/* Card 3: Sign of the Day */}
      <div className="bg-gradient-to-r from-teal-600 to-emerald-600 rounded-2xl shadow-xs p-4 text-white flex items-center justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-1.5 text-xs font-medium text-teal-100 uppercase tracking-wider">
            <Sparkles className="w-3.5 h-3.5" />
            <span>Sign of the Day</span>
          </div>
          <p className="text-xl font-bold truncate mt-0.5">
            {formatSignLabel(sign_of_the_day)}
          </p>
          <p className="text-xs text-teal-100 mt-0.5 flex items-center gap-1">
            {sotd_completed_today ? (
              <>
                <CheckCircle2 className="w-3.5 h-3.5 text-white" />
                <span>Completed today</span>
              </>
            ) : sotd_last_score !== null ? (
              <span>Last score: {sotd_last_score}%</span>
            ) : (
              <span>30-sec quick drill</span>
            )}
          </p>
        </div>

        <button
          onClick={() => onPracticeSign?.(sign_of_the_day)}
          disabled={!sign_of_the_day}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-semibold bg-white text-teal-700 hover:bg-teal-50 transition-colors cursor-pointer shrink-0 shadow-xs"
        >
          <Play className="w-3.5 h-3.5 fill-current" />
          Practice
        </button>
      </div>
    </div>
  );
}
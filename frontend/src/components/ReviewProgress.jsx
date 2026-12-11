import { useEffect, useState } from "react";
import {
  Award,
  CalendarClock,
  CheckCircle2,
  Loader2,
  Play,
  RefreshCw,
  TrendingUp,
} from "lucide-react";
import { fetchSigns, fetchUserProgress } from "../api";

export default function ReviewProgress({ onPracticeSign, onStartReviewQueue }) {
  const [items, setItems] = useState([]);
  const [totalCatalogSigns, setTotalCatalogSigns] = useState(55);
  const [filter, setFilter] = useState("all");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadProgress() {
    setLoading(true);
    setError("");
    try {
      const [progressData, signsData] = await Promise.all([
        fetchUserProgress(1),
        fetchSigns().catch(() => null),
      ]);
      setItems(Array.isArray(progressData) ? progressData : []);
      const signList = signsData?.signs || signsData || [];
      if (Array.isArray(signList) && signList.length > 0) {
        setTotalCatalogSigns(signList.length);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadProgress();
  }, []);

  const totalPracticed = items.length;
  const avgScore = totalPracticed
    ? Math.round(items.reduce((sum, i) => sum + (i.last_score || 0), 0) / totalPracticed)
    : 0;
  const masteredCount = items.filter((i) => (i.last_score || 0) >= 80).length;

  const today = new Date().toLocaleDateString("en-CA");
  const dueItems = items.filter(
    (i) => !i.next_review_date || i.next_review_date.slice(0, 10) <= today
  );
  const dueCount = dueItems.length;

  const sortedItems = [...items]
    .sort((a, b) => (a.next_review_date || "").localeCompare(b.next_review_date || ""))
    .filter((item) => {
      const score = Math.round(item.last_score || 0);
      const isDue = !item.next_review_date || item.next_review_date.slice(0, 10) <= today;
      if (filter === "due") return isDue;
      if (filter === "weak") return score < 80;
      if (filter === "mastered") return score >= 80;
      return true;
    });

  return (
    <div className="flex flex-col gap-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-100">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            Review & Progress Dashboard
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Track your sign mastery and SM-2 spaced repetition review schedule.
          </p>
        </div>

        <button
          onClick={loadProgress}
          disabled={loading}
          className="flex items-center gap-2 px-3.5 py-2 rounded-xl bg-white border border-slate-200 text-slate-700 text-xs font-medium hover:bg-slate-50 transition cursor-pointer self-start sm:self-auto"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-red-50 border border-red-200 text-xs text-red-700">
          {error}
        </div>
      )}

      {/* SM-2 Due Review Queue Banner */}
      {!loading && dueCount > 0 && (
        <div className="p-4 rounded-2xl bg-teal-50/80 border border-teal-200 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-start sm:items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-teal-600 text-white flex items-center justify-center shrink-0">
              <CalendarClock className="w-5 h-5" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                {dueCount} Sign{dueCount === 1 ? "" : "s"} Due for SM-2 Spaced Review Today
              </h3>
              <p className="text-xs text-slate-600 mt-0.5">
                Next up:{" "}
                <span className="font-semibold capitalize text-teal-800">
                  {dueItems
                    .slice(0, 4)
                    .map((d) => d.sign_name)
                    .join(", ")}
                  {dueCount > 4 ? ` +${dueCount - 4} more` : ""}
                </span>
              </p>
            </div>
          </div>

          <button
            onClick={() => {
              const queue = dueItems.map((d) => d.sign_name);
              if (onStartReviewQueue) onStartReviewQueue(queue);
              else onPracticeSign?.(queue[0]);
            }}
            className="flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-teal-600 text-white text-xs font-semibold hover:bg-teal-700 transition cursor-pointer shrink-0 shadow-2xs"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            Practice Due Queue ({dueCount})
          </button>
        </div>
      )}

      {/* Stat Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {[
          {
            label: "Signs Practiced",
            value: `${totalPracticed} / ${totalCatalogSigns}`,
            icon: CheckCircle2,
            color: "text-teal-600 bg-teal-50",
          },
          {
            label: "Average Score",
            value: `${avgScore}%`,
            icon: TrendingUp,
            color: "text-emerald-600 bg-emerald-50",
          },
          {
            label: "Mastered (80%+)",
            value: masteredCount,
            icon: Award,
            color: "text-amber-600 bg-amber-50",
          },
          {
            label: "Due for Review",
            value: dueCount,
            icon: CalendarClock,
            color: "text-slate-700 bg-slate-100",
          },
        ].map(({ label, value, icon: Icon, color }) => (
          <div
            key={label}
            className="p-4 rounded-2xl bg-[#FAF9F6] border border-slate-200/80 flex items-center gap-3.5"
          >
            <div className={`w-10 h-10 rounded-xl flex items-center justify-center ${color}`}>
              <Icon className="w-5 h-5" />
            </div>
            <div>
              <p className="text-xs text-slate-500 font-medium">{label}</p>
              <p className="text-xl font-bold text-slate-900 mt-0.5">{value}</p>
            </div>
          </div>
        ))}
      </div>

      {/* Filter Pills */}
      {!loading && items.length > 0 && (
        <div className="flex flex-wrap items-center gap-2">
          {[
            { id: "all", label: `All Practiced (${items.length})` },
            { id: "due", label: `Due Now (${dueCount})` },
            { id: "weak", label: `Needs Practice (${items.length - masteredCount})` },
            { id: "mastered", label: `Mastered (${masteredCount})` },
          ].map((tab) => (
            <button
              key={tab.id}
              onClick={() => setFilter(tab.id)}
              className={`px-3 py-1.5 rounded-xl text-xs font-medium transition cursor-pointer ${
                filter === tab.id
                  ? "bg-slate-900 text-white"
                  : "bg-slate-100 text-slate-600 hover:text-slate-900"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      )}

      {/* Progress Table */}
      {loading ? (
        <div className="py-16 flex flex-col items-center justify-center gap-2 text-slate-400">
          <Loader2 className="w-6 h-6 animate-spin text-teal-600" />
          <span className="text-xs">Loading your practice history...</span>
        </div>
      ) : sortedItems.length === 0 ? (
        <div className="py-16 rounded-2xl border border-dashed border-slate-300 bg-slate-50/50 flex flex-col items-center justify-center gap-2 text-center px-4">
          <p className="text-sm font-semibold text-slate-700">
            {items.length === 0 ? "No practice attempts yet" : "No signs match this filter"}
          </p>
          <p className="text-xs text-slate-500 max-w-sm">
            {items.length === 0
              ? "Head over to Practice & Learn, record your first sign, and your SM-2 review schedule will appear here automatically."
              : "Switch to another filter tab above to view your practiced signs."}
          </p>
        </div>
      ) : (
        <div className="overflow-x-auto rounded-2xl border border-slate-200/80">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200/80 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                <th className="py-3 px-4">Sign</th>
                <th className="py-3 px-4">Last Score</th>
                <th className="py-3 px-4">Repetitions</th>
                <th className="py-3 px-4">Interval</th>
                <th className="py-3 px-4">Next Review</th>
                <th className="py-3 px-4 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-sm">
              {sortedItems.map((item) => {
                const score = Math.round(item.last_score || 0);
                const reviewDate = item.next_review_date
                  ? item.next_review_date.slice(0, 10)
                  : "Today";
                const isDue = reviewDate <= today;

                return (
                  <tr key={item.sign_name} className="hover:bg-slate-50/70 transition">
                    <td className="py-3.5 px-4 font-semibold text-slate-900 capitalize">
                      {item.sign_name}
                    </td>
                    <td className="py-3.5 px-4">
                      <div className="flex items-center gap-2.5">
                        <div className="w-24 h-2 rounded-full bg-slate-100 overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              score >= 80
                                ? "bg-teal-500"
                                : score >= 60
                                  ? "bg-amber-500"
                                  : "bg-red-500"
                            }`}
                            style={{ width: `${Math.min(100, Math.max(0, score))}%` }}
                          />
                        </div>
                        <span className="text-xs font-semibold text-slate-700">
                          {score}%
                        </span>
                      </div>
                    </td>
                    <td className="py-3.5 px-4 text-xs text-slate-600">
                      {item.repetitions}x
                    </td>
                    <td className="py-3.5 px-4 text-xs text-slate-600">
                      {item.interval_days} day(s)
                    </td>
                    <td className="py-3.5 px-4">
                      <span
                        className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium ${
                          isDue
                            ? "bg-amber-50 text-amber-700 border border-amber-200"
                            : "bg-emerald-50 text-emerald-700 border-emerald-200"
                        }`}
                      >
                        {isDue ? "Due Now" : reviewDate}
                      </span>
                    </td>
                    <td className="py-3.5 px-4 text-right">
                      <button
                        onClick={() => onPracticeSign?.(item.sign_name)}
                        className="text-xs font-semibold text-teal-700 hover:underline cursor-pointer"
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
      )}
    </div>
  );
}
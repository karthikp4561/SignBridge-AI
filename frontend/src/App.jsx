import { useEffect, useState } from "react";
import {
  Activity,
  BookOpen,
  Camera,
  CheckCircle2,
  HelpCircle,
  Mic,
  BarChart3,
  Wifi,
  WifiOff,
} from "lucide-react";
import { checkHealth } from "./api";
import SpeechToSign from "./components/SpeechToSign";
import PracticeCoach from "./components/PracticeCoach";
import ReviewProgress from "./components/ReviewProgress";
import LiveTranslator from "./components/LiveTranslator";
import DailySignCard from "./components/DailySignCard";
import QuizMode from "./components/QuizMode";

const TABS = [
  { id: "coach", label: "Practice & Learn", icon: BookOpen },
  { id: "translator", label: "Live Translator", icon: Camera },
  { id: "speech", label: "Speech to Sign", icon: Mic },
  { id: "quiz", label: "Quiz Mode", icon: HelpCircle },
  { id: "progress", label: "Review & Progress", icon: BarChart3 },
];



export default function App() {
  const [activeTab, setActiveTab] = useState("coach");
  const [coachSign, setCoachSign] = useState("");
  const [reviewQueue, setReviewQueue] = useState([]);
  const [apiStatus, setApiStatus] = useState({ online: false, signs: 0 });

  useEffect(() => {
    checkHealth()
      .then((data) => setApiStatus({ online: true, signs: data.signs_loaded }))
      .catch(() => setApiStatus({ online: false, signs: 0 }));
  }, []);

  function handleLaunchPractice(signName = "") {
    setReviewQueue([]);
    if (typeof signName === "string" && signName.trim()) {
      setCoachSign(signName.trim());
    }
    setActiveTab("coach");
  }

  function handleStartReviewQueue(queue = []) {
    const cleaned = Array.isArray(queue) ? queue.filter(Boolean) : [];
    setReviewQueue(cleaned);
    if (cleaned.length > 0) {
      setCoachSign(cleaned[0]);
    }
    setActiveTab("coach");
  }

  return (
    <div className="min-h-screen flex flex-col bg-[#FAF9F6] text-slate-900">
      {/* Top Navigation Bar */}
      <header className="sticky top-0 z-20 bg-white/90 backdrop-blur border-b border-slate-200/80">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between">
          {/* Brand */}
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-teal-600 text-white flex items-center justify-center shadow-sm">
              <Activity className="w-5 h-5" />
            </div>
            <div>
              <span className="font-bold text-lg tracking-tight text-slate-900">
                SignBridge AI
              </span>
              <span className="hidden sm:inline-block ml-2 text-xs font-medium text-teal-700 bg-teal-50 px-2 py-0.5 rounded-full border border-teal-100">
                ISL Platform
              </span>
            </div>
          </div>

          {/* Center Navigation */}
          <nav className="hidden md:flex items-center gap-1">
            {TABS.map(({ id, label, icon: Icon }) => {
              const active = activeTab === id;
              return (
                <button
                  key={id}
                  onClick={() => setActiveTab(id)}
className={`flex items-center gap-1.5 px-3 lg:px-4 py-2 rounded-xl text-sm font-medium whitespace-nowrap transition-all cursor-pointer ${                    active
                      ? "bg-teal-50 text-teal-700 border border-teal-200/70"
                      : "text-slate-600 hover:text-slate-900 hover:bg-slate-100/70"
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  {label}
                </button>
              );
            })}
          </nav>

          {/* Right Status Badge */}
          <div className="flex items-center gap-3">
            <div
              className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium border ${
                apiStatus.online
                  ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                  : "bg-amber-50 text-amber-700 border-amber-200"
              }`}
            >
              {apiStatus.online ? (
                <>
                  <Wifi className="w-3.5 h-3.5" />
                  <span>API Connected · {apiStatus.signs} Signs</span>
                </>
              ) : (
                <>
                  <WifiOff className="w-3.5 h-3.5" />
                  <span>Backend Offline</span>
                </>
              )}
            </div>
          </div>
        </div>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-6 py-8">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 mb-8">
          <div>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
              Welcome back, Karthik
            </h1>
            <p className="text-sm text-slate-500 mt-1">
              Indian Sign Language Recognition, Speech Translation & Adaptive Learning Coach
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs font-medium text-slate-600 bg-white px-4 py-2 rounded-xl border border-slate-200 shadow-xs">
            <CheckCircle2 className="w-4 h-4 text-teal-600" />
            <span>Model: SignTransformer · 90.97% Test Acc</span>
          </div>
        </div>

        {/* Daily Streak, Due Reviews & Sign of the Day */}
        <DailySignCard
        userId={1}
        refreshKey={activeTab}
        onPracticeSign={handleLaunchPractice}
        onStartReviewQueue={handleStartReviewQueue}
       />

        {/* Active Module Container */}
        <div className="bg-white rounded-2xl border border-slate-200/80 shadow-xs p-6 min-h-[460px]">
          {activeTab === "coach" ? (
         <PracticeCoach
           initialSign={coachSign}
           reviewQueue={reviewQueue}
           onClearQueue={() => setReviewQueue([])}
         />
       ) : activeTab === "translator" ? (
         <LiveTranslator />
       ) : activeTab === "speech" ? (
         <SpeechToSign />
       ) : activeTab === "quiz" ? (
         <QuizMode
           onPracticeSign={handleLaunchPractice}
           onPracticeMissed={handleStartReviewQueue}
         />
       ) : (
         <ReviewProgress
           onPracticeSign={handleLaunchPractice}
           onStartReviewQueue={handleStartReviewQueue}
         />
       )}
        </div>
      </main>
    </div>
  );
}
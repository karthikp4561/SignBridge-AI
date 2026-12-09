import { useCallback, useState } from "react";
import { Loader2, Send, Upload, Volume2 } from "lucide-react";
import { audioToSign, textToSign } from "../api";
import SignCanvas from "./SignCanvas";

const EXAMPLES = [
  "The boy saw a big bird on the boat",
  "Warm weather is alright today",
  "A boy is on the train",
];

export default function SpeechToSign() {
  const [inputText, setInputText] = useState(EXAMPLES[0]);
  const [result, setResult] = useState(null);
  const [activeIdx, setActiveIdx] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function handleTranslateText(e) {
    e?.preventDefault();
    if (!inputText.trim()) return;
    setLoading(true);
    setError("");
    try {
      const data = await textToSign(inputText, true);
      setResult(data);
      setActiveIdx(0);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleAudioUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError("");
    try {
      const data = await audioToSign(file, true);
      setInputText(data.transcript || "");
      setResult(data);
      setActiveIdx(0);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const handleSequenceNext = useCallback(() => {
    if (!result?.items?.length) return;
    setActiveIdx((prev) => (prev + 1) % result.items.length);
  }, [result]);

  const activeItem = result?.items?.[activeIdx] || null;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
      {/* Left Column: Input & Gloss Sequence */}
      <div className="lg:col-span-5 flex flex-col gap-5">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">Speech & Text to ISL</h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Convert English sentences or voice recordings into ISL glosses and animated landmarks.
          </p>
        </div>

        <form onSubmit={handleTranslateText} className="flex flex-col gap-3">
          <textarea
            rows={3}
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            placeholder="Type an English sentence..."
            className="w-full rounded-xl border border-slate-200 bg-slate-50/50 p-3.5 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-teal-500/30 focus:border-teal-500"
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
                Click any chip to jump
              </span>
            </div>

            <div className="flex flex-wrap gap-2">
              {result.items.map((item, idx) => {
                const isSelected = idx === activeIdx;
                const isSign = item.type === "sign";
                return (
                  <button
                    key={`${item.word}-${idx}`}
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
                <Volume2 className="w-3.5 h-3.5 text-teal-600" />
                <span>Whisper Transcript: &ldquo;{result.transcript}&rdquo;</span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Right Column: 2D Landmark Animation Stage */}
      <div className="lg:col-span-7 flex flex-col gap-3">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-800">2D Sign Animation Stage</h3>
          <div className="flex items-center gap-3 text-xs text-slate-500">
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-teal-500" /> Left Hand & Pose
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-amber-500" /> Right Hand
            </span>
          </div>
        </div>

        <SignCanvas item={activeItem} onComplete={handleSequenceNext} />
      </div>
    </div>
  );
}
import { useEffect, useRef, useState } from "react";
import { Pause, Play, RotateCcw } from "lucide-react";

const POSE_CONNECTIONS = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
];

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

function extractPoints(frame, offset, count) {
  const pts = [];
  for (let i = 0; i < count; i++) {
    const x = frame[offset + i * 3];
    const y = frame[offset + i * 3 + 1];
    pts.push({ x, y, valid: Math.abs(x) > 1e-4 || Math.abs(y) > 1e-4 });
  }
  return pts;
}

export default function SignCanvas({ item, onComplete }) {
  const canvasRef = useRef(null);
  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);

  const isSign = item?.type === "sign" && Array.isArray(item.landmarks);
  const totalFrames = isSign ? item.landmarks.length : item?.letters?.length || 0;

  // Reset playback whenever the active sign/word changes
  useEffect(() => {
    setFrameIdx(0);
    setPlaying(true);
  }, [item]);

  // Animation loop
  useEffect(() => {
    if (!playing || totalFrames === 0) return;

    const intervalMs = isSign ? Math.round(55 / speed) : Math.round(650 / speed);
    const timer = setInterval(() => {
      setFrameIdx((prev) => {
        if (prev + 1 >= totalFrames) {
          if (onComplete) onComplete();
          return 0;
        }
        return prev + 1;
      });
    }, intervalMs);

    return () => clearInterval(timer);
  }, [playing, speed, totalFrames, isSign, onComplete]);

  // Draw landmarks onto HTML5 Canvas
  useEffect(() => {
    if (!isSign || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    const { width, height } = canvas;

    ctx.clearRect(0, 0, width, height);

    // Compute bounding box across all frames for steady auto-centering
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const f of item.landmarks) {
      for (let i = 0; i < 75; i++) {
        const x = f[i * 3];
        const y = f[i * 3 + 1];
        if (Math.abs(x) > 1e-4 || Math.abs(y) > 1e-4) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    const spanX = Math.max(maxX - minX, 0.5);
    const spanY = Math.max(maxY - minY, 0.5);
    const padding = 48;
    const scale = Math.min((width - padding * 2) / spanX, (height - padding * 2) / spanY);
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;

    const toScreen = (pt) => ({
      x: width / 2 + (pt.x - cx) * scale,
      y: height / 2 + (pt.y - cy) * scale,
    });

    const frame = item.landmarks[frameIdx] || item.landmarks[0];
    const pose = extractPoints(frame, 0, 33);
    const leftHand = extractPoints(frame, 99, 21);
    const rightHand = extractPoints(frame, 162, 21);

    const drawLines = (pts, connections, color, lineWidth) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.lineCap = "round";
      for (const [a, b] of connections) {
        if (pts[a]?.valid && pts[b]?.valid) {
          const p1 = toScreen(pts[a]);
          const p2 = toScreen(pts[b]);
          ctx.beginPath();
          ctx.moveTo(p1.x, p1.y);
          ctx.lineTo(p2.x, p2.y);
          ctx.stroke();
        }
      }
    };

    const drawJoints = (pts, indices, color, radius) => {
      ctx.fillStyle = color;
      for (const i of indices) {
        if (pts[i]?.valid) {
          const p = toScreen(pts[i]);
          ctx.beginPath();
          ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    };

    // Head circle from nose landmark (index 0)
    if (pose[0]?.valid) {
      const head = toScreen(pose[0]);
      ctx.strokeStyle = "#0F766E";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(head.x, head.y, 24, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Upper body skeleton
    drawLines(pose, POSE_CONNECTIONS, "#0D9488", 3);
    drawJoints(pose, [11, 12, 13, 14, 15, 16], "#0F766E", 4);

    // Left Hand (Teal) & Right Hand (Amber)
    drawLines(leftHand, HAND_CONNECTIONS, "#0D9488", 2.2);
    drawJoints(leftHand, [...Array(21).keys()], "#14B8A6", 2.5);

    drawLines(rightHand, HAND_CONNECTIONS, "#D97706", 2.2);
    drawJoints(rightHand, [...Array(21).keys()], "#F59E0B", 2.5);
  }, [item, frameIdx, isSign]);

  if (!item) {
    return (
      <div className="h-[340px] rounded-2xl border border-dashed border-slate-300 bg-slate-50/70 flex items-center justify-center text-sm text-slate-400">
        Enter a sentence or upload audio to preview ISL signs
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-3">
      <div className="relative h-[340px] rounded-2xl border border-teal-100 bg-gradient-to-b from-teal-50/50 to-white flex items-center justify-center overflow-hidden">
        {/* Top-left Status Pill */}
        <div className="absolute top-3 left-3 px-3 py-1 rounded-full bg-white/90 border border-slate-200 text-xs font-medium text-slate-700 shadow-xs">
          {isSign
            ? `Sign: "${item.gloss}" · Frame ${frameIdx + 1}/${totalFrames}`
            : `Fingerspell: "${item.word.toUpperCase()}"`}
        </div>

        {isSign ? (
          <canvas ref={canvasRef} width={520} height={340} className="w-full h-full object-contain" />
        ) : (
          <div className="flex flex-col items-center gap-3">
            <div className="w-24 h-24 rounded-2xl bg-amber-50 border-2 border-amber-300 flex items-center justify-center text-5xl font-bold text-amber-700 shadow-xs">
              {item.letters[frameIdx]?.toUpperCase()}
            </div>
            <div className="flex gap-1.5">
              {item.letters.map((ch, idx) => (
                <span
                  key={idx}
                  className={`px-2 py-0.5 rounded text-xs font-semibold ${
                    idx === frameIdx
                      ? "bg-amber-500 text-white"
                      : "bg-slate-100 text-slate-500"
                  }`}
                >
                  {ch.toUpperCase()}
                </span>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Playback Controls */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <button
            onClick={() => setPlaying((p) => !p)}
            className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-teal-600 text-white text-xs font-medium hover:bg-teal-700 transition cursor-pointer"
          >
            {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {playing ? "Pause" : "Play"}
          </button>
          <button
            onClick={() => { setFrameIdx(0); setPlaying(true); }}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white border border-slate-200 text-slate-700 text-xs font-medium hover:bg-slate-50 transition cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Restart
          </button>
        </div>

        {/* Speed Selector */}
        <div className="flex items-center gap-1 bg-slate-100 p-1 rounded-xl">
          {[0.5, 1, 1.5].map((s) => (
            <button
              key={s}
              onClick={() => setSpeed(s)}
              className={`px-2.5 py-1 rounded-lg text-xs font-medium transition cursor-pointer ${
                speed === s ? "bg-white text-teal-700 shadow-xs" : "text-slate-500 hover:text-slate-800"
              }`}
            >
              {s}x
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
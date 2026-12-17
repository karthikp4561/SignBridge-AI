import { useEffect, useRef, useState } from "react";
import { FilesetResolver, HandLandmarker, PoseLandmarker } from "@mediapipe/tasks-vision";

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const UPPER_BODY_CONNECTIONS = [
  [11, 12], // Shoulders
  [11, 13], [13, 15], // Left arm
  [12, 14], [14, 16], // Right arm
];

const UPPER_BODY_POINTS = [0, 11, 12, 13, 14, 15, 16];
const STATE_HOLD_MS = 250; // Prevent rapid badge flicker on transient 1-frame drops

let cachedLandmarkersPromise = null;

async function getLandmarkers() {
  if (!cachedLandmarkersPromise) {
    cachedLandmarkersPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
      );

      const createWithDelegate = async (delegate) => {
        const [hand, pose] = await Promise.all([
          HandLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath:
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
              delegate,
            },
            runningMode: "VIDEO",
            numHands: 2,
            minHandDetectionConfidence: 0.45,
            minHandPresenceConfidence: 0.45,
            minTrackingConfidence: 0.45,
          }),
          PoseLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath:
                "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
              delegate,
            },
            runningMode: "VIDEO",
            numPoses: 1,
            minPoseDetectionConfidence: 0.45,
            minPosePresenceConfidence: 0.45,
            minTrackingConfidence: 0.45,
          }),
        ]);
        return { hand, pose };
      };

      try {
        return await createWithDelegate("GPU");
      } catch {
        return await createWithDelegate("CPU");
      }
    })().catch((err) => {
      cachedLandmarkersPromise = null;
      throw err;
    });
  }
  return cachedLandmarkersPromise;
}

function drawCornerBrackets(ctx, x, y, w, h, color, len = 24) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 5;
  ctx.lineCap = "round";
  ctx.shadowColor = color;
  ctx.shadowBlur = 10;

  // Top-left
  ctx.beginPath();
  ctx.moveTo(x, y + len);
  ctx.lineTo(x, y);
  ctx.lineTo(x + len, y);
  ctx.stroke();

  // Top-right
  ctx.beginPath();
  ctx.moveTo(x + w - len, y);
  ctx.lineTo(x + w, y);
  ctx.lineTo(x + w, y + len);
  ctx.stroke();

  // Bottom-left
  ctx.beginPath();
  ctx.moveTo(x, y + h - len);
  ctx.lineTo(x, y + h);
  ctx.lineTo(x + len, y + h);
  ctx.stroke();

  // Bottom-right
  ctx.beginPath();
  ctx.moveTo(x + w - len, y + h);
  ctx.lineTo(x + w, y + h);
  ctx.lineTo(x + w, y + h - len);
  ctx.stroke();

  ctx.restore();
}

export default function WebcamOverlay({
  videoRef,
  cameraOn,
  enabled = true,
  statusPosition = "top",
}) {
  const canvasRef = useRef(null);
  const [framing, setFraming] = useState({
    state: "searching", // "optimal" | "low" | "no_hands" | "searching" | "guide_only"
    label: "Align shoulders & hands inside frame",
  });

  useEffect(() => {
    if (!cameraOn || !enabled) return;

    let cancelled = false;
    let rafId = null;
    let landmarkers = null;
    let lastInferMs = 0;
    let lastVideoTimestamp = -1;

    // Persist latest landmarks across animation frames so skipped inference ticks don't flicker
    let latestPoseLandmarks = null;
    let latestHandLandmarks = [];

    // Debounce state transitions so transient 1-frame drops don't flicker the badge
    let committedState = "";
    let candidateState = "";
    let candidateSince = 0;

    const updateFramingState = (nextState, nextLabel, now) => {
      if (nextState === committedState) {
        candidateState = nextState;
        candidateSince = now;
        return;
      }

      if (!committedState) {
        committedState = nextState;
        candidateState = nextState;
        candidateSince = now;
        setFraming({ state: nextState, label: nextLabel });
        return;
      }

      if (candidateState !== nextState) {
        candidateState = nextState;
        candidateSince = now;
        return;
      }

      if (now - candidateSince >= STATE_HOLD_MS) {
        committedState = nextState;
        setFraming({ state: nextState, label: nextLabel });
      }
    };

    getLandmarkers()
      .then((loaded) => {
        if (!cancelled) landmarkers = loaded;
      })
      .catch(() => {
        if (!cancelled) {
          setFraming({ state: "guide_only", label: "Capture zone active" });
        }
      });

    const renderLoop = (now) => {
      if (cancelled) return;

      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (video && canvas && video.readyState >= 2 && video.videoWidth > 0) {
        const cw = canvas.clientWidth;
        const ch = canvas.clientHeight;
        if (cw > 0 && ch > 0) {
          if (canvas.width !== cw || canvas.height !== ch) {
            canvas.width = cw;
            canvas.height = ch;
          }

          const ctx = canvas.getContext("2d");
          ctx.clearRect(0, 0, cw, ch);

          // Match CSS `object-cover scale-x-[-1]` projection
          const vw = video.videoWidth;
          const vh = video.videoHeight;
          const coverScale = Math.max(cw / vw, ch / vh);
          const offsetX = (cw - vw * coverScale) / 2;
          const offsetY = (ch - vh * coverScale) / 2;

          const toCanvasPoint = (lm) => ({
            x: cw - (offsetX + lm.x * vw * coverScale),
            y: offsetY + lm.y * vh * coverScale,
          });

          // Active signing box bounds
          const zoneX = cw * 0.12;
          const zoneY = ch * 0.08;
          const zoneW = cw * 0.76;
          const zoneH = ch * 0.76;
          const deskCutoffY = zoneY + zoneH;

          if (landmarkers && now - lastInferMs >= 35) {
            lastInferMs = now;
            const ts = Math.max(now, lastVideoTimestamp + 1);
            lastVideoTimestamp = ts;

            try {
              const poseRes = landmarkers.pose.detectForVideo(video, ts);
              const handRes = landmarkers.hand.detectForVideo(video, ts);
              latestPoseLandmarks = poseRes?.landmarks?.[0] || null;
              latestHandLandmarks = handRes?.landmarks || [];
            } catch {
              // Keep previous landmarks on transient frame errors
            }
          }

          // Evaluate framing quality using persisted landmarks
          let currentState = landmarkers ? "searching" : "guide_only";
          let currentLabel = landmarkers
            ? "Align shoulders inside frame"
            : "Keep hands inside capture zone";

          if (latestPoseLandmarks || latestHandLandmarks.length > 0) {
            const allHandPts = latestHandLandmarks.flatMap((hand) =>
              hand.map(toCanvasPoint)
            );
            const hasHands = allHandPts.length > 0;
            const handsTooLow = allHandPts.some((pt) => pt.y > deskCutoffY + 6);
            const handsOutSide = allHandPts.some(
              (pt) => pt.x < cw * 0.04 || pt.x > cw * 0.96
            );

            let shouldersCentered = true;
            if (latestPoseLandmarks?.[11] && latestPoseLandmarks?.[12]) {
              const lSh = toCanvasPoint(latestPoseLandmarks[11]);
              const rSh = toCanvasPoint(latestPoseLandmarks[12]);
              const midX = (lSh.x + rSh.x) / 2;
              shouldersCentered = midX > cw * 0.22 && midX < cw * 0.78;
            }

            if (hasHands && !handsTooLow && !handsOutSide && shouldersCentered) {
              currentState = "optimal";
              currentLabel = "Framing optimal";
            } else if (handsTooLow) {
              currentState = "low";
              currentLabel = "Raise hands above desk edge";
            } else if (handsOutSide || !shouldersCentered) {
              currentState = "low";
              currentLabel = "Center shoulders & hands in box";
            } else {
              currentState = "no_hands";
              currentLabel = "Hands ready — raise into zone";
            }
          }

          updateFramingState(currentState, currentLabel, now);

          const isOptimal = currentState === "optimal";
       const isWarning = currentState === "low";

       // High-contrast colors visible against bright indoor lighting
       const frameColor = isOptimal
         ? "rgba(0, 255, 102, 1)" // Bright green
         : isWarning
           ? "rgba(255, 45, 45, 1)" // Bright red
           : "rgba(255, 255, 255, 0.85)";

       const borderColor = isOptimal
         ? "rgba(34, 255, 119, 0.9)"
         : isWarning
           ? "rgba(255, 59, 59, 0.92)"
           : "rgba(255, 255, 255, 0.55)";

       // Draw capture zone dashed border
       ctx.save();
       ctx.strokeStyle = borderColor;
       ctx.lineWidth = 2.5;
       ctx.setLineDash([8, 6]);
       if (isOptimal || isWarning) {
         ctx.shadowColor = frameColor;
         ctx.shadowBlur = 6;
       }
       ctx.strokeRect(zoneX, zoneY, zoneW, zoneH);
       ctx.restore();

       // Draw bold glowing corner brackets
       drawCornerBrackets(ctx, zoneX, zoneY, zoneW, zoneH, frameColor, 26);

       // Draw bright red desk-edge warning line when hands dip low
       if (isWarning) {
         ctx.save();
         ctx.strokeStyle = "rgba(255, 45, 45, 1)";
         ctx.lineWidth = 3;
         ctx.setLineDash([10, 6]);
         ctx.shadowColor = "rgba(255, 45, 45, 0.85)";
         ctx.shadowBlur = 8;
         ctx.beginPath();
         ctx.moveTo(zoneX, deskCutoffY);
         ctx.lineTo(zoneX + zoneW, deskCutoffY);
         ctx.stroke();
         ctx.restore();
       }

          // Draw upper-body skeleton lines & joints
          if (latestPoseLandmarks) {
            ctx.save();
            ctx.strokeStyle = "rgba(45, 212, 191, 0.7)";
            ctx.lineWidth = 2.5;
            UPPER_BODY_CONNECTIONS.forEach(([a, b]) => {
              const lmA = latestPoseLandmarks[a];
              const lmB = latestPoseLandmarks[b];
              if (!lmA || !lmB) return;
              if ((lmA.visibility ?? 1) < 0.4 || (lmB.visibility ?? 1) < 0.4) return;
              const pA = toCanvasPoint(lmA);
              const pB = toCanvasPoint(lmB);
              ctx.beginPath();
              ctx.moveTo(pA.x, pA.y);
              ctx.lineTo(pB.x, pB.y);
              ctx.stroke();
            });

            UPPER_BODY_POINTS.forEach((idx) => {
              const lm = latestPoseLandmarks[idx];
              if (!lm || (lm.visibility ?? 1) < 0.4) return;
              const pt = toCanvasPoint(lm);
              ctx.fillStyle = idx === 0 ? "#38BDF8" : "#14B8A6";
              ctx.beginPath();
              ctx.arc(pt.x, pt.y, idx === 0 ? 4.5 : 4, 0, Math.PI * 2);
              ctx.fill();
            });
            ctx.restore();
          }

          // Draw 21-landmark hand skeletons
          latestHandLandmarks.forEach((hand, hIdx) => {
            const pts = hand.map(toCanvasPoint);
            const strokeColor = hIdx === 0 ? "#34D399" : "#60A5FA";

            ctx.save();
            ctx.strokeStyle = strokeColor;
            ctx.lineWidth = 2;
            HAND_CONNECTIONS.forEach(([a, b]) => {
              ctx.beginPath();
              ctx.moveTo(pts[a].x, pts[a].y);
              ctx.lineTo(pts[b].x, pts[b].y);
              ctx.stroke();
            });

            pts.forEach((pt, idx) => {
              ctx.fillStyle = idx === 0 ? "#FBBF24" : "#FFFFFF";
              ctx.beginPath();
              ctx.arc(pt.x, pt.y, idx === 0 ? 4 : 2.6, 0, Math.PI * 2);
              ctx.fill();
            });
            ctx.restore();
          });
        }
      }

      rafId = requestAnimationFrame(renderLoop);
    };

    rafId = requestAnimationFrame(renderLoop);
    return () => {
      cancelled = true;
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, [cameraOn, enabled, videoRef]);

  if (!cameraOn || !enabled) return null;

  const badgeTone =
    framing.state === "optimal"
      ? "bg-emerald-950/85 border-emerald-400/50 text-emerald-200"
      : framing.state === "low"
        ? "bg-amber-950/90 border-amber-400/60 text-amber-200"
        : "bg-slate-950/80 border-white/15 text-slate-200";

  const dotTone =
    framing.state === "optimal"
      ? "bg-emerald-400"
      : framing.state === "low"
        ? "bg-amber-400 animate-ping"
        : "bg-teal-400";

  return (
    <>
      <canvas
        ref={canvasRef}
        className="absolute inset-0 w-full h-full pointer-events-none"
      />
      <div
        className={`absolute ${
          statusPosition === "bottom" ? "bottom-3" : "top-3"
        } left-3 pointer-events-none`}
      >
        <span
          className={`inline-flex items-center gap-2 px-3 py-1 rounded-xl backdrop-blur-xs border text-[11px] font-semibold ${badgeTone}`}
        >
          <span className={`w-2 h-2 rounded-full ${dotTone}`} />
          {framing.label}
        </span>
      </div>
    </>
  );
}
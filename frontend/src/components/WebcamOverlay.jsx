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

function isNonZeroPoint(pt, eps = 1e-5) {
  if (!pt) return false;
  return Math.abs(pt.x) > eps || Math.abs(pt.y) > eps || Math.abs(pt.z) > eps;
}

function readPosePoint(frame, idx) {
  const base = idx * 3;
  if (!frame || base + 2 >= frame.length) return null;
  return { x: frame[base], y: frame[base + 1], z: frame[base + 2] };
}

function readHandPoints(frame, offset) {
  if (!frame || offset + 62 >= frame.length) return null;
  const pts = [];
  let nonZeroCount = 0;
  for (let i = 0; i < 21; i++) {
    const base = offset + i * 3;
    const pt = { x: frame[base], y: frame[base + 1], z: frame[base + 2] };
    if (isNonZeroPoint(pt, 1e-4)) nonZeroCount++;
    pts.push(pt);
  }
  return nonZeroCount >= 2 ? pts : null;
}

function drawRoundRect(ctx, x, y, w, h, r) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.lineTo(x + w - radius, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
  ctx.lineTo(x + w, y + h - radius);
  ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
  ctx.lineTo(x + radius, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
  ctx.lineTo(x, y + radius);
  ctx.quadraticCurveTo(x, y, x + radius, y);
  ctx.closePath();
}

function drawGhostBadge(ctx, cw, text) {
  ctx.save();
  ctx.font = "600 11px ui-sans-serif, system-ui, sans-serif";
  const textW = ctx.measureText(text).width;
  const padX = 10;
  const dotSpace = 12;
  const boxW = textW + padX * 2 + dotSpace;
  const boxH = 24;
  const x = cw - boxW - 12;
  const y = 12;

  ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
  ctx.strokeStyle = "rgba(192, 132, 252, 0.65)";
  ctx.lineWidth = 1;
  drawRoundRect(ctx, x, y, boxW, boxH, 10);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#E879F9";
  ctx.beginPath();
  ctx.arc(x + padX + 3, y + boxH / 2, 3.5, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#F3E8FF";
  ctx.textBaseline = "middle";
  ctx.fillText(text, x + padX + dotSpace, y + boxH / 2 + 0.5);
  ctx.restore();
}

function drawGhostSkeleton(ctx, frame, cw, ch, livePose, toCanvasPoint, anchorState, cfg) {
  if (!Array.isArray(frame) || frame.length < 99) return;

  const refNose = readPosePoint(frame, 0);
  const refLSh = readPosePoint(frame, 11);
  const refRSh = readPosePoint(frame, 12);

  const refShoulderDx = refLSh && refRSh ? refRSh.x - refLSh.x : 0;
  const refShoulderDy = refLSh && refRSh ? refRSh.y - refLSh.y : 0;
  const refShoulderW = Math.hypot(refShoulderDx, refShoulderDy);
  const hasValidPose = refShoulderW > 1e-4;

  // Target anchor on canvas (follows live shoulders smoothly when available)
  let targetMidX = cw * 0.5;
  let targetMidY = ch * 0.40;
  let targetW = cw * 0.34;

  if (
    livePose?.[11] &&
    livePose?.[12] &&
    (livePose[11].visibility ?? 1) >= 0.4 &&
    (livePose[12].visibility ?? 1) >= 0.4
  ) {
    const liveL = toCanvasPoint(livePose[11]);
    const liveR = toCanvasPoint(livePose[12]);
    const rawW = Math.hypot(liveR.x - liveL.x, liveR.y - liveL.y);
    targetMidX = (liveL.x + liveR.x) / 2;
    targetMidY = (liveL.y + liveR.y) / 2;
    targetW = Math.max(cw * 0.18, Math.min(cw * 0.58, rawW));
  }

  if (!anchorState.initialized) {
    anchorState.midX = targetMidX;
    anchorState.midY = targetMidY;
    anchorState.w = targetW;
    anchorState.initialized = true;
  } else {
    const lerp = 0.2;
    anchorState.midX += (targetMidX - anchorState.midX) * lerp;
    anchorState.midY += (targetMidY - anchorState.midY) * lerp;
    anchorState.w += (targetW - anchorState.w) * lerp;
  }

  const refMidX = hasValidPose ? (refLSh.x + refRSh.x) / 2 : 0.5;
  const refMidY = hasValidPose ? (refLSh.y + refRSh.y) / 2 : 0.45;
  const scale = hasValidPose ? anchorState.w / refShoulderW : cw * 0.8;

  // Mirror raw MediaPipe x coordinates so left/right match the mirrored webcam view
  const xSign = hasValidPose ? (refShoulderDx < 0 ? -1 : 1) : -1;
  // Keep normal image Y-down unless nose is below shoulders (Y-up math space)
  const ySign = hasValidPose && refNose && refNose.y > refMidY + 1e-3 ? -1 : 1;

  const mapRefPoint = (pt) => ({
    x: anchorState.midX + (pt.x - refMidX) * xSign * scale,
    y: anchorState.midY + (pt.y - refMidY) * ySign * scale,
  });

  const baseAlpha = Math.max(0.15, Math.min(0.95, cfg.opacity ?? 0.6));
  const focus = cfg.focusPart || "full";
  const postureAlpha = focus === "leftHand" || focus === "rightHand" ? baseAlpha * 0.28 : baseAlpha;
  const leftAlpha = focus === "rightHand" || focus === "posture" ? baseAlpha * 0.22 : baseAlpha;
  const rightAlpha = focus === "leftHand" || focus === "posture" ? baseAlpha * 0.22 : baseAlpha;

  // 1. Ghost Upper-Body Posture & Arms (dashed violet with dark halo for bright rooms)
  if (hasValidPose) {
    ctx.save();
    ctx.lineCap = "round";
    ctx.setLineDash([7, 5]);

    const drawSegments = (stroke, width) => {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = width;
      UPPER_BODY_CONNECTIONS.forEach(([a, b]) => {
        const pA = readPosePoint(frame, a);
        const pB = readPosePoint(frame, b);
        if (!isNonZeroPoint(pA) || !isNonZeroPoint(pB)) return;
        const cA = mapRefPoint(pA);
        const cB = mapRefPoint(pB);
        ctx.beginPath();
        ctx.moveTo(cA.x, cA.y);
        ctx.lineTo(cB.x, cB.y);
        ctx.stroke();
      });
    };

    drawSegments(`rgba(15, 23, 42, ${postureAlpha * 0.45})`, 5.5);
    drawSegments(`rgba(168, 85, 247, ${postureAlpha})`, 3);

    ctx.setLineDash([]);
    UPPER_BODY_POINTS.forEach((idx) => {
      const p = readPosePoint(frame, idx);
      if (!isNonZeroPoint(p)) return;
      const c = mapRefPoint(p);
      ctx.fillStyle = `rgba(255, 255, 255, ${postureAlpha * 0.7})`;
      ctx.strokeStyle = `rgba(147, 51, 234, ${postureAlpha})`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(c.x, c.y, idx === 0 ? 5.5 : 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
    ctx.restore();
  }

  // 2. Ghost Hands (Left: 99..161 -> pose wrist 15; Right: 162..224 -> pose wrist 16)
  const renderGhostHand = (offset, poseWristIdx, rgb, alpha) => {
    const pts = readHandPoints(frame, offset);
    if (!pts) return;

    const isRelative = Math.abs(pts[0].x) < 1e-4 && Math.abs(pts[0].y) < 1e-4;
    let canvasPts = null;

    if (isRelative) {
      const poseWrist = readPosePoint(frame, poseWristIdx);
      if (!hasValidPose || !isNonZeroPoint(poseWrist)) return;

      const wristCanvas = mapRefPoint(poseWrist);
      const refHandLen = Math.hypot(pts[9].x - pts[0].x, pts[9].y - pts[0].y);
      const projectedLen = refHandLen * scale;
      const hScale =
        projectedLen >= anchorState.w * 0.14 && projectedLen <= anchorState.w * 0.65
          ? scale
          : refHandLen > 1e-4
            ? (anchorState.w * 0.34) / refHandLen
            : scale;

      canvasPts = pts.map((pt) => ({
        x: wristCanvas.x + pt.x * xSign * hScale,
        y: wristCanvas.y + pt.y * ySign * hScale,
      }));
    } else {
      canvasPts = pts.map(mapRefPoint);
    }

    ctx.save();
    ctx.lineCap = "round";

    // Subtle dark halo underneath for contrast over bright clothing/walls
    ctx.strokeStyle = `rgba(15, 23, 42, ${alpha * 0.45})`;
    ctx.lineWidth = 4.2;
    HAND_CONNECTIONS.forEach(([a, b]) => {
      ctx.beginPath();
      ctx.moveTo(canvasPts[a].x, canvasPts[a].y);
      ctx.lineTo(canvasPts[b].x, canvasPts[b].y);
      ctx.stroke();
    });

    ctx.strokeStyle = `rgba(${rgb}, ${alpha})`;
    ctx.lineWidth = 2.2;
    HAND_CONNECTIONS.forEach(([a, b]) => {
      ctx.beginPath();
      ctx.moveTo(canvasPts[a].x, canvasPts[a].y);
      ctx.lineTo(canvasPts[b].x, canvasPts[b].y);
      ctx.stroke();
    });

    canvasPts.forEach((pt, idx) => {
      ctx.fillStyle = `rgba(255, 255, 255, ${alpha * 0.75})`;
      ctx.strokeStyle = `rgba(${rgb}, ${alpha})`;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, idx === 0 ? 4.2 : 2.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
    ctx.restore();
  };

  // Left hand: Fuchsia (#E879F9), Right hand: Indigo-Violet (#818CF8)
  renderGhostHand(99, 15, "232, 121, 249", leftAlpha);
  renderGhostHand(162, 16, "129, 140, 248", rightAlpha);
}

export default function WebcamOverlay({
  videoRef,
  cameraOn,
  enabled = true,
  showFraming = true,
  statusPosition = "top",
  ghostFrames = [],
  showGhost = false,
  ghostOpacity = 0.6,
  ghostPlaying = true,
  ghostSpeed = 1,
  ghostFocusPart = "full",
  ghostResetToken = 0,
}) {
  const canvasRef = useRef(null);
  const [framing, setFraming] = useState({
    state: "searching", // "optimal" | "low" | "no_hands" | "searching" | "guide_only"
    label: "Align shoulders & hands inside frame",
  });

  // Store dynamic overlay/ghost settings in a ref so sliders or toggles never restart MediaPipe
  const configRef = useRef({
    showFraming,
    showGhost,
    frames: ghostFrames,
    opacity: ghostOpacity,
    playing: ghostPlaying,
    speed: ghostSpeed,
    focusPart: ghostFocusPart,
    resetToken: ghostResetToken,
  });

  useEffect(() => {
    configRef.current = {
      showFraming,
      showGhost,
      frames: ghostFrames,
      opacity: ghostOpacity,
      playing: ghostPlaying,
      speed: ghostSpeed,
      focusPart: ghostFocusPart,
      resetToken: ghostResetToken,
    };
  }, [
    showFraming,
    showGhost,
    ghostFrames,
    ghostOpacity,
    ghostPlaying,
    ghostSpeed,
    ghostFocusPart,
    ghostResetToken,
  ]);

  useEffect(() => {
    if (!cameraOn || !enabled) return;

    let cancelled = false;
    let rafId = null;
    let landmarkers = null;
    let lastInferMs = 0;
    let lastVideoTimestamp = -1;
    let lastRenderMs = 0;

    // Ghost playback state
    let ghostFrameFloat = 0;
    let lastResetToken = configRef.current.resetToken;
    const ghostAnchor = { initialized: false, midX: 0, midY: 0, w: 0 };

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

      const dtSec = lastRenderMs > 0 ? Math.min(0.1, (now - lastRenderMs) / 1000) : 0;
      lastRenderMs = now;

      const video = videoRef.current;
      const canvas = canvasRef.current;
      const cfg = configRef.current;

      if (video && canvas && video.readyState >= 2 && video.videoWidth > 0) {
        const cw = canvas.clientWidth;
        const ch = canvas.clientHeight;
        if (cw > 0 && ch > 0) {
          if (canvas.width !== cw || canvas.height !== ch) {
            canvas.width = cw;
            canvas.height = ch;
            ghostAnchor.initialized = false;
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
          if (cfg.showFraming) {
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
          }

          // 1. Draw Reference Ghost Skeleton behind the user's live skeleton
          const hasGhost =
            cfg.showGhost && Array.isArray(cfg.frames) && cfg.frames.length > 0;
          if (hasGhost) {
            if (cfg.resetToken !== lastResetToken) {
              ghostFrameFloat = 0;
              lastResetToken = cfg.resetToken;
            }

            const frameCount = cfg.frames.length;
            const effectiveFps = Math.max(8, Math.min(30, frameCount / 2.0));
            if (cfg.playing) {
              ghostFrameFloat =
                (ghostFrameFloat + dtSec * effectiveFps * (cfg.speed || 1)) % frameCount;
            } else if (ghostFrameFloat >= frameCount) {
              ghostFrameFloat = 0;
            }

            const ghostIdx = Math.floor(ghostFrameFloat) % frameCount;
            drawGhostSkeleton(
              ctx,
              cfg.frames[ghostIdx],
              cw,
              ch,
              latestPoseLandmarks,
              toCanvasPoint,
              ghostAnchor,
              cfg
            );
            drawGhostBadge(ctx, cw, `Ghost ${ghostIdx + 1}/${frameCount}`);
          }

          // 2. Draw live user upper-body skeleton lines & joints on top
          if (latestPoseLandmarks) {
            ctx.save();
            ctx.strokeStyle = "rgba(45, 212, 191, 0.85)";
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

          // 3. Draw live user 21-landmark hand skeletons on top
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
      ? "bg-green-950/90 border-green-400 text-green-100"
      : framing.state === "low"
        ? "bg-red-950/90 border-red-400 text-red-100"
        : "bg-slate-950/85 border-white/25 text-slate-100";

  const dotTone =
    framing.state === "optimal"
      ? "bg-green-400"
      : framing.state === "low"
        ? "bg-red-500 animate-ping"
        : "bg-teal-400";

  return (
    <>
      <canvas
        ref={canvasRef}
        className="absolute inset-0 w-full h-full pointer-events-none"
      />
      {showFraming && (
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
      )}
    </>
  );
}
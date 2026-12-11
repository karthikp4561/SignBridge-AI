import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { FBXLoader } from "three/examples/jsm/loaders/FBXLoader.js";
import { FolderOpen, RotateCcw } from "lucide-react";

const DEFAULT_UP = new THREE.Vector3(0, 1, 0);
const TARGET_PLAYBACK_FPS = 60;
const TWO_PI = Math.PI * 2;

const CAMERA_PRESETS = {
  front: { label: "Front", pos: [0, 0.42, 1.55], target: [0, 0.36, 0] },
  threeQuarter: { label: "3/4 View", pos: [0.85, 0.46, 1.35], target: [0, 0.36, 0] },
  profile: { label: "Profile", pos: [1.5, 0.42, 0.15], target: [0, 0.36, 0] },
};

const EXPRESSIONS = ["Neutral", "Question", "Affirming", "Emphatic"];

const FINGER_SPECS = [
  {
    name: "Thumb",
    isThumb: true,
    indices: [1, 2, 3, 4],
    segments: [
      ["HandThumb1", "ThumbProximal", "Thumb1"],
      ["HandThumb2", "ThumbIntermediate", "Thumb2"],
      ["HandThumb3", "ThumbDistal", "Thumb3"],
    ],
  },
  {
    name: "Index",
    isThumb: false,
    indices: [5, 6, 7, 8],
    segments: [
      ["HandIndex1", "IndexProximal", "Index1"],
      ["HandIndex2", "IndexIntermediate", "Index2"],
      ["HandIndex3", "IndexDistal", "Index3"],
    ],
  },
  {
    name: "Middle",
    isThumb: false,
    indices: [9, 10, 11, 12],
    segments: [
      ["HandMiddle1", "MiddleProximal", "Middle1"],
      ["HandMiddle2", "MiddleIntermediate", "Middle2"],
      ["HandMiddle3", "MiddleDistal", "Middle3"],
    ],
  },
  {
    name: "Ring",
    isThumb: false,
    indices: [13, 14, 15, 16],
    segments: [
      ["HandRing1", "RingProximal", "Ring1"],
      ["HandRing2", "RingIntermediate", "Ring2"],
      ["HandRing3", "RingDistal", "Ring3"],
    ],
  },
  {
    name: "Pinky",
    isThumb: false,
    indices: [17, 18, 19, 20],
    segments: [
      ["HandPinky1", "LittleProximal", "PinkyProximal", "Pinky1", "Little1"],
      ["HandPinky2", "LittleIntermediate", "PinkyIntermediate", "Pinky2", "Little2"],
      ["HandPinky3", "LittleDistal", "PinkyDistal", "Pinky3", "Little3"],
    ],
  },
];

const SCRATCH = {
  v0: new THREE.Vector3(),
  v1: new THREE.Vector3(),
  v2: new THREE.Vector3(),
  palmFwd: new THREE.Vector3(),
  palmAcross: new THREE.Vector3(),
  palmNorm: new THREE.Vector3(),
  thumbTargetDir: new THREE.Vector3(),
  localFwd: new THREE.Vector3(),
  localNorm: new THREE.Vector3(),
  swungNorm: new THREE.Vector3(),
  projRest: new THREE.Vector3(),
  projTarget: new THREE.Vector3(),
  crossVec: new THREE.Vector3(),
  parentQuat: new THREE.Quaternion(),
  swingQuat: new THREE.Quaternion(),
  twistQuat: new THREE.Quaternion(),
  targetQuat: new THREE.Quaternion(),
  curlQuat: new THREE.Quaternion(),
  splayQuat: new THREE.Quaternion(),
  euler: new THREE.Euler(),
};

function inferExpressionFromSign(label = "") {
  const s = label.toLowerCase().trim();
  if (["happy", "good", "beautiful", "yes", "alright", "hello", "thank you", "goodmorning"].includes(s)) {
    return "Affirming";
  }
  if (["sad", "bad", "ugly", "loud", "no", "sorry"].includes(s)) {
    return "Emphatic";
  }
  if (["who", "what", "where", "when", "why", "how"].includes(s)) {
    return "Question";
  }
  return "Neutral";
}

function isZeroTriple(arr, base) {
  return (
    Math.abs(arr[base]) < 1e-6 &&
    Math.abs(arr[base + 1]) < 1e-6 &&
    Math.abs(arr[base + 2]) < 1e-6
  );
}

// Check if a 21-landmark hand block has active finger coordinates (handles wrist-centered [0,0,0] hands)
function hasActiveHandBlock(flat, startJointIdx) {
  for (let j = 1; j < 21; j++) {
    if (!isZeroTriple(flat, (startJointIdx + j) * 3)) return true;
  }
  return false;
}

function isJointValidInFrame(frame, jointIdx) {
  if (!frame) return false;
  if (jointIdx < 33) return !isZeroTriple(frame, jointIdx * 3);
  if (jointIdx < 54) return hasActiveHandBlock(frame, 33);
  return hasActiveHandBlock(frame, 54);
}

// Fill brief MediaPipe hand tracking dropouts (up to 4 frames) and apply 3-tap temporal denoising
function cleanAndSmoothSequence(rawFrames) {
  if (!rawFrames || rawFrames.length === 0) return [];
  const n = rawFrames.length;
  const cleaned = rawFrames.map((f) => Float32Array.from(f));

  const fillHandDropouts = (startJointIdx) => {
    const valid = cleaned.map((f) => hasActiveHandBlock(f, startJointIdx));
    for (let i = 0; i < n; i++) {
      if (valid[i]) continue;
      let prev = i - 1;
      while (prev >= 0 && !valid[prev]) prev--;
      let next = i + 1;
      while (next < n && !valid[next]) next++;

      if (prev >= 0 && next < n && next - prev <= 5) {
        const alpha = (i - prev) / (next - prev);
        for (let j = 0; j < 21; j++) {
          const base = (startJointIdx + j) * 3;
          cleaned[i][base] = cleaned[prev][base] + (cleaned[next][base] - cleaned[prev][base]) * alpha;
          cleaned[i][base + 1] =
            cleaned[prev][base + 1] + (cleaned[next][base + 1] - cleaned[prev][base + 1]) * alpha;
          cleaned[i][base + 2] =
            cleaned[prev][base + 2] + (cleaned[next][base + 2] - cleaned[prev][base + 2]) * alpha;
        }
      }
    }
  };

  fillHandDropouts(33); // Left hand
  fillHandDropouts(54); // Right hand

  if (n < 3) return cleaned;

  const smoothed = cleaned.map((f) => Float32Array.from(f));
  for (let i = 1; i < n - 1; i++) {
    for (let j = 0; j < 75; j++) {
      if (!isJointValidInFrame(cleaned[i], j)) continue;
      if (isJointValidInFrame(cleaned[i - 1], j) && isJointValidInFrame(cleaned[i + 1], j)) {
        const base = j * 3;
        smoothed[i][base] =
          0.2 * cleaned[i - 1][base] + 0.6 * cleaned[i][base] + 0.2 * cleaned[i + 1][base];
        smoothed[i][base + 1] =
          0.2 * cleaned[i - 1][base + 1] +
          0.6 * cleaned[i][base + 1] +
          0.2 * cleaned[i + 1][base + 1];
        smoothed[i][base + 2] =
          0.2 * cleaned[i - 1][base + 2] +
          0.6 * cleaned[i][base + 2] +
          0.2 * cleaned[i + 1][base + 2];
      }
    }
  }
  return smoothed;
}

// Evaluate uniform Catmull-Rom cubic spline at t in [0, 1] across 4 control scalars
function catmullRomScalar(p0, p1, p2, p3, t) {
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    0.5 *
    (2 * p1 +
      (-p0 + p2) * t +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
  );
}

// Upsample sequence using C1-continuous Catmull-Rom splines (with linear fallback at boundaries/dropouts)
function sampleSplineFrame(frames, exactPos) {
  const n = frames.length;
  if (n === 1) return frames[0];

  const i1 = Math.min(Math.floor(exactPos), n - 1);
  const i2 = Math.min(i1 + 1, n - 1);
  const t = exactPos - i1;

  if (t <= 1e-4) return frames[i1];
  if (t >= 1 - 1e-4) return frames[i2];

  const i0 = Math.max(i1 - 1, 0);
  const i3 = Math.min(i2 + 1, n - 1);

  const f0 = frames[i0];
  const f1 = frames[i1];
  const f2 = frames[i2];
  const f3 = frames[i3];

  const out = new Float32Array(225);

  for (let j = 0; j < 75; j++) {
    const base = j * 3;
    const v1 = isJointValidInFrame(f1, j);
    const v2 = isJointValidInFrame(f2, j);

    if (!v1 && !v2) {
      out[base] = 0;
      out[base + 1] = 0;
      out[base + 2] = 0;
    } else if (!v1) {
      out[base] = f2[base];
      out[base + 1] = f2[base + 1];
      out[base + 2] = f2[base + 2];
    } else if (!v2) {
      out[base] = f1[base];
      out[base + 1] = f1[base + 1];
      out[base + 2] = f1[base + 2];
    } else if (isJointValidInFrame(f0, j) && isJointValidInFrame(f3, j)) {
      out[base] = catmullRomScalar(f0[base], f1[base], f2[base], f3[base], t);
      out[base + 1] = catmullRomScalar(f0[base + 1], f1[base + 1], f2[base + 1], f3[base + 1], t);
      out[base + 2] = catmullRomScalar(f0[base + 2], f1[base + 2], f2[base + 2], f3[base + 2], t);
    } else {
      out[base] = f1[base] + (f2[base] - f1[base]) * t;
      out[base + 1] = f1[base + 1] + (f2[base + 1] - f1[base + 1]) * t;
      out[base + 2] = f1[base + 2] + (f2[base + 2] - f1[base + 2]) * t;
    }
  }
  return out;
}

function buildParsedFrame(flat) {
  if (!flat || flat.length < 225) return null;

  const pose = new Array(33);
  for (let i = 0; i < 33; i++) {
    const base = i * 3;
    pose[i] = isZeroTriple(flat, base)
      ? null
      : new THREE.Vector3(flat[base], -flat[base + 1], -flat[base + 2] * 0.85);
  }

  const parseHand = (startJointIdx) => {
    if (!hasActiveHandBlock(flat, startJointIdx)) return null;
    const pts = new Array(21);
    for (let i = 0; i < 21; i++) {
      const base = (startJointIdx + i) * 3;
      pts[i] = new THREE.Vector3(flat[base], -flat[base + 1], -flat[base + 2]);
    }
    return pts;
  };

  return {
    pose,
    leftHand: parseHand(33),
    rightHand: parseHand(54),
  };
}

function precompute60FpsFrames(rawFrames, targetCount = 60) {
  if (!rawFrames || rawFrames.length === 0) return [];
  const cleaned = cleanAndSmoothSequence(rawFrames);
  const srcLen = cleaned.length;
  const count = srcLen === 1 ? 1 : Math.max(targetCount, srcLen);
  const parsed = new Array(count);

  for (let k = 0; k < count; k++) {
    if (srcLen === 1) {
      parsed[k] = buildParsedFrame(cleaned[0]);
    } else {
      const exactPos = (k / (count - 1)) * (srcLen - 1);
      parsed[k] = buildParsedFrame(sampleSplineFrame(cleaned, exactPos));
    }
  }
  return parsed;
}

function normalizeBoneName(name) {
  return name
    .toLowerCase()
    .replace(/^mixamorig:?/i, "")
    .replace(/[^a-z0-9]/g, "")
    .replace(/0([1-9])/g, "$1");
}

function findBoneByAliases(boneList, aliases) {
  for (const alias of aliases) {
    const target = normalizeBoneName(alias);
    const exactEnd = boneList.find((b) => normalizeBoneName(b.name).endsWith(target));
    if (exactEnd) return exactEnd;
  }
  for (const alias of aliases) {
    const target = normalizeBoneName(alias);
    const partial = boneList.find((b) => normalizeBoneName(b.name).includes(target));
    if (partial) return partial;
  }
  return null;
}

function calibrateBoneAxis(bone, preferredChild = null, fallbackAxis = DEFAULT_UP) {
  if (!bone) return fallbackAxis.clone();
  const child =
    preferredChild ||
    bone.children.find((c) => c.isBone && c.position.lengthSq() > 1e-6);

  if (child && child.position.lengthSq() > 1e-6) {
    return child.position.clone().normalize();
  }
  return fallbackAxis.clone();
}

function worldDirToBoneLocal(bone, worldDir, outVec) {
  bone.getWorldQuaternion(SCRATCH.parentQuat);
  return outVec.copy(worldDir).normalize().applyQuaternion(SCRATCH.parentQuat.invert()).normalize();
}

function worldDirToParentLocal(bone, worldDir, outVec) {
  bone.parent.getWorldQuaternion(SCRATCH.parentQuat);
  return outVec.copy(worldDir).normalize().applyQuaternion(SCRATCH.parentQuat.invert()).normalize();
}

function aimArmBone(bone, restLocalDir, pA, pB, slerpAlpha = 0.85) {
  if (!bone || !bone.parent || !restLocalDir || !pA || !pB) return;
  SCRATCH.v0.subVectors(pB, pA);
  if (SCRATCH.v0.lengthSq() < 1e-6) return;

  worldDirToParentLocal(bone, SCRATCH.v0, SCRATCH.localFwd);
  SCRATCH.targetQuat.setFromUnitVectors(restLocalDir, SCRATCH.localFwd);
  bone.quaternion.slerp(SCRATCH.targetQuat, slerpAlpha);
  bone.updateMatrix();
  bone.updateMatrixWorld(false);
}

// Orient hand bone using 3-axis Swing + Twist so palm normal faces the exact ISL signing direction
function orientHandSwingTwist(handBone, handCalib, handPts, isLeft, slerpAlpha = 0.85) {
  if (!handBone || !handBone.parent || !handCalib) return;

  const wrist = handPts[0];
  const indexMcp = handPts[5];
  const middleMcp = handPts[9];
  const pinkyMcp = handPts[17];
  if (!wrist || !middleMcp) return;

  SCRATCH.palmFwd.subVectors(middleMcp, wrist);
  if (SCRATCH.palmFwd.lengthSq() < 1e-6) return;
  SCRATCH.palmFwd.normalize();

  let hasPalmNormal = false;
  if (indexMcp && pinkyMcp) {
    SCRATCH.palmAcross.subVectors(pinkyMcp, indexMcp);
    if (SCRATCH.palmAcross.lengthSq() > 1e-6) {
      SCRATCH.palmAcross.normalize();
      if (isLeft) {
        SCRATCH.palmNorm.crossVectors(SCRATCH.palmAcross, SCRATCH.palmFwd);
      } else {
        SCRATCH.palmNorm.crossVectors(SCRATCH.palmFwd, SCRATCH.palmAcross);
      }
      if (SCRATCH.palmNorm.lengthSq() > 1e-6) {
        SCRATCH.palmNorm.normalize();
        hasPalmNormal = true;
      }
    }
  }

  worldDirToParentLocal(handBone, SCRATCH.palmFwd, SCRATCH.localFwd);
  SCRATCH.swingQuat.setFromUnitVectors(handCalib.restFwdLocal, SCRATCH.localFwd);
  SCRATCH.targetQuat.copy(SCRATCH.swingQuat);

  if (hasPalmNormal && handCalib.restNormLocal) {
    worldDirToParentLocal(handBone, SCRATCH.palmNorm, SCRATCH.localNorm);
    SCRATCH.swungNorm.copy(handCalib.restNormLocal).applyQuaternion(SCRATCH.swingQuat);

    SCRATCH.projRest
      .copy(SCRATCH.swungNorm)
      .addScaledVector(SCRATCH.localFwd, -SCRATCH.swungNorm.dot(SCRATCH.localFwd));
    SCRATCH.projTarget
      .copy(SCRATCH.localNorm)
      .addScaledVector(SCRATCH.localFwd, -SCRATCH.localNorm.dot(SCRATCH.localFwd));

    if (SCRATCH.projRest.lengthSq() > 1e-5 && SCRATCH.projTarget.lengthSq() > 1e-5) {
      SCRATCH.projRest.normalize();
      SCRATCH.projTarget.normalize();
      const dot = THREE.MathUtils.clamp(SCRATCH.projRest.dot(SCRATCH.projTarget), -1, 1);
      SCRATCH.crossVec.crossVectors(SCRATCH.projRest, SCRATCH.projTarget);
      const sign = SCRATCH.crossVec.dot(SCRATCH.localFwd) >= 0 ? 1 : -1;
      const twistAngle = sign * Math.acos(dot);

      SCRATCH.twistQuat.setFromAxisAngle(SCRATCH.localFwd, twistAngle);
      SCRATCH.targetQuat.premultiply(SCRATCH.twistQuat);
    }
  }

  handBone.quaternion.slerp(SCRATCH.targetQuat, slerpAlpha);
  handBone.updateMatrix();
  handBone.updateMatrixWorld(false);
}

// Full 2-DOF Thumb Opposition: swings Thumb1 in the palmar/radial opposition cone + pronates toward palm
function orientThumbBase2Dof(
  thumbBone,
  thumbCalib,
  v0,
  v1,
  palmFwd,
  palmAcross,
  palmNorm,
  slerpAlpha = 0.85
) {
  if (!thumbBone || !thumbBone.parent || !thumbCalib) return false;

  // Blend CMC->MCP (v0) with MCP->IP (v1) to suppress basal webcam noise
  SCRATCH.thumbTargetDir.copy(v0).multiplyScalar(0.72).addScaledVector(v1, 0.28);
  if (SCRATCH.thumbTargetDir.lengthSq() < 1e-7) return false;
  SCRATCH.thumbTargetDir.normalize();

  // Project onto hand anatomical basis and clamp to human CMC workspace limits
  const cFwd = THREE.MathUtils.clamp(SCRATCH.thumbTargetDir.dot(palmFwd), -0.35, 0.96);
  const cAcross = THREE.MathUtils.clamp(SCRATCH.thumbTargetDir.dot(palmAcross), -0.92, 0.82);
  const cNorm = THREE.MathUtils.clamp(SCRATCH.thumbTargetDir.dot(palmNorm), -0.16, 0.94);

  SCRATCH.thumbTargetDir
    .set(0, 0, 0)
    .addScaledVector(palmFwd, cFwd)
    .addScaledVector(palmAcross, cAcross)
    .addScaledVector(palmNorm, cNorm);
  if (SCRATCH.thumbTargetDir.lengthSq() < 1e-7) return false;
  SCRATCH.thumbTargetDir.normalize();

  worldDirToParentLocal(thumbBone, SCRATCH.thumbTargetDir, SCRATCH.localFwd);
  SCRATCH.swingQuat.setFromUnitVectors(thumbCalib.restFwdLocal, SCRATCH.localFwd);
  SCRATCH.targetQuat.copy(SCRATCH.swingQuat);

  // Natural axial pronation as thumb sweeps across the palm (cAcross > 0)
  const pronationAngle = THREE.MathUtils.clamp((cAcross + 0.25) * 0.42, -0.15, 0.55);
  SCRATCH.twistQuat.setFromAxisAngle(SCRATCH.localFwd, pronationAngle);
  SCRATCH.targetQuat.premultiply(SCRATCH.twistQuat);

  thumbBone.quaternion.slerp(SCRATCH.targetQuat, slerpAlpha);
  thumbBone.updateMatrix();
  thumbBone.updateMatrixWorld(false);
  return true;
}

function wrapAngleRad(a) {
  while (a > Math.PI) a -= TWO_PI;
  while (a <= -Math.PI) a += TWO_PI;
  return a;
}

function sagittalAngle(vec, forwardAxis, curlNormalAxis) {
  return Math.atan2(vec.dot(curlNormalAxis), vec.dot(forwardAxis));
}

function updateFingerArticulation(fingerConfigs, thumbCalib, handPts, isLeft, slerpAlpha = 0.85) {
  const wrist = handPts[0];
  const indexMcp = handPts[5];
  const middleMcp = handPts[9];
  const pinkyMcp = handPts[17];
  if (!wrist || !middleMcp) return;

  SCRATCH.palmFwd.subVectors(middleMcp, wrist);
  if (SCRATCH.palmFwd.lengthSq() < 1e-6) return;
  SCRATCH.palmFwd.normalize();

  if (indexMcp && pinkyMcp) {
    SCRATCH.palmAcross.subVectors(pinkyMcp, indexMcp).normalize();
    if (isLeft) {
      SCRATCH.palmNorm.crossVectors(SCRATCH.palmAcross, SCRATCH.palmFwd).normalize();
    } else {
      SCRATCH.palmNorm.crossVectors(SCRATCH.palmFwd, SCRATCH.palmAcross).normalize();
    }
  } else {
    SCRATCH.palmNorm.set(0, 0, 1);
    SCRATCH.palmAcross.set(isLeft ? 1 : -1, 0, 0);
  }

  for (let fIdx = 0; fIdx < fingerConfigs.length; fIdx++) {
    const f = fingerConfigs[fIdx];
    const [b1, b2, b3] = f.bones;
    if (!b1 && !b2 && !b3) continue;

    const p0 = handPts[f.indices[0]];
    const p1 = handPts[f.indices[1]];
    const p2 = handPts[f.indices[2]];
    const p3 = handPts[f.indices[3]];
    if (!p0 || !p1 || !p2 || !p3) continue;

    SCRATCH.v0.subVectors(p1, p0);
    SCRATCH.v1.subVectors(p2, p1);
    SCRATCH.v2.subVectors(p3, p2);
    if (
      SCRATCH.v0.lengthSq() < 1e-8 ||
      SCRATCH.v1.lengthSq() < 1e-8 ||
      SCRATCH.v2.lengthSq() < 1e-8
    ) {
      continue;
    }
    SCRATCH.v0.normalize();
    SCRATCH.v1.normalize();
    SCRATCH.v2.normalize();

    if (f.isThumb) {
      // 1. Base CMC/MCP 2-DOF opposition
      const used2Dof = orientThumbBase2Dof(
        b1,
        thumbCalib,
        SCRATCH.v0,
        SCRATCH.v1,
        SCRATCH.palmFwd,
        SCRATCH.palmAcross,
        SCRATCH.palmNorm,
        slerpAlpha
      );

      // 2. MCP (b2) and IP (b3) hinge flexion with biomechanical coupling
      const rawCurl2 = Math.acos(THREE.MathUtils.clamp(SCRATCH.v0.dot(SCRATCH.v1), -1, 1));
      const rawCurl3 = Math.acos(THREE.MathUtils.clamp(SCRATCH.v1.dot(SCRATCH.v2), -1, 1));

      const curl2 = THREE.MathUtils.clamp(rawCurl2, 0.0, 1.35);
      const curl3 = THREE.MathUtils.clamp(0.5 * rawCurl3 + 0.5 * (0.75 * curl2), 0.0, 1.4);

      if (!used2Dof && b1) {
        const cal0 = f.calib[0];
        SCRATCH.curlQuat.setFromAxisAngle(cal0.curlAxis, curl2 * 0.65);
        SCRATCH.targetQuat.copy(cal0.restQuat).multiply(SCRATCH.curlQuat);
        b1.quaternion.slerp(SCRATCH.targetQuat, slerpAlpha);
      }
      if (b2) {
        const cal1 = f.calib[1];
        SCRATCH.curlQuat.setFromAxisAngle(cal1.curlAxis, curl2);
        SCRATCH.targetQuat.copy(cal1.restQuat).multiply(SCRATCH.curlQuat);
        b2.quaternion.slerp(SCRATCH.targetQuat, slerpAlpha);
      }
      if (b3) {
        const cal2 = f.calib[2];
        SCRATCH.curlQuat.setFromAxisAngle(cal2.curlAxis, curl3);
        SCRATCH.targetQuat.copy(cal2.restQuat).multiply(SCRATCH.curlQuat);
        b3.quaternion.slerp(SCRATCH.targetQuat, slerpAlpha);
      }
      continue;
    }

    // Fingers (Index, Middle, Ring, Pinky): MCP, PIP, and tendon-coupled DIP
    const a0 = sagittalAngle(SCRATCH.v0, SCRATCH.palmFwd, SCRATCH.palmNorm);
    const a1 = sagittalAngle(SCRATCH.v1, SCRATCH.palmFwd, SCRATCH.palmNorm);
    const a2 = sagittalAngle(SCRATCH.v2, SCRATCH.palmFwd, SCRATCH.palmNorm);

    const curl1 = THREE.MathUtils.clamp(a0, -0.18, 1.62);
    const curl2 = THREE.MathUtils.clamp(wrapAngleRad(a1 - a0), 0.0, 1.92);
    const rawCurl3 = THREE.MathUtils.clamp(wrapAngleRad(a2 - a1), 0.0, 1.45);
    // Biomechanical DIP-PIP tendon coupling (~0.67x PIP flexion blended with landmark angle)
    const curl3 = THREE.MathUtils.clamp(0.45 * rawCurl3 + 0.55 * (0.67 * curl2), 0.0, 1.45);

    // Calibrated lateral splay at MCP knuckle relative to skeleton's bind-pose finger spacing
    const spreadFactor = Math.max(0, 1 - curl1 / 1.05);
    const lateralDelta = SCRATCH.v0.dot(SCRATCH.palmAcross) - f.restLateralBias;
    const splay1 = THREE.MathUtils.clamp(lateralDelta * 0.85 * spreadFactor, -0.24, 0.24);

    const curls = [curl1, curl2, curl3];
    const bones = [b1, b2, b3];
    for (let idx = 0; idx < 3; idx++) {
      const bone = bones[idx];
      if (!bone) continue;
      const cal = f.calib[idx];
      SCRATCH.curlQuat.setFromAxisAngle(cal.curlAxis, curls[idx]);
      SCRATCH.targetQuat.copy(cal.restQuat);

      if (idx === 0 && Math.abs(splay1) > 1e-4 && cal.splayAxis) {
        SCRATCH.splayQuat.setFromAxisAngle(cal.splayAxis, splay1);
        SCRATCH.targetQuat.multiply(SCRATCH.splayQuat);
      }
      SCRATCH.targetQuat.multiply(SCRATCH.curlQuat);
      bone.quaternion.slerp(SCRATCH.targetQuat, slerpAlpha);
    }
  }
}

function relaxFingers(fingerConfigs, slerpAlpha = 0.25) {
  const naturalCurls = [0.22, 0.32, 0.21];
  for (let fIdx = 0; fIdx < fingerConfigs.length; fIdx++) {
    const f = fingerConfigs[fIdx];
    for (let idx = 0; idx < 3; idx++) {
      const bone = f.bones[idx];
      if (!bone) continue;
      const cal = f.calib[idx];
      if (f.isThumb && idx === 0) {
        bone.quaternion.slerp(cal.restQuat, slerpAlpha);
      } else {
        SCRATCH.curlQuat.setFromAxisAngle(cal.curlAxis, naturalCurls[idx]);
        SCRATCH.targetQuat.copy(cal.restQuat).multiply(SCRATCH.curlQuat);
        bone.quaternion.slerp(SCRATCH.targetQuat, slerpAlpha);
      }
    }
  }
}

export default function SignAvatar3D({
  frames = [],
  signLabel = "",
  isPlaying = true,
  speed = 1,
}) {
  const mountRef = useRef(null);
  const controlsRef = useRef(null);
  const cameraRef = useRef(null);
  const fileInputRef = useRef(null);
  const loadModelFnRef = useRef(null);
  const frameBadgeRef = useRef(null);
  const fpsBadgeRef = useRef(null);

  const [expression, setExpression] = useState("Neutral");
  const [manualExpr, setManualExpr] = useState(false);
  const [activePreset, setActivePreset] = useState("front");
  const [fingerBoneCount, setFingerBoneCount] = useState(0);
  const [avatarStatus, setAvatarStatus] = useState("checking");

  const stateRef = useRef({
    parsedFrames: [],
    isPlaying,
    speed,
    frameFloat: 0,
    expression: "Neutral",
  });

  useEffect(() => {
    const precomputed = precompute60FpsFrames(frames, TARGET_PLAYBACK_FPS);
    stateRef.current.parsedFrames = precomputed;
    stateRef.current.frameFloat = 0;

    if (frameBadgeRef.current) {
      if (precomputed.length > 0) {
        frameBadgeRef.current.style.display = "inline-block";
        frameBadgeRef.current.textContent = `Frame 1/${precomputed.length}`;
      } else {
        frameBadgeRef.current.style.display = "none";
      }
    }

    if (!manualExpr) {
      const inferred = inferExpressionFromSign(signLabel);
      setExpression(inferred);
      stateRef.current.expression = inferred;
    }
  }, [frames, signLabel, manualExpr]);

  useEffect(() => {
    stateRef.current.isPlaying = isPlaying;
  }, [isPlaying]);

  useEffect(() => {
    stateRef.current.speed = speed;
  }, [speed]);

  useEffect(() => {
    stateRef.current.expression = expression;
  }, [expression]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 560;
    const height = container.clientHeight || 400;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xf4f6f9);

    const camera = new THREE.PerspectiveCamera(34, width / height, 0.05, 30);
    camera.position.set(...CAMERA_PRESETS.front.pos);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(...CAMERA_PRESETS.front.target);
    controls.enableDamping = true;
    controls.minDistance = 0.7;
    controls.maxDistance = 3.5;
    controls.update();
    controlsRef.current = controls;

    const hemiLight = new THREE.HemisphereLight(0xffffff, 0xdbeafe, 1.35);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfffaf0, 1.45);
    keyLight.position.set(1.5, 2.4, 2.5);
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xe0f2fe, 0.75);
    fillLight.position.set(-2.0, 1.5, 1.8);
    scene.add(fillLight);

    const backGrid = new THREE.GridHelper(3.2, 16, 0xd1d5db, 0xe5e7eb);
    backGrid.rotation.x = Math.PI / 2;
    backGrid.position.set(0, 0.35, -0.55);
    scene.add(backGrid);

    let activeModel = null;
    let rigData = null;
    let morphMeshes = [];

    function extractAndCalibrateRig(root) {
      const bones = [];
      const meshesWithMorphs = [];

      root.traverse((obj) => {
        if (obj.isMesh) {
          obj.frustumCulled = false;
          const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
          mats.forEach((m) => {
            if (!m) return;
            if (m.map) m.map.colorSpace = THREE.SRGBColorSpace;
            m.needsUpdate = true;
          });

          if (obj.morphTargetDictionary && obj.morphTargetInfluences) {
            meshesWithMorphs.push(obj);
          }
        }
        if (obj.isBone) {
          bones.push(obj);
        }
      });

      const head = findBoneByAliases(bones, ["Head"]);
      const leftArm = findBoneByAliases(bones, ["LeftArm", "LeftUpperArm", "UpperArmL", "LUpperArm"]);
      const leftForeArm = findBoneByAliases(bones, ["LeftForeArm", "LeftLowerArm", "LowerArmL", "LForeArm"]);
      const leftHand = findBoneByAliases(bones, ["LeftHand", "HandL", "LHand"]);

      const rightArm = findBoneByAliases(bones, ["RightArm", "RightUpperArm", "UpperArmR", "RUpperArm"]);
      const rightForeArm = findBoneByAliases(bones, ["RightForeArm", "RightLowerArm", "LowerArmR", "RForeArm"]);
      const rightHand = findBoneByAliases(bones, ["RightHand", "HandR", "RHand"]);

      let matchedFingerCount = 0;

      const buildSideHandAndFingers = (handBone, sidePrefix, shortSide, isLeft) => {
        const fingers = FINGER_SPECS.map(({ name, isThumb, indices, segments }) => {
          const b1 = findBoneByAliases(
            bones,
            segments[0].flatMap((s) => [`${sidePrefix}${s}`, `${s}${shortSide}`, `${shortSide}${s}`])
          );
          const b2 = findBoneByAliases(
            bones,
            segments[1].flatMap((s) => [`${sidePrefix}${s}`, `${s}${shortSide}`, `${shortSide}${s}`])
          );
          const b3 = findBoneByAliases(
            bones,
            segments[2].flatMap((s) => [`${sidePrefix}${s}`, `${s}${shortSide}`, `${shortSide}${s}`])
          );

          [b1, b2, b3].forEach((b) => {
            if (b) matchedFingerCount++;
          });

          const fallbackBias =
            name === "Index" ? -0.12 : name === "Middle" ? 0.0 : name === "Ring" ? 0.1 : 0.2;

          return {
            name,
            isThumb,
            indices,
            bones: [b1, b2, b3],
            calib: [],
            restLateralBias: fallbackBias,
          };
        });

        const idx1 = fingers.find((f) => f.name === "Index")?.bones[0] || null;
        const mid1 = fingers.find((f) => f.name === "Middle")?.bones[0] || null;
        const pnk1 = fingers.find((f) => f.name === "Pinky")?.bones[0] || null;

        let handCalib = null;
        const restPalmNormWorld = new THREE.Vector3(0, -1, 0);
        const restPalmAcrossWorld = new THREE.Vector3(isLeft ? 1 : -1, 0, 0);

        if (handBone && handBone.parent) {
          const restFwdLocal = calibrateBoneAxis(handBone, mid1);
          let restNormLocal = null;

          if (idx1 && mid1 && pnk1) {
            const pHand = new THREE.Vector3();
            const pIdx = new THREE.Vector3();
            const pMid = new THREE.Vector3();
            const pPnk = new THREE.Vector3();
            handBone.getWorldPosition(pHand);
            idx1.getWorldPosition(pIdx);
            mid1.getWorldPosition(pMid);
            pnk1.getWorldPosition(pPnk);

            const fwdW = pMid.sub(pHand).normalize();
            const acrossW = pPnk.sub(pIdx).normalize();
            restPalmAcrossWorld.copy(acrossW);

            if (isLeft) {
              restPalmNormWorld.crossVectors(acrossW, fwdW).normalize();
            } else {
              restPalmNormWorld.crossVectors(fwdW, acrossW).normalize();
            }

            restNormLocal = worldDirToParentLocal(handBone, restPalmNormWorld, new THREE.Vector3());
          }

          handCalib = {
            restQuat: handBone.quaternion.clone(),
            restFwdLocal,
            restNormLocal,
          };
        }

        // Measure bind-pose thumb base calibration for 2-DOF opposition
        const thumbSpec = fingers.find((f) => f.isThumb);
        const thb1 = thumbSpec?.bones[0] || null;
        const thb2 = thumbSpec?.bones[1] || null;
        const thumbCalib =
          thb1 && thb1.parent
            ? {
                restQuat: thb1.quaternion.clone(),
                restFwdLocal: calibrateBoneAxis(thb1, thb2),
              }
            : null;

        fingers.forEach((f) => {
          const [b1, b2, b3] = f.bones;
          const axis1 = calibrateBoneAxis(b1, b2);
          const axis2 = calibrateBoneAxis(b2, b3, axis1);
          const axis3 = calibrateBoneAxis(b3, null, axis2);
          const limbAxes = [axis1, axis2, axis3];

          // Measure each finger's actual bind-pose lateral offset from the FBX skeleton
          if (!f.isThumb && b1 && b2) {
            const p1W = new THREE.Vector3();
            const p2W = new THREE.Vector3();
            b1.getWorldPosition(p1W);
            b2.getWorldPosition(p2W);
            const bindDirW = p2W.sub(p1W);
            if (bindDirW.lengthSq() > 1e-6) {
              f.restLateralBias = bindDirW.normalize().dot(restPalmAcrossWorld);
            }
          }

          const targetCurlDirWorld = f.isThumb
            ? restPalmNormWorld
                .clone()
                .multiplyScalar(0.55)
                .addScaledVector(restPalmAcrossWorld, 0.83)
                .normalize()
            : restPalmNormWorld;

          f.calib = [b1, b2, b3].map((bone, idx) => {
            if (!bone) return null;
            const localPalmNorm = worldDirToBoneLocal(bone, targetCurlDirWorld, new THREE.Vector3());
            const curlAxis = new THREE.Vector3()
              .crossVectors(limbAxes[idx], localPalmNorm)
              .normalize();
            if (curlAxis.lengthSq() < 1e-5) curlAxis.set(0, 0, 1);

            const splayAxis = new THREE.Vector3()
              .crossVectors(curlAxis, limbAxes[idx])
              .normalize();

            return {
              restQuat: bone.quaternion.clone(),
              curlAxis,
              splayAxis,
            };
          });
        });

        return { handCalib, thumbCalib, fingers };
      };

      const leftHandRig = buildSideHandAndFingers(leftHand, "Left", "L", true);
      const rightHandRig = buildSideHandAndFingers(rightHand, "Right", "R", false);
      setFingerBoneCount(matchedFingerCount);

      return {
        rig: {
          head,
          headRestQuat: head ? head.quaternion.clone() : null,
          leftArm,
          leftArmAxis: calibrateBoneAxis(leftArm, leftForeArm),
          leftForeArm,
          leftForeArmAxis: calibrateBoneAxis(leftForeArm, leftHand),
          leftHand,
          leftHandCalib: leftHandRig.handCalib,
          leftThumbCalib: leftHandRig.thumbCalib,
          leftFingers: leftHandRig.fingers,
          rightArm,
          rightArmAxis: calibrateBoneAxis(rightArm, rightForeArm),
          rightForeArm,
          rightForeArmAxis: calibrateBoneAxis(rightForeArm, rightHand),
          rightHand,
          rightHandCalib: rightHandRig.handCalib,
          rightThumbCalib: rightHandRig.thumbCalib,
          rightFingers: rightHandRig.fingers,
        },
        morphMeshes: meshesWithMorphs,
      };
    }

    function mountModel(model) {
      if (activeModel) {
        scene.remove(activeModel);
      }

      const box = new THREE.Box3().setFromObject(model);
      const size = new THREE.Vector3();
      box.getSize(size);

      const maxDim = Math.max(size.y, 0.001);
      const scale = 1.45 / maxDim;
      model.scale.setScalar(scale);

      const scaledBox = new THREE.Box3().setFromObject(model);
      const scaledCenter = new THREE.Vector3();
      scaledBox.getCenter(scaledCenter);
      model.position.set(
        -scaledCenter.x,
        0.36 - (scaledBox.min.y + (scaledBox.max.y - scaledBox.min.y) * 0.72),
        -scaledCenter.z
      );

      scene.add(model);
      model.updateMatrixWorld(true);
      activeModel = model;

      const extracted = extractAndCalibrateRig(model);
      rigData = extracted.rig;
      morphMeshes = extracted.morphMeshes;
      setAvatarStatus("loaded");
    }

    const gltfLoader = new GLTFLoader();
    const fbxLoader = new FBXLoader();

    loadModelFnRef.current = (url, fileName = "", onErrorFallback = null) => {
      const checkName = (fileName || url).toLowerCase();
      const isFbx = checkName.endsWith(".fbx");

      if (isFbx) {
        fbxLoader.load(
          url,
          (fbxGroup) => mountModel(fbxGroup),
          undefined,
          () => {
            if (onErrorFallback) onErrorFallback();
            else setAvatarStatus("missing");
          }
        );
      } else {
        gltfLoader.load(
          url,
          (gltf) => mountModel(gltf.scene),
          undefined,
          () => {
            if (onErrorFallback) onErrorFallback();
            else setAvatarStatus("missing");
          }
        );
      }
    };

    loadModelFnRef.current("/models/sign_avatar.fbx", "sign_avatar.fbx", () => {
      loadModelFnRef.current("/models/sign_avatar.glb", "sign_avatar.glb");
    });

    function updateBlendshapes(expr) {
      if (!morphMeshes.length) return;
      const weights = {
        mouthSmile: expr === "Affirming" ? 0.75 : expr === "Neutral" ? 0.25 : 0.0,
        mouthSmileLeft: expr === "Affirming" ? 0.75 : expr === "Neutral" ? 0.25 : 0.0,
        mouthSmileRight: expr === "Affirming" ? 0.75 : expr === "Neutral" ? 0.25 : 0.0,
        browInnerUp: expr === "Question" ? 0.8 : 0.0,
        browOuterUpLeft: expr === "Question" ? 0.65 : 0.0,
        browOuterUpRight: expr === "Question" ? 0.65 : 0.0,
        browDownLeft: expr === "Emphatic" ? 0.8 : 0.0,
        browDownRight: expr === "Emphatic" ? 0.8 : 0.0,
        jawOpen: expr === "Emphatic" ? 0.28 : 0.0,
      };

      for (let m = 0; m < morphMeshes.length; m++) {
        const mesh = morphMeshes[m];
        const dict = mesh.morphTargetDictionary;
        const inf = mesh.morphTargetInfluences;
        for (const name in weights) {
          const idx = dict[name];
          if (idx !== undefined) {
            inf[idx] = THREE.MathUtils.lerp(inf[idx], weights[name], 0.25);
          }
        }
      }
    }

    function updateRigPose(frameData) {
      if (!activeModel || !rigData) return;
      activeModel.updateMatrixWorld(true);
      updateBlendshapes(stateRef.current.expression);

      if (!frameData) {
        SCRATCH.v0.set(0.22, 0.48, 0);
        SCRATCH.v1.set(0.32, 0.22, 0.08);
        SCRATCH.v2.set(0.16, 0.38, 0.24);
        aimArmBone(rigData.leftArm, rigData.leftArmAxis, SCRATCH.v0, SCRATCH.v1, 0.25);
        aimArmBone(rigData.leftForeArm, rigData.leftForeArmAxis, SCRATCH.v1, SCRATCH.v2, 0.25);

        SCRATCH.v0.set(-0.22, 0.48, 0);
        SCRATCH.v1.set(-0.32, 0.22, 0.08);
        SCRATCH.v2.set(-0.16, 0.38, 0.24);
        aimArmBone(rigData.rightArm, rigData.rightArmAxis, SCRATCH.v0, SCRATCH.v1, 0.25);
        aimArmBone(rigData.rightForeArm, rigData.rightForeArmAxis, SCRATCH.v1, SCRATCH.v2, 0.25);

        if (rigData.leftHand && rigData.leftHandCalib) {
          rigData.leftHand.quaternion.slerp(rigData.leftHandCalib.restQuat, 0.2);
        }
        if (rigData.rightHand && rigData.rightHandCalib) {
          rigData.rightHand.quaternion.slerp(rigData.rightHandCalib.restQuat, 0.2);
        }
        relaxFingers(rigData.leftFingers, 0.2);
        relaxFingers(rigData.rightFingers, 0.2);
        return;
      }

      const { pose, leftHand, rightHand } = frameData;

      if (pose[11] && pose[13]) {
        aimArmBone(rigData.leftArm, rigData.leftArmAxis, pose[11], pose[13]);
        if (pose[15]) {
          aimArmBone(rigData.leftForeArm, rigData.leftForeArmAxis, pose[13], pose[15]);
        }
      }

      if (pose[12] && pose[14]) {
        aimArmBone(rigData.rightArm, rigData.rightArmAxis, pose[12], pose[14]);
        if (pose[16]) {
          aimArmBone(rigData.rightForeArm, rigData.rightForeArmAxis, pose[14], pose[16]);
        }
      }

      if (leftHand) {
        orientHandSwingTwist(rigData.leftHand, rigData.leftHandCalib, leftHand, true);
        updateFingerArticulation(rigData.leftFingers, rigData.leftThumbCalib, leftHand, true);
      } else {
        if (rigData.leftHand && rigData.leftHandCalib) {
          rigData.leftHand.quaternion.slerp(rigData.leftHandCalib.restQuat, 0.2);
        }
        relaxFingers(rigData.leftFingers, 0.2);
      }

      if (rightHand) {
        orientHandSwingTwist(rigData.rightHand, rigData.rightHandCalib, rightHand, false);
        updateFingerArticulation(rigData.rightFingers, rigData.rightThumbCalib, rightHand, false);
      } else {
        if (rigData.rightHand && rigData.rightHandCalib) {
          rigData.rightHand.quaternion.slerp(rigData.rightHandCalib.restQuat, 0.2);
        }
        relaxFingers(rigData.rightFingers, 0.2);
      }

      if (rigData.head && rigData.headRestQuat && pose[0]) {
        const yaw = THREE.MathUtils.clamp(pose[0].x * 0.4, -0.25, 0.25);
        const pitch = THREE.MathUtils.clamp(-pose[0].y * 0.15, -0.15, 0.15);
        SCRATCH.euler.set(pitch, yaw, 0, "YXZ");
        SCRATCH.swingQuat.setFromEuler(SCRATCH.euler);
        SCRATCH.targetQuat.copy(rigData.headRestQuat).multiply(SCRATCH.swingQuat);
        rigData.head.quaternion.slerp(SCRATCH.targetQuat, 0.3);
      }
    }

    let animId;
    let lastTime = performance.now();
    let fpsCounter = 0;
    let fpsTimer = lastTime;

    function animate(now) {
      animId = requestAnimationFrame(animate);
      const dt = Math.min((now - lastTime) / 1000, 0.1);
      lastTime = now;

      fpsCounter++;
      if (now - fpsTimer >= 1000) {
        const measuredFps = Math.min(
          TARGET_PLAYBACK_FPS,
          Math.round((fpsCounter * 1000) / (now - fpsTimer))
        );
        if (fpsBadgeRef.current) {
          fpsBadgeRef.current.textContent = `3D Sign Avatar · ${measuredFps} FPS`;
        }
        fpsCounter = 0;
        fpsTimer = now;
      }

      const st = stateRef.current;
      const seq = st.parsedFrames;
      if (seq && seq.length > 0) {
        if (st.isPlaying) {
          st.frameFloat = (st.frameFloat + dt * 30 * st.speed) % seq.length;
        }
        const idx = Math.floor(st.frameFloat);
        if (frameBadgeRef.current) {
          frameBadgeRef.current.textContent = `Frame ${idx + 1}/${seq.length}`;
        }
        updateRigPose(seq[idx]);
      } else {
        updateRigPose(null);
      }

      controls.update();
      renderer.render(scene, camera);
    }
    animId = requestAnimationFrame(animate);

    const observer = new ResizeObserver(() => {
      if (!container) return;
      const w = container.clientWidth || 560;
      const h = container.clientHeight || 400;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    observer.observe(container);

    return () => {
      cancelAnimationFrame(animId);
      observer.disconnect();
      controls.dispose();
      renderer.dispose();
    };
  }, []);

  function applyCameraPreset(key) {
    const preset = CAMERA_PRESETS[key];
    if (!preset || !cameraRef.current || !controlsRef.current) return;
    setActivePreset(key);
    cameraRef.current.position.set(...preset.pos);
    controlsRef.current.target.set(...preset.target);
    controlsRef.current.update();
  }

  function handleLocalModelSelect(e) {
    const file = e.target.files?.[0];
    if (!file || !loadModelFnRef.current) return;
    const blobUrl = URL.createObjectURL(file);
    loadModelFnRef.current(blobUrl, file.name);
  }

  return (
    <div className="relative w-full h-[400px] rounded-2xl overflow-hidden border border-slate-200 bg-slate-100 shadow-inner">
      <div ref={mountRef} className="w-full h-full cursor-grab active:cursor-grabbing" />

      <div className="absolute top-3 left-3 right-3 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        <div className="flex items-center gap-2 pointer-events-auto">
          <span
            ref={fpsBadgeRef}
            className="px-2.5 py-1 rounded-lg bg-white/95 border border-slate-200 text-[11px] font-semibold text-slate-800 shadow-2xs"
          >
            3D Sign Avatar · 60 FPS
          </span>
          {signLabel && (
            <span className="px-2.5 py-1 rounded-lg bg-teal-600 text-white text-xs font-semibold capitalize shadow-2xs">
              {signLabel}
            </span>
          )}
          {avatarStatus === "loaded" && (
            <span
              className="px-2 py-1 rounded-lg bg-white/95 border border-slate-200 text-[10px] font-medium text-slate-600 shadow-2xs"
              title="Calibrated finger phalanx bones"
            >
              {fingerBoneCount}/30 Finger Bones
            </span>
          )}
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-white/95 border border-slate-200 text-[11px] font-medium text-slate-700 hover:border-teal-500 hover:text-teal-700 transition cursor-pointer shadow-2xs"
            title="Load a rigged character .fbx or .glb file"
          >
            <FolderOpen className="w-3.5 h-3.5 text-teal-600" />
            Load Avatar
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".fbx,.glb,.gltf"
            onChange={handleLocalModelSelect}
            className="hidden"
          />
        </div>

        <div className="pointer-events-auto flex items-center gap-1 bg-white/95 p-1 rounded-lg border border-slate-200 shadow-2xs">
          {Object.entries(CAMERA_PRESETS).map(([key, item]) => (
            <button
              key={key}
              type="button"
              onClick={() => applyCameraPreset(key)}
              className={`px-2 py-0.5 rounded-md text-[11px] font-medium transition cursor-pointer ${
                activePreset === key
                  ? "bg-slate-900 text-white"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              {item.label}
            </button>
          ))}
          <button
            type="button"
            onClick={() => applyCameraPreset("front")}
            className="p-1 text-slate-500 hover:text-slate-900 cursor-pointer"
            title="Reset Camera"
          >
            <RotateCcw className="w-3 h-3" />
          </button>
        </div>
      </div>

      {avatarStatus === "missing" && (
        <div className="absolute inset-0 flex items-center justify-center p-6 pointer-events-none">
          <div className="pointer-events-auto max-w-md p-5 rounded-2xl bg-white/95 backdrop-blur-xs border border-slate-200 shadow-lg text-center flex flex-col items-center gap-3">
            <h4 className="text-sm font-semibold text-slate-900">
              Load Your Rigged 3D Character (.fbx or .glb)
            </h4>
            <p className="text-xs text-slate-600 leading-relaxed">
              Click <strong>Load Avatar</strong> below to select <code>model.fbx</code>—or save it
              permanently to{" "}
              <code className="px-1.5 py-0.5 rounded bg-slate-100 text-teal-700">
                frontend/public/models/sign_avatar.fbx
              </code>
              .
            </p>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="flex items-center gap-2 px-4 py-2 rounded-xl bg-teal-600 text-white text-xs font-semibold hover:bg-teal-700 transition cursor-pointer"
            >
              <FolderOpen className="w-4 h-4" />
              Select Character File
            </button>
          </div>
        </div>
      )}

      <div className="absolute bottom-3 left-3 right-3 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        <div className="pointer-events-auto flex items-center gap-1 bg-white/95 px-2 py-1 rounded-lg border border-slate-200 shadow-2xs">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400 mr-1">
            Expression:
          </span>
          {EXPRESSIONS.map((expr) => (
            <button
              key={expr}
              type="button"
              onClick={() => {
                setManualExpr(true);
                setExpression(expr);
              }}
              className={`px-2 py-0.5 rounded-md text-[11px] font-medium transition cursor-pointer ${
                expression === expr
                  ? "bg-teal-600 text-white"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              {expr}
            </button>
          ))}
        </div>

        <span
          ref={frameBadgeRef}
          style={{ display: "none" }}
          className="bg-white/95 px-2.5 py-1 rounded-lg border border-slate-200 font-mono text-[11px] text-slate-700 shadow-2xs"
        />
      </div>
    </div>
  );
}
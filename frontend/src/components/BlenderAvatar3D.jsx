import { Component, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useLoader, useThree } from "@react-three/fiber";
import { OrbitControls, useGLTF } from "@react-three/drei";
import { FBXLoader } from "three/examples/jsm/loaders/FBXLoader.js";
import * as THREE from "three";

const PRESENTER_MODEL_URL = "/models/signbridge_presenter.glb";
const PRESENTER_META_URL = "/models/presenter_rig_meta.json";
const LEGACY_MODEL_URL = "/models/signer.glb";
const BASE_FPS = 24;
const PREVIEW_CLIP_NAME = "Native_M5_Verify";
const PREVIEW_MAX_FRAME = 104;

// Inline fallback matching exports/metadata/presenter_rig_meta.json (default_no_toes).
const DEFAULT_NO_TOES_FALLBACK_MAP = {
  root: "root",
  hips: "root",
  spine: ["spine01", "spine02", "spine03", "spine04", "spine05"],
  chest: "spine04",
  neck: ["neck01", "neck02", "neck03"],
  head: "head",
  L: {
    clavicle: "clavicle.L",
    shoulder: "shoulder01.L",
    upperarm: ["upperarm01.L", "upperarm02.L"],
    lowerarm: ["lowerarm01.L", "lowerarm02.L"],
    wrist: "wrist.L",
    metacarpals: ["metacarpal1.L", "metacarpal2.L", "metacarpal3.L", "metacarpal4.L"],
    thumb: ["finger1-1.L", "finger1-2.L", "finger1-3.L"],
    index: ["finger2-1.L", "finger2-2.L", "finger2-3.L"],
    middle: ["finger3-1.L", "finger3-2.L", "finger3-3.L"],
    ring: ["finger4-1.L", "finger4-2.L", "finger4-3.L"],
    little: ["finger5-1.L", "finger5-2.L", "finger5-3.L"],
  },
  R: {
    clavicle: "clavicle.R",
    shoulder: "shoulder01.R",
    upperarm: ["upperarm01.R", "upperarm02.R"],
    lowerarm: ["lowerarm01.R", "lowerarm02.R"],
    wrist: "wrist.R",
    metacarpals: ["metacarpal1.R", "metacarpal2.R", "metacarpal3.R", "metacarpal4.R"],
    thumb: ["finger1-1.R", "finger1-2.R", "finger1-3.R"],
    index: ["finger2-1.R", "finger2-2.R", "finger2-3.R"],
    middle: ["finger3-1.R", "finger3-2.R", "finger3-3.R"],
    ring: ["finger4-1.R", "finger4-2.R", "finger4-3.R"],
    little: ["finger5-1.R", "finger5-2.R", "finger5-3.R"],
  },
};

const EXPRESSION_DEFAULT = {
  browInnerUp: 0,
  browDownLeft: 0,
  browDownRight: 0,
  eyeBlinkLeft: 0,
};

// App non-manual expression states mapped onto default_no_toes !ex-* morph keys.
const EXPRESSION_RECIPES = {
  Neutral: {
    mouthSmileLeft: 0.14,
    mouthSmileRight: 0.14,
  },
  Affirming: {
    mouthSmileLeft: 0.72,
    mouthSmileRight: 0.72,
    cheekSquintLeft: 0.22,
    cheekSquintRight: 0.22,
    browInnerUp: 0.15,
  },
  Question: {
    browInnerUp: 0.8,
    browOuterUpLeft: 0.65,
    browOuterUpRight: 0.65,
    eyeWideLeft: 0.22,
    eyeWideRight: 0.22,
  },
  Emphatic: {
    browDownLeft: 0.8,
    browDownRight: 0.8,
    jawOpen: 0.24,
    eyeSquintLeft: 0.22,
    eyeSquintRight: 0.22,
  },
};

function inferExpressionFromSign(label = "") {
  const s = label.toLowerCase().trim();
  if (!s) return "Neutral";
  if (s.endsWith("?") || ["who", "what", "where", "when", "why", "how"].includes(s)) {
    return "Question";
  }
  if (
    ["happy", "good", "beautiful", "yes", "alright", "hello", "thank you", "goodmorning"].includes(
      s
    )
  ) {
    return "Affirming";
  }
  if (["sad", "bad", "ugly", "loud", "no", "sorry"].includes(s)) {
    return "Emphatic";
  }
  return "Neutral";
}

// Strict anatomical ROM constants (radians) matching M5/v2 biomechanical verifier.
const DEG = Math.PI / 180;
const ROM = {
  elbowMin: 0,
  elbowMax: 145 * DEG,
  forearmTwistMax: 100 * DEG,
  wristFlexMin: -55 * DEG,
  wristFlexMax: 55 * DEG,
  wristDevMin: -25 * DEG,
  wristDevMax: 35 * DEG,
  wristResidTwistMax: 15 * DEG,
  mcpMin: -10 * DEG,
  mcpMax: 95 * DEG,
  pipMin: 0,
  pipMax: 105 * DEG,
  dipMin: 0,
  dipMax: 105 * DEG,
  thumbMcpMax: 72 * DEG,
  thumbIpMax: 80 * DEG,
  idleBlinkPeak: 0.86, // Softer than 1.0 so routine blinks don't tug brows harshly.
};

function slerpShortest(current, target, alpha) {
  if (current.dot(target) < 0) {
    target.set(-target.x, -target.y, -target.z, -target.w);
  }
  current.slerp(target, alpha);
}

function clampElbowForeDir(upperDir, foreDir, scratchAxis, scratchQ) {
  const uLenSq = upperDir.lengthSq();
  const fLenSq = foreDir.lengthSq();
  if (uLenSq < 1e-8 || fLenSq < 1e-8) return;
  const u = upperDir.clone().normalize();
  const f = foreDir.normalize();
  const dot = THREE.MathUtils.clamp(u.dot(f), -1, 1);
  const angle = Math.acos(dot);
  if (angle >= ROM.elbowMin && angle <= ROM.elbowMax) return;
  const clamped = THREE.MathUtils.clamp(angle, ROM.elbowMin, ROM.elbowMax);
  scratchAxis.crossVectors(u, f);
  if (scratchAxis.lengthSq() < 1e-6) return;
  scratchAxis.normalize();
  scratchQ.setFromAxisAngle(scratchAxis, clamped);
  foreDir.copy(u).applyQuaternion(scratchQ).normalize();
}

class ModelErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }
  static getDerivedStateFromError(error) {
    return { error };
  }
  componentDidUpdate(prevProps) {
    if (prevProps.resetKey !== this.props.resetKey && this.state.error) {
      this.setState({ error: null });
    }
  }
  render() {
    if (this.state.error) {
      return (
        <div className="w-full h-full flex flex-col items-center justify-center p-6 text-center text-xs text-amber-900 bg-amber-50/70 gap-1.5">
          <p className="font-semibold">Could not load {this.props.modelUrl}</p>
          <p className="text-amber-800/80">
            Verify that the model file exists inside{" "}
            <code className="px-1 py-0.5 bg-amber-100 rounded">
              frontend/public/models/
            </code>{" "}
            and check the browser console for loader details.
          </p>
        </div>
      );
    }
    return this.props.children;
  }
}

function normalizeBoneName(name = "") {
  return name
    .toLowerCase()
    .replace(/^mixamorig\d*[:_]?/, "")
    .replace(/[.:_\-\s]/g, "");
}

function normalizeMorphKey(name = "") {
  return name.toLowerCase().replace(/^!ex-/, "").replace(/[_\-\s]/g, "");
}

function buildBoneMap(root) {
  const map = {};
  const rawNames = [];
  root.traverse((obj) => {
    if (obj.isBone) {
      rawNames.push(obj.name);
      const key = normalizeBoneName(obj.name);
      if (!map[key]) map[key] = obj;
    }
  });
  return { map, rawNames };
}

function isPresenterRig(map) {
  return Boolean(
    map[normalizeBoneName("upperarm01.L")] &&
      map[normalizeBoneName("lowerarm01.R")] &&
      map[normalizeBoneName("finger2-1.R")]
  );
}

function buildPresenterSigningBones(signingMap, boneMap) {
  const m = signingMap || DEFAULT_NO_TOES_FALLBACK_MAP;
  const lookup = (name) => (name ? boneMap[normalizeBoneName(name)] || null : null);
  const resolved = {};
  const matched = [];
  const missing = [];

  const record = (slot, rawName) => {
    const bone = lookup(rawName);
    if (bone) {
      resolved[slot] = bone;
      matched.push({ slot, name: rawName, bone });
    } else if (rawName) {
      missing.push(rawName);
    }
  };

  record("hips", m.hips || m.root);
  (m.spine || []).forEach((n, i) => record(`spine${i + 1}`, n));
  record("chest", m.chest);
  (m.neck || []).forEach((n, i) => record(`neck${i + 1}`, n));
  record("head", m.head);

  for (const side of ["L", "R"]) {
    const s = m[side];
    if (!s) continue;
    record(`${side}.clavicle`, s.clavicle);
    record(`${side}.shoulder`, s.shoulder);
    (s.upperarm || []).forEach((n, i) => record(`${side}.upperarm${i + 1}`, n));
    (s.lowerarm || []).forEach((n, i) => record(`${side}.lowerarm${i + 1}`, n));
    record(`${side}.wrist`, s.wrist);
    (s.metacarpals || []).forEach((n, i) => record(`${side}.metacarpal${i + 1}`, n));
    for (const f of ["thumb", "index", "middle", "ring", "little"]) {
      (s[f] || []).forEach((n, i) => record(`${side}.${f}${i + 1}`, n));
    }
  }

  return { resolved, matched, missing };
}

function matchMeshRole(obj) {
  const haystack = [
    obj.name,
    obj.parent?.name,
    obj.geometry?.name,
    Array.isArray(obj.material) ? obj.material.map((mt) => mt?.name).join(" ") : obj.material?.name,
  ]
    .filter(Boolean)
    .join(" ")
    .toLowerCase();

  if (haystack.includes("eyebrow")) return "eyebrows";
  if (haystack.includes("eyelash")) return "eyelashes";
  if (haystack.includes("high-poly") || haystack.includes("eyes_brown") || haystack.includes("outer_eyes")) {
    return "eyes";
  }
  if (haystack.includes("hair_bun") || haystack.includes("outer_hair")) return "hair";
  if (haystack.includes("base.006") || haystack.includes("outer_body") || haystack.includes("body.body")) {
    return "body";
  }
  if (haystack.includes("t_shirt") || haystack.includes("outer_top")) return "top";
  if (haystack.includes("pants_wool") || haystack.includes("outer_pants")) return "pants";
  if (haystack.includes("shoes02") || haystack.includes("outer_shoes")) return "shoes";
  return "other";
}

function tunePresenterMaterial(mesh, role) {
  const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
  for (const mat of mats) {
    if (!mat || !mat.isMeshStandardMaterial) continue;
    // Clone once if not already tuned so alpha settings never leak across cached references.
    if (mat.userData.__sbPresenterTuned) continue;
    mat.userData.__sbPresenterTuned = true;

    if (role === "eyes") {
      // Keep MakeHuman outer cornea shell transparent & depth-safe so brown irises stay crisp.
      mat.transparent = true;
      mat.depthWrite = false;
      mat.alphaTest = 0.0;
      mat.opacity = 1.0;
      mat.roughness = 0.12;
      mat.metalness = 0.0;
      mesh.renderOrder = 1;
    } else if (role === "hair") {
      // Cutout alpha + depthWrite removes faint alphaMode=BLEND hairline overlap translucency.
      mat.transparent = false;
      mat.alphaTest = 0.35;
      mat.depthWrite = true;
      mat.side = THREE.DoubleSide;
      mat.roughness = 0.62;
      mat.metalness = 0.0;
    } else if (role === "eyebrows") {
      // Preserve soft feathered brow edges without sorting shimmer.
      mat.transparent = true;
      mat.alphaTest = 0.08;
      mat.depthWrite = false;
      mat.side = THREE.DoubleSide;
      mat.roughness = 0.72;
      mat.metalness = 0.0;
      mesh.renderOrder = 2;
    } else if (role === "eyelashes") {
      mat.transparent = true;
      mat.alphaTest = 0.08;
      mat.depthWrite = false;
      mat.side = THREE.DoubleSide;
      mat.roughness = 0.68;
      mat.metalness = 0.0;
      mesh.renderOrder = 3;
    }
    if (mat.map && mat.map.colorSpace !== THREE.SRGBColorSpace) {
      mat.map.colorSpace = THREE.SRGBColorSpace;
    }
    mat.needsUpdate = true;
  }
}

function collectMorphMeshes(scene) {
  const result = [];
  scene.traverse((obj) => {
    if (
      obj.isMesh &&
      obj.morphTargetDictionary &&
      Array.isArray(obj.morphTargetInfluences) &&
      obj.morphTargetInfluences.length > 0
    ) {
      const role = matchMeshRole(obj);
      const exactMap = {};
      const strippedMap = {};
      for (const [rawKey, idx] of Object.entries(obj.morphTargetDictionary)) {
        exactMap[rawKey] = idx;
        strippedMap[normalizeMorphKey(rawKey)] = idx;
      }
      result.push({
        mesh: obj,
        name: obj.name || obj.geometry?.name || role,
        role,
        count: obj.morphTargetInfluences.length,
        exactMap,
        strippedMap,
      });
    }
  });
  return result;
}

function applyExpressionWeights(morphMeshes, weights) {
  if (!morphMeshes || !morphMeshes.length) return;
  for (const entry of morphMeshes) {
    const infl = entry.mesh.morphTargetInfluences;
    if (!infl) continue;
    infl.fill(0);
    if (!weights) continue;
    for (const [rawKey, val] of Object.entries(weights)) {
      const clamped = THREE.MathUtils.clamp(Number(val) || 0, 0, 1);
      if (clamped <= 0) continue;
      let idx = entry.exactMap[rawKey];
      if (idx === undefined) idx = entry.exactMap[`!ex-${rawKey}`];
      if (idx === undefined) idx = entry.strippedMap[normalizeMorphKey(rawKey)];
      if (idx !== undefined && idx >= 0 && idx < infl.length) {
        infl[idx] = clamped;
      }
    }
  }
}

function hasVec3(frame, idx) {
  const o = idx * 3;
  return (
    Math.abs(frame[o] ?? 0) +
      Math.abs(frame[o + 1] ?? 0) +
      Math.abs(frame[o + 2] ?? 0) >
    1e-4
  );
}

function getVec3(frame, idx, out, zSign = -1) {
  const o = idx * 3;
  // Standard MediaPipe (x right, y down, z away) -> Three.js (+X right, +Y up, +Z toward viewer).
  return out.set(frame[o] ?? 0, -(frame[o + 1] ?? 0), zSign * (frame[o + 2] ?? 0));
}

function isHandActive(frame, floatOffset) {
  let energy = 0;
  for (let i = 0; i < 63; i++) {
    const v = frame[floatOffset + i] || 0;
    if (Math.abs(v) > 1e-4) energy += 1;
    if (energy >= 3) return true;
  }
  return false;
}

function wrapAngleRad(angle) {
  let a = angle;
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

function clampQuatAngle(q, maxRad, scratchAxis) {
  if (q.w < 0) {
    q.set(-q.x, -q.y, -q.z, -q.w);
  }
  const w = THREE.MathUtils.clamp(q.w, -1, 1);
  const angle = 2 * Math.acos(w);
  if (angle <= maxRad || angle < 1e-6) return q;
  const sinHalf = Math.sqrt(Math.max(1 - w * w, 1e-12));
  scratchAxis.set(q.x / sinHalf, q.y / sinHalf, q.z / sinHalf).normalize();
  return q.setFromAxisAngle(scratchAxis, maxRad);
}

function interpolateFrame(frameA, frameB, alpha, out) {
  if (!frameB || alpha <= 0.001) {
    for (let i = 0; i < 225; i++) out[i] = frameA[i] ?? 0;
    return out;
  }

  for (let i = 0; i < 33; i++) {
    const o = i * 3;
    const aOk = hasVec3(frameA, i);
    const bOk = hasVec3(frameB, i);
    if (aOk && bOk) {
      out[o] = frameA[o] + (frameB[o] - frameA[o]) * alpha;
      out[o + 1] = frameA[o + 1] + (frameB[o + 1] - frameA[o + 1]) * alpha;
      out[o + 2] = frameA[o + 2] + (frameB[o + 2] - frameA[o + 2]) * alpha;
    } else {
      const src = aOk ? frameA : bOk ? frameB : frameA;
      out[o] = src[o] ?? 0;
      out[o + 1] = src[o + 1] ?? 0;
      out[o + 2] = src[o + 2] ?? 0;
    }
  }

  for (const offset of [99, 162]) {
    const aOn = isHandActive(frameA, offset);
    const bOn = isHandActive(frameB, offset);
    if (aOn && bOn) {
      for (let i = offset; i < offset + 63; i++) {
        out[i] = frameA[i] + (frameB[i] - frameA[i]) * alpha;
      }
    } else if (aOn && !bOn) {
      for (let i = offset; i < offset + 63; i++) out[i] = frameA[i] ?? 0;
    } else if (!aOn && bOn) {
      for (let i = offset; i < offset + 63; i++) out[i] = frameB[i] ?? 0;
    } else {
      for (let i = offset; i < offset + 63; i++) out[i] = 0;
    }
  }

  return out;
}

function computeHandBasis(wrist, indexMcp, middleMcp, pinkyMcp, outQuat, scratch, outNormal = null) {
  const { y, xRaw, z, x, mat } = scratch;
  y.subVectors(middleMcp, wrist);
  xRaw.subVectors(indexMcp, pinkyMcp);
  if (y.lengthSq() < 1e-8 || xRaw.lengthSq() < 1e-8) return false;
  y.normalize();
  z.crossVectors(xRaw, y);
  if (z.lengthSq() < 1e-8) return false;
  z.normalize();
  x.crossVectors(y, z).normalize();
  if (outNormal) outNormal.copy(z);
  mat.makeBasis(x, y, z);
  outQuat.setFromRotationMatrix(mat);
  return true;
}

const LEGACY_ARM_CHAINS = [
  {
    side: "left",
    arm: "leftarm",
    foreArm: "leftforearm",
    hand: "lefthand",
    poseShoulder: 11,
    poseElbow: 13,
    poseWrist: 15,
    handOffset: 99,
    relaxedUpper: [0.14, -0.98, 0.08],
    relaxedFore: [0.06, -0.94, 0.34],
    elbowPole: [-0.22, 0.0, 0.97],
    thumb: ["lefthandthumb1", "lefthandthumb2", "lefthandthumb3", "lefthandthumb4", 1, 2, 3, 4],
    fingers: [
      ["lefthandindex1", "lefthandindex2", "lefthandindex3", "lefthandindex4", 5, 6, 7, 8],
      ["lefthandmiddle1", "lefthandmiddle2", "lefthandmiddle3", "lefthandmiddle4", 9, 10, 11, 12],
      ["lefthandring1", "lefthandring2", "lefthandring3", "lefthandring4", 13, 14, 15, 16],
      ["lefthandpinky1", "lefthandpinky2", "lefthandpinky3", "lefthandpinky4", 17, 18, 19, 20],
    ],
  },
  {
    side: "right",
    arm: "rightarm",
    foreArm: "rightforearm",
    hand: "righthand",
    poseShoulder: 12,
    poseElbow: 14,
    poseWrist: 16,
    handOffset: 162,
    relaxedUpper: [-0.14, -0.98, 0.08],
    relaxedFore: [-0.06, -0.94, 0.34],
    elbowPole: [0.22, 0.0, 0.97],
    thumb: ["righthandthumb1", "righthandthumb2", "righthandthumb3", "righthandthumb4", 1, 2, 3, 4],
    fingers: [
      ["righthandindex1", "righthandindex2", "righthandindex3", "righthandindex4", 5, 6, 7, 8],
      ["righthandmiddle1", "righthandmiddle2", "righthandmiddle3", "righthandmiddle4", 9, 10, 11, 12],
      ["righthandring1", "righthandring2", "righthandring3", "righthandring4", 13, 14, 15, 16],
      ["righthandpinky1", "righthandpinky2", "righthandpinky3", "righthandpinky4", 17, 18, 19, 20],
    ],
  },
];

const PRESENTER_ARM_CHAINS = [
  {
    side: "left",
    arm: "upperarm01l",
    foreArm: "lowerarm01l",
    foreTwist: "lowerarm02l",
    hand: "wristl",
    poseShoulder: 11,
    poseElbow: 13,
    poseWrist: 15,
    handOffset: 99,
    relaxedUpper: [0.16, -0.97, 0.08],
    relaxedFore: [0.06, -0.94, 0.34],
    elbowPole: [-0.22, 0.0, 0.97],
    thumb: ["finger11l", "finger12l", "finger13l", null, 1, 2, 3, 4],
    fingers: [
      ["finger21l", "finger22l", "finger23l", null, 5, 6, 7, 8],
      ["finger31l", "finger32l", "finger33l", null, 9, 10, 11, 12],
      ["finger41l", "finger42l", "finger43l", null, 13, 14, 15, 16],
      ["finger51l", "finger52l", "finger53l", null, 17, 18, 19, 20],
    ],
  },
  {
    side: "right",
    arm: "upperarm01r",
    foreArm: "lowerarm01r",
    foreTwist: "lowerarm02r",
    hand: "wristr",
    poseShoulder: 12,
    poseElbow: 14,
    poseWrist: 16,
    handOffset: 162,
    relaxedUpper: [-0.16, -0.97, 0.08],
    relaxedFore: [-0.06, -0.94, 0.34],
    elbowPole: [0.22, 0.0, 0.97],
    thumb: ["finger11r", "finger12r", "finger13r", null, 1, 2, 3, 4],
    fingers: [
      ["finger21r", "finger22r", "finger23r", null, 5, 6, 7, 8],
      ["finger31r", "finger32r", "finger33r", null, 9, 10, 11, 12],
      ["finger41r", "finger42r", "finger43r", null, 13, 14, 15, 16],
      ["finger51r", "finger52r", "finger53r", null, 17, 18, 19, 20],
    ],
  },
];

function getOrCaptureRig(scene, basisScratch, rigMeta) {
  if (scene.userData.__signbridgeRigV4) {
    return scene.userData.__signbridgeRigV4;
  }

  scene.updateMatrixWorld(true);
  const { map, rawNames } = buildBoneMap(scene);
  const presenter = isPresenterRig(map);
  const chains = presenter ? PRESENTER_ARM_CHAINS : LEGACY_ARM_CHAINS;

  const materialLog = [];
  scene.traverse((obj) => {
    if (obj.isMesh) {
      obj.frustumCulled = false;
      if (presenter) {
        const role = matchMeshRole(obj);
        tunePresenterMaterial(obj, role);
        const firstMat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
        if (["eyes", "hair", "eyebrows", "eyelashes"].includes(role) && firstMat) {
          materialLog.push({
            role,
            mesh: obj.name,
            transparent: firstMat.transparent,
            alphaTest: firstMat.alphaTest,
            depthWrite: firstMat.depthWrite,
            side: firstMat.side === THREE.DoubleSide ? "DoubleSide" : "FrontSide",
          });
        }
      } else {
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const mat of mats) {
          if (mat && mat.isMeshPhongMaterial && (mat.shininess ?? 0) > 14) {
            mat.shininess = 12;
            mat.needsUpdate = true;
          }
        }
      }
    }
  });

  const rest = {};
  const restPalmBasis = {};
  const restPalmNormal = {};
  const restPalmOutNormal = {};
  const restElbowFlexDir = {};
  const missingBones = [];
  let matchedArmHandCount = 0;

  const recordBone = (key, childKey, parentFallbackKey) => {
    const bone = map[key];
    if (!bone) {
      missingBones.push(key);
      return;
    }
    matchedArmHandCount += 1;
    const worldPos = new THREE.Vector3();
    const otherPos = new THREE.Vector3();
    const restWorldDir = new THREE.Vector3(0, 1, 0);
    bone.getWorldPosition(worldPos);

    const childBone = (childKey && map[childKey]) || bone.children.find((c) => c.isBone);
    let hasDir = false;
    if (childBone) {
      childBone.getWorldPosition(otherPos);
      if (otherPos.distanceToSquared(worldPos) > 1e-8) {
        restWorldDir.subVectors(otherPos, worldPos).normalize();
        hasDir = true;
      }
    } else if (parentFallbackKey && map[parentFallbackKey]) {
      map[parentFallbackKey].getWorldPosition(otherPos);
      if (worldPos.distanceToSquared(otherPos) > 1e-8) {
        restWorldDir.subVectors(worldPos, otherPos).normalize();
        hasDir = true;
      }
    }

    rest[key] = {
      bone,
      hasDir,
      localQuat: bone.quaternion.clone(),
      worldQuat: bone.getWorldQuaternion(new THREE.Quaternion()),
      worldDir: restWorldDir,
      localCurlAxis: null,
      localSplayAxis: null,
      thumbRestInHand: null,
    };
  };

  for (const chain of chains) {
    recordBone(chain.arm, chain.foreArm);
    recordBone(chain.foreArm, chain.foreTwist || chain.hand);
    if (chain.foreTwist) {
      recordBone(chain.foreTwist, chain.hand, chain.foreArm);
    }
    recordBone(chain.hand, chain.fingers[1][0]);

    const bW = map[chain.hand];
    const bI = map[chain.fingers[0][0]];
    const bM = map[chain.fingers[1][0]];
    const bP = map[chain.fingers[3][0]];
    if (bW && bI && bM && bP) {
      const pW = bW.getWorldPosition(new THREE.Vector3());
      const pI = bI.getWorldPosition(new THREE.Vector3());
      const pM = bM.getWorldPosition(new THREE.Vector3());
      const pP = bP.getWorldPosition(new THREE.Vector3());
      const qRest = new THREE.Quaternion();
      const nRest = new THREE.Vector3();
      if (computeHandBasis(pW, pI, pM, pP, qRest, basisScratch, nRest)) {
        restPalmBasis[chain.side] = qRest;
        restPalmNormal[chain.side] = nRest;
        const palmOut = nRest.clone();
        if (chain.side === "left") palmOut.negate();
        restPalmOutNormal[chain.side] = palmOut;
      }

      const armRest = rest[chain.arm];
      if (armRest && armRest.hasDir) {
        const flex = new THREE.Vector3().subVectors(pI, pP);
        flex.addScaledVector(armRest.worldDir, -flex.dot(armRest.worldDir));
        if (flex.lengthSq() > 1e-6) {
          restElbowFlexDir[chain.side] = flex.normalize();
        }
      }
    }

    const palmOut = restPalmOutNormal[chain.side];
    const qRestHand = restPalmBasis[chain.side];
    const qRestHandInv = qRestHand ? qRestHand.clone().invert() : null;

    for (const [b1, b2, b3, b4] of chain.fingers) {
      recordBone(b1, b2, chain.hand);
      recordBone(b2, b3, b1);
      recordBone(b3, b4, b2);

      if (!palmOut) continue;
      for (const fk of [b1, b2, b3]) {
        const info = rest[fk];
        if (!info || !info.hasDir) continue;
        const wCurl = new THREE.Vector3().crossVectors(info.worldDir, palmOut);
        if (wCurl.lengthSq() < 1e-6) continue;
        wCurl.normalize();
        const wSplay = new THREE.Vector3().crossVectors(info.worldDir, wCurl).normalize();
        const qInv = info.worldQuat.clone().invert();
        info.localCurlAxis = wCurl.clone().applyQuaternion(qInv).normalize();
        info.localSplayAxis = wSplay.clone().applyQuaternion(qInv).normalize();
      }
    }

    const [t1, t2, t3, t4] = chain.thumb;
    recordBone(t1, t2, chain.hand);
    recordBone(t2, t3, t1);
    recordBone(t3, t4, t2);
    if (palmOut && qRestHandInv) {
      const pI = bI ? bI.getWorldPosition(new THREE.Vector3()) : new THREE.Vector3(1, 0, 0);
      const pP = bP ? bP.getWorldPosition(new THREE.Vector3()) : new THREE.Vector3(0, 0, 0);
      const pinkySide = new THREE.Vector3().subVectors(pP, pI);
      if (pinkySide.lengthSq() > 1e-6) pinkySide.normalize();
      const thumbInwardWorld = pinkySide
        .multiplyScalar(0.65)
        .addScaledVector(palmOut, 0.76)
        .normalize();

      for (const tk of [t1, t2, t3]) {
        const info = rest[tk];
        if (!info || !info.hasDir) continue;
        info.thumbRestInHand = info.worldDir.clone().applyQuaternion(qRestHandInv).normalize();
        const wThumbCurl = new THREE.Vector3().crossVectors(info.worldDir, thumbInwardWorld);
        if (wThumbCurl.lengthSq() > 1e-6) {
          wThumbCurl.normalize();
          info.localCurlAxis = wThumbCurl
            .applyQuaternion(info.worldQuat.clone().invert())
            .normalize();
        }
      }
    }
  }

  // Build full standardized signing map for presenter (62 signing bones)
  const presenterMapInfo = presenter
    ? buildPresenterSigningBones(rigMeta?.signing_bone_map, map)
    : null;

  // Store rest quaternions for all bones so mode switches reset cleanly.
  const allRestQuats = new Map();
  scene.traverse((obj) => {
    if (obj.isBone) allRestQuats.set(obj, obj.quaternion.clone());
  });

  // Collect facial morph meshes (Body / Eyebrows / Eyelashes)
  const morphMeshes = collectMorphMeshes(scene);

  // Extract verified axis signs from presenter_rig_meta.json (fallback to M5C verified defaults).
  const bendMeta = rigMeta?.bend_axes?.anatomical_bend_axes;
  const palmNormalSign = {
    left: bendMeta?.finger_curl_rule?.palm_normal_sign?.L ?? -1.0,
    right: bendMeta?.finger_curl_rule?.palm_normal_sign?.R ?? 1.0,
  };
  const forearmTwistSplit = {
    lowerarm01: 0.45,
    lowerarm02: bendMeta?.forearm_twist?.R?.split?.lowerarm02 ?? 0.55,
  };

  // Camera framing: presenter (~1.59 m Y-up, feet at Y=0) frames crown-to-hips cleanly + close-up Face preset.
  const lArm = presenter ? map[normalizeBoneName("upperarm01.L")] : map.leftarm;
  const rArm = presenter ? map[normalizeBoneName("upperarm01.R")] : map.rightarm;
  const head = map.head || map[normalizeBoneName("neck03")] || map.neck;
  let framing = {
    target: [0, 1.18, 0],
    frontPos: [0, 1.18, 1.9],
    faceTarget: [0, 1.49, 0.03],
    facePos: [0, 1.50, 0.62],
    dist: 1.9,
  };
  if (lArm && rArm) {
    const pL = lArm.getWorldPosition(new THREE.Vector3());
    const pR = rArm.getWorldPosition(new THREE.Vector3());
    const mid = new THREE.Vector3().addVectors(pL, pR).multiplyScalar(0.5);
    const shoulderW = Math.max(pL.distanceTo(pR), 0.05);
    const headPos = head
      ? head.getWorldPosition(new THREE.Vector3())
      : new THREE.Vector3(mid.x, mid.y + shoulderW * 0.45, mid.z);
    const topY = headPos.y + (presenter ? 0.22 : shoulderW * 0.85);
    const bottomY = presenter ? mid.y - shoulderW * 2.1 : mid.y - shoulderW * 2.0;
    const centerY = (topY + bottomY) * 0.5;
    const spanH = topY - bottomY;
    const vTan = Math.tan(THREE.MathUtils.degToRad(35 * 0.5));
    const distV = ((spanH * 0.5) / vTan) * 1.15;
    const distH = ((shoulderW * 3.8 * 0.5) / (vTan * 1.4)) * 1.05;
    const dist = Math.max(distV, distH);
    framing = {
      target: [mid.x, centerY, mid.z],
      frontPos: [mid.x, centerY + shoulderW * 0.04, mid.z + dist],
      faceTarget: [headPos.x, headPos.y + 0.045, headPos.z + 0.04],
      facePos: [headPos.x, headPos.y + 0.05, headPos.z + 0.56],
      dist,
    };
  }

  const rig = {
    isPresenter: presenter,
    chains,
    map,
    rawNames,
    rest,
    restPalmBasis,
    restPalmNormal,
    restPalmOutNormal,
    restElbowFlexDir,
    allRestQuats,
    matchedCount: presenterMapInfo ? presenterMapInfo.matched.length : matchedArmHandCount,
    matchedArmHandCount,
    expectedCount: presenter ? 63 : 36,
    missingBones: presenterMapInfo ? presenterMapInfo.missing : missingBones,
    presenterSigningBones: presenterMapInfo ? presenterMapInfo.resolved : null,
    morphMeshes,
    palmNormalSign,
    forearmTwistSplit,
    materialLog,
    framing,
  };
  scene.userData.__signbridgeRigV4 = rig;
  return rig;
}

function resetRigToRest(rig) {
  if (!rig) return;
  for (const [bone, quat] of rig.allRestQuats.entries()) {
    bone.quaternion.copy(quat);
    bone.updateMatrix();
  }
}

function CameraRig({ target, position, dist, presetKey }) {
  const { camera } = useThree();
  const controlsRef = useRef(null);

  useEffect(() => {
    camera.near = Math.max(dist * 0.02, 0.01);
    camera.far = Math.max(dist * 20, 50);
    camera.position.set(position[0], position[1], position[2]);
    camera.updateProjectionMatrix();
    if (controlsRef.current) {
      controlsRef.current.target.set(target[0], target[1], target[2]);
      controlsRef.current.update();
    }
  }, [camera, position, target, dist, presetKey]);

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enablePan={false}
      minDistance={presetKey === "face" ? 0.25 : dist * 0.4}
      maxDistance={dist * 3.4}
      maxPolarAngle={Math.PI * 0.58}
    />
  );
}

function RiggedSigner({
  scene,
  animations = [],
  rigMeta,
  frames,
  isPlaying,
  speed,
  zSign,
  previewMode,
  clipPlaying,
  clipFrame,
  onClipFrameUpdate,
  expressionWeights,
  activeExpression,
  manualExpressionActive,
  onFrameChange,
  onFramingReady,
  onRigInfo,
}) {
  const frameFloatRef = useRef(0);
  const lastReportedIdxRef = useRef(-1);
  const blendedFrameRef = useRef(new Float32Array(225));
  const mixerRef = useRef(null);
  const clipActionRef = useRef(null);
  const clipTimeRef = useRef(0);
  const lastClipReportedRef = useRef(-1);
  const liveWeightsRef = useRef({});
  const blinkRef = useRef({ nextBlinkAt: 2.2, blinking: false, blinkElapsed: 0 });

  const scratch = useMemo(
    () => ({
      vA: new THREE.Vector3(),
      vB: new THREE.Vector3(),
      vC: new THREE.Vector3(),
      vD: new THREE.Vector3(),
      vE: new THREE.Vector3(),
      v0: new THREE.Vector3(),
      v1: new THREE.Vector3(),
      v2: new THREE.Vector3(),
      v3: new THREE.Vector3(),
      dir: new THREE.Vector3(),
      upperDir: new THREE.Vector3(),
      foreDir: new THREE.Vector3(),
      relaxedDir: new THREE.Vector3(),
      poleDir: new THREE.Vector3(),
      flexTarget: new THREE.Vector3(),
      flexSwung: new THREE.Vector3(),
      cfProj: new THREE.Vector3(),
      mpFwd: new THREE.Vector3(),
      mpSide: new THREE.Vector3(),
      mpPalmOut: new THREE.Vector3(),
      mpCurlAxis: new THREE.Vector3(),
      mpSplayAxis: new THREE.Vector3(),
      mpLocalCurlAxis: new THREE.Vector3(),
      mpCross: new THREE.Vector3(),
      mpThumbInward: new THREE.Vector3(),
      mpThumbCurlAxis: new THREE.Vector3(),
      thumbDirInHand: new THREE.Vector3(),
      clampAxis: new THREE.Vector3(),
      nCur: new THREE.Vector3(),
      nTgt: new THREE.Vector3(),
      nRestSwung: new THREE.Vector3(),
      nCross: new THREE.Vector3(),
      qSwing: new THREE.Quaternion(),
      qTwist: new THREE.Quaternion(),
      qCurl: new THREE.Quaternion(),
      qSplay: new THREE.Quaternion(),
      qDelta: new THREE.Quaternion(),
      qTargetW: new THREE.Quaternion(),
      qTargetL: new THREE.Quaternion(),
      qParentW: new THREE.Quaternion(),
      qParentInv: new THREE.Quaternion(),
      qBasisCur: new THREE.Quaternion(),
      qBasisCurInv: new THREE.Quaternion(),
      qBasisRestInv: new THREE.Quaternion(),
      qTwistLocal: new THREE.Quaternion(),
      qWristRel: new THREE.Quaternion(),
      eWrist: new THREE.Euler(0, 0, 0, "XZY"),
      yAxis: new THREE.Vector3(0, 1, 0),
      basis: {
        y: new THREE.Vector3(),
        xRaw: new THREE.Vector3(),
        z: new THREE.Vector3(),
        x: new THREE.Vector3(),
        mat: new THREE.Matrix4(),
      },
    }),
    []
  );

  const rig = useMemo(() => getOrCaptureRig(scene, scratch.basis, rigMeta), [scene, scratch, rigMeta]);

  // Setup AnimationMixer for embedded clip (Native_M5_Verify) with clean unmount disposal.
  useEffect(() => {
    const verifyClip =
      animations.find((c) => c.name === PREVIEW_CLIP_NAME) || animations[0] || null;
    if (!verifyClip) {
      mixerRef.current = null;
      clipActionRef.current = null;
      return undefined;
    }

    const mixer = new THREE.AnimationMixer(scene);
    const action = mixer.clipAction(verifyClip);
    action.setLoop(THREE.LoopRepeat, Infinity);
    action.clampWhenFinished = false;
    action.enabled = true;
    action.play();
    action.paused = true;
    mixer.setTime(0);

    mixerRef.current = mixer;
    clipActionRef.current = action;
    clipTimeRef.current = 0;

    return () => {
      action.stop();
      mixer.stopAllAction();
      mixer.uncacheRoot(scene);
      mixerRef.current = null;
      clipActionRef.current = null;
      applyExpressionWeights(rig.morphMeshes, null);
      resetRigToRest(rig);
    };
  }, [scene, animations, rig]);

  // Report rig + morph + clip info upward once per model load.
  useEffect(() => {
    const verifyClip =
      animations.find((c) => c.name === PREVIEW_CLIP_NAME) || animations[0] || null;
    const morphSummary = rig.morphMeshes.map((m) => ({
      role: m.role,
      name: m.name,
      count: m.count,
    }));

    onFramingReady?.(rig.framing);
    onRigInfo?.({
      isPresenter: rig.isPresenter,
      matchedCount: rig.matchedCount,
      matchedArmHandCount: rig.matchedArmHandCount,
      expectedCount: rig.expectedCount,
      totalBones: rig.rawNames.length,
      missingCount: rig.missingBones.length,
      morphMeshes: morphSummary,
      clipName: verifyClip?.name || null,
      clipDuration: verifyClip?.duration || 0,
      materialLog: rig.materialLog,
    });

    if (rig.matchedCount === 0) {
      console.warn(
        "[BlenderAvatar3D] No arm/hand bones matched. Sample bone names:",
        rig.rawNames.slice(0, 30)
      );
    } else if (rig.isPresenter) {
      console.info(
        `[BlenderAvatar3D] Presenter rig matched ${rig.matchedCount}/${rig.expectedCount} signing bones (${rig.matchedArmHandCount}/36 arm/hand, ${rig.rawNames.length} total).`,
        {
          missingBones: rig.missingBones,
          morphMeshes: morphSummary,
          clip: verifyClip ? `${verifyClip.name} (${verifyClip.duration.toFixed(3)}s)` : "none",
          materials: rig.materialLog,
        }
      );
    } else {
      console.info(
        `[BlenderAvatar3D] Matched ${rig.matchedCount}/36 arm/hand bones (${rig.rawNames.length} total).`,
        rig.missingBones.length ? { missingBones: rig.missingBones } : "All 36 bones matched!"
      );
    }
  }, [rig, animations, onFramingReady, onRigInfo]);

  // Keep clip scrubber position synced when paused and user jumps to F1/F45/F105 or drags slider.
  useEffect(() => {
    if (!previewMode || clipPlaying || !mixerRef.current || !clipActionRef.current) return;
    const duration = clipActionRef.current.getClip().duration || PREVIEW_MAX_FRAME / BASE_FPS;
    const targetTime = THREE.MathUtils.clamp(clipFrame / BASE_FPS, 0, duration);
    if (Math.abs(targetTime - clipTimeRef.current) > 0.005) {
      clipTimeRef.current = targetTime;
      clipActionRef.current.time = targetTime;
      clipActionRef.current.paused = true;
      mixerRef.current.update(0);
      lastClipReportedRef.current = Math.round(clipFrame);
    }
  }, [previewMode, clipPlaying, clipFrame]);

  // Sync live expression weights immediately when manual Preview controls are used.
  useEffect(() => {
    if (previewMode || manualExpressionActive) {
      applyExpressionWeights(rig.morphMeshes, expressionWeights);
    }
  }, [rig, expressionWeights, previewMode, manualExpressionActive]);

  useEffect(() => {
    frameFloatRef.current = 0;
    lastReportedIdxRef.current = -1;
    if (!previewMode) {
      resetRigToRest(rig);
    }
  }, [frames, previewMode, rig]);

  const aimBoneToDir = (key, targetWorldDir, smooth, refreshParent = false) => {
    const info = rig.rest[key];
    if (!info || !info.hasDir || !info.bone.parent) return;
    const { bone, worldDir, worldQuat } = info;
    scratch.dir.copy(targetWorldDir);
    if (scratch.dir.lengthSq() < 1e-8) return;
    scratch.dir.normalize();

    if (refreshParent) {
      bone.parent.updateWorldMatrix(true, false);
    }
    scratch.qDelta.setFromUnitVectors(worldDir, scratch.dir);
    scratch.qTargetW.multiplyQuaternions(scratch.qDelta, worldQuat);
    bone.parent.getWorldQuaternion(scratch.qParentW);
    scratch.qParentInv.copy(scratch.qParentW).invert();
    scratch.qTargetL.multiplyQuaternions(scratch.qParentInv, scratch.qTargetW);
    if (rig.isPresenter) {
      slerpShortest(bone.quaternion, scratch.qTargetL, smooth);
    } else {
      bone.quaternion.slerp(scratch.qTargetL, smooth);
    }
    bone.updateWorldMatrix(false, false);
  };

  const applyLocalCurl = (key, curlRad, splayRad, smooth) => {
    const info = rig.rest[key];
    if (!info || !info.localCurlAxis) return;
    scratch.qCurl.setFromAxisAngle(info.localCurlAxis, curlRad);
    if (splayRad !== 0 && info.localSplayAxis) {
      scratch.qSplay.setFromAxisAngle(info.localSplayAxis, splayRad);
      scratch.qDelta.multiplyQuaternions(scratch.qSplay, scratch.qCurl);
      scratch.qTargetL.multiplyQuaternions(info.localQuat, scratch.qDelta);
    } else {
      scratch.qTargetL.multiplyQuaternions(info.localQuat, scratch.qCurl);
    }
    if (rig.isPresenter) {
      slerpShortest(info.bone.quaternion, scratch.qTargetL, smooth);
    } else {
      info.bone.quaternion.slerp(scratch.qTargetL, smooth);
    }
    info.bone.updateWorldMatrix(false, false);
  };

  const aimUpperArmWithElbowPole = (key, upperWorldDir, foreWorldDir, restFlexDir, fallbackPole, smooth) => {
    const info = rig.rest[key];
    if (!info || !info.hasDir || !info.bone.parent) return;
    const { bone, worldDir, worldQuat } = info;
    scratch.dir.copy(upperWorldDir);
    if (scratch.dir.lengthSq() < 1e-8) return;
    scratch.dir.normalize();

    bone.parent.updateWorldMatrix(true, false);
    scratch.qSwing.setFromUnitVectors(worldDir, scratch.dir);
    scratch.qDelta.copy(scratch.qSwing);

    if (restFlexDir) {
      scratch.poleDir.set(fallbackPole[0], fallbackPole[1], fallbackPole[2]);
      scratch.poleDir.addScaledVector(scratch.dir, -scratch.poleDir.dot(scratch.dir));
      if (scratch.poleDir.lengthSq() > 1e-4) {
        scratch.poleDir.normalize();
      } else {
        scratch.poleDir.set(0, 0, 1);
      }

      scratch.flexTarget.copy(scratch.poleDir);
      if (foreWorldDir && foreWorldDir.lengthSq() > 1e-6) {
        scratch.cfProj.copy(foreWorldDir).normalize();
        scratch.cfProj.addScaledVector(scratch.dir, -scratch.cfProj.dot(scratch.dir));
        const bendSin = scratch.cfProj.length();
        if (bendSin > 1e-4) {
          scratch.cfProj.divideScalar(bendSin);
          if (scratch.cfProj.dot(scratch.poleDir) > -0.35) {
            const w = THREE.MathUtils.clamp((bendSin - 0.18) / 0.3, 0, 1);
            scratch.flexTarget.copy(scratch.poleDir).multiplyScalar(1 - w).addScaledVector(scratch.cfProj, w);
            if (scratch.flexTarget.lengthSq() > 1e-4) {
              scratch.flexTarget.normalize();
            } else {
              scratch.flexTarget.copy(scratch.poleDir);
            }
          }
        }
      }

      scratch.flexSwung.copy(restFlexDir).applyQuaternion(scratch.qSwing);
      scratch.flexSwung.addScaledVector(scratch.dir, -scratch.flexSwung.dot(scratch.dir));
      if (scratch.flexSwung.lengthSq() > 0.02) {
        scratch.flexSwung.normalize();
        scratch.nCross.crossVectors(scratch.flexSwung, scratch.flexTarget);
        const sinA = scratch.dir.dot(scratch.nCross);
        const cosA = THREE.MathUtils.clamp(scratch.flexSwung.dot(scratch.flexTarget), -1, 1);
        const angle = THREE.MathUtils.clamp(Math.atan2(sinA, cosA), -1.9, 1.9);
        scratch.qTwist.setFromAxisAngle(scratch.dir, angle);
        scratch.qDelta.multiplyQuaternions(scratch.qTwist, scratch.qSwing);
      }
    }

    scratch.qTargetW.multiplyQuaternions(scratch.qDelta, worldQuat);
    bone.parent.getWorldQuaternion(scratch.qParentW);
    scratch.qParentInv.copy(scratch.qParentW).invert();
    scratch.qTargetL.multiplyQuaternions(scratch.qParentInv, scratch.qTargetW);
    if (rig.isPresenter) {
      slerpShortest(bone.quaternion, scratch.qTargetL, smooth);
    } else {
      bone.quaternion.slerp(scratch.qTargetL, smooth);
    }
    bone.updateWorldMatrix(false, false);
  };

  const aimForearmWithTwist = (key, twistKey, targetWorldDir, restNormal, targetNormal, smooth) => {
    const info = rig.rest[key];
    if (!info || !info.hasDir || !info.bone.parent) return;
    const { bone, worldDir, worldQuat } = info;
    scratch.dir.copy(targetWorldDir);
    if (scratch.dir.lengthSq() < 1e-8) return;
    scratch.dir.normalize();

    scratch.qSwing.setFromUnitVectors(worldDir, scratch.dir);
    scratch.qDelta.copy(scratch.qSwing);

    let clampedRoll = 0;
    if (restNormal && targetNormal) {
      scratch.nRestSwung.copy(restNormal).applyQuaternion(scratch.qSwing);
      scratch.nRestSwung.addScaledVector(scratch.dir, -scratch.nRestSwung.dot(scratch.dir));
      scratch.nTgt.copy(targetNormal);
      scratch.nTgt.addScaledVector(scratch.dir, -scratch.nTgt.dot(scratch.dir));

      if (scratch.nRestSwung.lengthSq() > 0.02 && scratch.nTgt.lengthSq() > 0.02) {
        scratch.nRestSwung.normalize();
        scratch.nTgt.normalize();
        scratch.nCross.crossVectors(scratch.nRestSwung, scratch.nTgt);
        const sinA = scratch.dir.dot(scratch.nCross);
        const cosA = THREE.MathUtils.clamp(scratch.nRestSwung.dot(scratch.nTgt), -1, 1);
        const angle = Math.atan2(sinA, cosA);
        clampedRoll = THREE.MathUtils.clamp(angle, -ROM.forearmTwistMax, ROM.forearmTwistMax);
        const primaryShare = rig.isPresenter ? rig.forearmTwistSplit.lowerarm01 : 0.65;
        scratch.qTwist.setFromAxisAngle(scratch.dir, clampedRoll * primaryShare);
        scratch.qDelta.multiplyQuaternions(scratch.qTwist, scratch.qSwing);
      }
    }

    scratch.qTargetW.multiplyQuaternions(scratch.qDelta, worldQuat);
    bone.parent.getWorldQuaternion(scratch.qParentW);
    scratch.qParentInv.copy(scratch.qParentW).invert();
    scratch.qTargetL.multiplyQuaternions(scratch.qParentInv, scratch.qTargetW);
    if (rig.isPresenter) {
      slerpShortest(bone.quaternion, scratch.qTargetL, smooth);
    } else {
      bone.quaternion.slerp(scratch.qTargetL, smooth);
    }
    bone.updateWorldMatrix(false, false);

    // Distribute remaining forearm pronation/supination smoothly onto lowerarm02 (+Y local axis).
    if (rig.isPresenter && twistKey) {
      const twistInfo = rig.rest[twistKey];
      if (twistInfo) {
        scratch.qTwistLocal.setFromAxisAngle(
          scratch.yAxis,
          clampedRoll * rig.forearmTwistSplit.lowerarm02
        );
        scratch.qTargetL.multiplyQuaternions(twistInfo.localQuat, scratch.qTwistLocal);
        slerpShortest(twistInfo.bone.quaternion, scratch.qTargetL, smooth);
        twistInfo.bone.updateWorldMatrix(false, false);
      }
    }
  };

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);

    // Embedded clip preview mode (Native_M5_Verify in Three.js Linear Blend Skinning).
    if (previewMode && mixerRef.current && clipActionRef.current) {
      const action = clipActionRef.current;
      const duration = action.getClip().duration || PREVIEW_MAX_FRAME / BASE_FPS;
      if (clipPlaying) {
        clipTimeRef.current = (clipTimeRef.current + dt * (speed || 1)) % duration;
        action.time = clipTimeRef.current;
        action.paused = true;
        mixerRef.current.update(0);
        const fInt = Math.min(Math.round(clipTimeRef.current * BASE_FPS), PREVIEW_MAX_FRAME);
        if (fInt !== lastClipReportedRef.current) {
          lastClipReportedRef.current = fInt;
          onClipFrameUpdate?.(fInt);
        }
      }
      // Re-apply expression weights cleanly every frame while previewing so clip tracks never clear them.
      applyExpressionWeights(rig.morphMeshes, expressionWeights);
      return;
    }

    const smooth = 1 - Math.exp(-dt * 20);
    const fingerSmooth = 1 - Math.exp(-dt * 16);

    const hasFrames = Array.isArray(frames) && frames.length > 0;
    if (hasFrames && isPlaying && frames.length > 1) {
      frameFloatRef.current =
        (frameFloatRef.current + dt * BASE_FPS * (speed || 1)) % frames.length;
    }

    const idx = hasFrames ? Math.floor(frameFloatRef.current) % frames.length : 0;
    const nextIdx = hasFrames && frames.length > 1 ? (idx + 1) % frames.length : idx;
    const frac = hasFrames ? frameFloatRef.current - Math.floor(frameFloatRef.current) : 0;

    if (hasFrames && idx !== lastReportedIdxRef.current) {
      lastReportedIdxRef.current = idx;
      onFrameChange?.(idx);
    }

    const frame =
      hasFrames && frames[idx].length >= 225
        ? interpolateFrame(
            frames[idx],
            frames[nextIdx] && frames[nextIdx].length >= 225 ? frames[nextIdx] : null,
            frac,
            blendedFrameRef.current
          )
        : null;

    // Smooth live ISL facial expression states + gentle idle blinking on Presenter rig.
    if (rig.isPresenter && rig.morphMeshes.length > 0) {
      if (manualExpressionActive) {
        applyExpressionWeights(rig.morphMeshes, expressionWeights);
      } else {
        const recipe = EXPRESSION_RECIPES[activeExpression] || EXPRESSION_RECIPES.Neutral;
        const cur = liveWeightsRef.current;
        const exprSmooth = 1 - Math.exp(-dt * 8);

        // Gentle idle blink (soft peak 0.86 so eyebrows don't tug harshly during routine blinks).
        const bl = blinkRef.current;
        let blinkWeight = 0;
        if (bl.blinking) {
          bl.blinkElapsed += dt;
          if (bl.blinkElapsed < 0.09) {
            blinkWeight = (bl.blinkElapsed / 0.09) * ROM.idleBlinkPeak;
          } else if (bl.blinkElapsed < 0.23) {
            blinkWeight = (1 - (bl.blinkElapsed - 0.09) / 0.14) * ROM.idleBlinkPeak;
          } else {
            bl.blinking = false;
            bl.blinkElapsed = 0;
            bl.nextBlinkAt = 2.8 + Math.random() * 2.6;
          }
        } else {
          bl.nextBlinkAt -= dt;
          if (bl.nextBlinkAt <= 0) {
            bl.blinking = true;
            bl.blinkElapsed = 0;
          }
        }

        const keys = new Set([...Object.keys(cur), ...Object.keys(recipe), "eyeBlinkLeft", "eyeBlinkRight"]);
        for (const k of keys) {
          let target = recipe[k] ?? 0;
          if (k === "eyeBlinkLeft" || k === "eyeBlinkRight") {
            target = Math.max(target, blinkWeight);
          }
          const prev = cur[k] ?? 0;
          const next = prev + (target - prev) * (k.startsWith("eyeBlink") ? 1 : exprSmooth);
          cur[k] = next < 0.002 ? 0 : next;
        }
        applyExpressionWeights(rig.morphMeshes, cur);
      }
    }

    for (const chain of rig.chains) {
      const handActive = Boolean(frame && isHandActive(frame, chain.handOffset));
      const baseIdx = chain.handOffset / 3;

      const hasPoseArm = Boolean(
        frame &&
          hasVec3(frame, chain.poseShoulder) &&
          hasVec3(frame, chain.poseElbow) &&
          (hasVec3(frame, chain.poseWrist) || handActive)
      );

      let hasBasis = false;
      if (handActive) {
        const pH0 = getVec3(frame, baseIdx, scratch.vA, zSign);
        const pH5 = getVec3(frame, baseIdx + 5, scratch.vB, zSign);
        const pH9 = getVec3(frame, baseIdx + 9, scratch.vC, zSign);
        const pH17 = getVec3(frame, baseIdx + 17, scratch.vD, zSign);
        hasBasis = computeHandBasis(
          pH0,
          pH5,
          pH9,
          pH17,
          scratch.qBasisCur,
          scratch.basis,
          scratch.nCur
        );
      }

      if (hasPoseArm) {
        const wristIdx = hasVec3(frame, chain.poseWrist) ? chain.poseWrist : baseIdx;
        const pShoulder = getVec3(frame, chain.poseShoulder, scratch.vA, zSign);
        const pElbow = getVec3(frame, chain.poseElbow, scratch.vB, zSign);
        const pWrist = getVec3(frame, wristIdx, scratch.vC, zSign);

        scratch.upperDir.subVectors(pElbow, pShoulder);
        scratch.foreDir.subVectors(pWrist, pElbow);

        if (rig.isPresenter && scratch.upperDir.lengthSq() > 1e-6 && scratch.foreDir.lengthSq() > 1e-6) {
          clampElbowForeDir(scratch.upperDir, scratch.foreDir, scratch.clampAxis, scratch.qDelta);
        }

        if (scratch.upperDir.lengthSq() > 1e-6) {
          aimUpperArmWithElbowPole(
            chain.arm,
            scratch.upperDir,
            scratch.foreDir,
            rig.restElbowFlexDir[chain.side],
            chain.elbowPole,
            smooth
          );
        }
        if (scratch.foreDir.lengthSq() > 1e-6) {
          aimForearmWithTwist(
            chain.foreArm,
            chain.foreTwist,
            scratch.foreDir,
            rig.restPalmNormal[chain.side],
            hasBasis ? scratch.nCur : null,
            smooth
          );
        }
      } else {
        scratch.relaxedDir.set(...chain.relaxedUpper);
        scratch.foreDir.set(...chain.relaxedFore);
        aimUpperArmWithElbowPole(
          chain.arm,
          scratch.relaxedDir,
          scratch.foreDir,
          rig.restElbowFlexDir[chain.side],
          chain.elbowPole,
          smooth
        );
        aimBoneToDir(chain.foreArm, scratch.foreDir, smooth);
        if (rig.isPresenter && chain.foreTwist) {
          const tInfo = rig.rest[chain.foreTwist];
          if (tInfo) {
            slerpShortest(tInfo.bone.quaternion, tInfo.localQuat.clone(), smooth * 0.6);
            tInfo.bone.updateWorldMatrix(false, false);
          }
        }
      }

      if (!handActive || !hasBasis) {
        const hRest = rig.rest[chain.hand];
        if (hRest) {
          hRest.bone.quaternion.slerp(hRest.localQuat, smooth * 0.6);
          hRest.bone.updateWorldMatrix(false, false);
        }
        for (const [b1, b2, b3] of chain.fingers) {
          for (const fk of [b1, b2, b3]) {
            const fRest = rig.rest[fk];
            if (fRest) {
              fRest.bone.quaternion.slerp(fRest.localQuat, fingerSmooth * 0.6);
              fRest.bone.updateWorldMatrix(false, false);
            }
          }
        }
        for (const tk of [chain.thumb[0], chain.thumb[1], chain.thumb[2]]) {
          const tRest = rig.rest[tk];
          if (tRest) {
            tRest.bone.quaternion.slerp(tRest.localQuat, fingerSmooth * 0.6);
            tRest.bone.updateWorldMatrix(false, false);
          }
        }
        continue;
      }

      const handInfo = rig.rest[chain.hand];
      const qRestBasis = rig.restPalmBasis[chain.side];
      if (handInfo && handInfo.bone.parent && qRestBasis) {
        scratch.qBasisRestInv.copy(qRestBasis).invert();
        scratch.qDelta.multiplyQuaternions(scratch.qBasisCur, scratch.qBasisRestInv);
        scratch.qTargetW.multiplyQuaternions(scratch.qDelta, handInfo.worldQuat);
        handInfo.bone.parent.getWorldQuaternion(scratch.qParentW);
        scratch.qParentInv.copy(scratch.qParentW).invert();
        scratch.qTargetL.multiplyQuaternions(scratch.qParentInv, scratch.qTargetW);

        if (rig.isPresenter) {
          // Clamp wrist flexion/extension [-55°, +55°], deviation [-25°, +35°], residual twist [-15°, +15°].
          scratch.qWristRel
            .copy(handInfo.localQuat)
            .invert()
            .multiply(scratch.qTargetL);
          scratch.eWrist.setFromQuaternion(scratch.qWristRel, "XZY");
          scratch.eWrist.x = THREE.MathUtils.clamp(scratch.eWrist.x, ROM.wristFlexMin, ROM.wristFlexMax);
          scratch.eWrist.z = THREE.MathUtils.clamp(scratch.eWrist.z, ROM.wristDevMin, ROM.wristDevMax);
          scratch.eWrist.y = THREE.MathUtils.clamp(
            scratch.eWrist.y,
            -ROM.wristResidTwistMax,
            ROM.wristResidTwistMax
          );
          scratch.qWristRel.setFromEuler(scratch.eWrist);
          scratch.qTargetL.multiplyQuaternions(handInfo.localQuat, scratch.qWristRel);
          slerpShortest(handInfo.bone.quaternion, scratch.qTargetL, smooth);
        } else {
          handInfo.bone.quaternion.slerp(scratch.qTargetL, smooth);
        }
        handInfo.bone.updateWorldMatrix(false, false);
      }

      const pH0 = getVec3(frame, baseIdx, scratch.vA, zSign);
      const pH5 = getVec3(frame, baseIdx + 5, scratch.vB, zSign);
      const pH9 = getVec3(frame, baseIdx + 9, scratch.vC, zSign);
      const pH17 = getVec3(frame, baseIdx + 17, scratch.vD, zSign);

      scratch.mpFwd.subVectors(pH9, pH0);
      scratch.mpSide.subVectors(pH17, pH5);
      if (scratch.mpFwd.lengthSq() < 1e-8 || scratch.mpSide.lengthSq() < 1e-8) continue;
      scratch.mpFwd.normalize();
      scratch.mpSide.normalize();
      scratch.mpPalmOut.copy(scratch.nCur);
      if (chain.side === "left") scratch.mpPalmOut.negate();
      scratch.mpCurlAxis.crossVectors(scratch.mpFwd, scratch.mpPalmOut);
      if (scratch.mpCurlAxis.lengthSq() < 1e-8) continue;
      scratch.mpCurlAxis.normalize();
      scratch.mpSplayAxis.crossVectors(scratch.mpFwd, scratch.mpCurlAxis).normalize();
      scratch.mpThumbInward
        .copy(scratch.mpSide)
        .multiplyScalar(0.65)
        .addScaledVector(scratch.mpPalmOut, 0.76)
        .normalize();

      for (const [b1, b2, b3, , i0, i1, i2, i3] of chain.fingers) {
        const j0 = getVec3(frame, baseIdx + i0, scratch.vB, zSign);
        const j1 = getVec3(frame, baseIdx + i1, scratch.vC, zSign);
        const j2 = getVec3(frame, baseIdx + i2, scratch.vD, zSign);
        const j3 = getVec3(frame, baseIdx + i3, scratch.vE, zSign);

        scratch.v0.subVectors(j0, pH0);
        scratch.v1.subVectors(j1, j0);
        scratch.v2.subVectors(j2, j1);
        scratch.v3.subVectors(j3, j2);
        if (
          scratch.v0.lengthSq() < 1e-8 ||
          scratch.v1.lengthSq() < 1e-8 ||
          scratch.v2.lengthSq() < 1e-8 ||
          scratch.v3.lengthSq() < 1e-8
        ) {
          continue;
        }
        scratch.v0.normalize();
        scratch.v1.normalize();
        scratch.v2.normalize();
        scratch.v3.normalize();

        let curl1 = Math.atan2(scratch.v1.dot(scratch.mpPalmOut), scratch.v1.dot(scratch.mpFwd));
        curl1 = THREE.MathUtils.clamp(
          curl1,
          rig.isPresenter ? ROM.mcpMin : -0.18,
          rig.isPresenter ? ROM.mcpMax : 1.65
        );

        const sp1 = Math.atan2(scratch.v1.dot(scratch.mpCurlAxis), scratch.v1.dot(scratch.mpFwd));
        const sp0 = Math.atan2(scratch.v0.dot(scratch.mpCurlAxis), scratch.v0.dot(scratch.mpFwd));
        const fistFade = THREE.MathUtils.clamp(1 - Math.max(0, curl1 - 0.65) / 0.85, 0.15, 1);
        const splay = THREE.MathUtils.clamp(wrapAngleRad(sp1 - sp0) * fistFade, -0.36, 0.36);

        scratch.qSplay.setFromAxisAngle(scratch.mpSplayAxis, splay);
        scratch.mpLocalCurlAxis.copy(scratch.mpCurlAxis).applyQuaternion(scratch.qSplay);

        scratch.mpCross.crossVectors(scratch.v1, scratch.v2);
        const curl2 = THREE.MathUtils.clamp(
          Math.atan2(scratch.mpCross.dot(scratch.mpLocalCurlAxis), scratch.v1.dot(scratch.v2)),
          rig.isPresenter ? ROM.pipMin : 0,
          rig.isPresenter ? ROM.pipMax : 1.85
        );
        scratch.mpCross.crossVectors(scratch.v2, scratch.v3);
        const curl3Raw = THREE.MathUtils.clamp(
          Math.atan2(scratch.mpCross.dot(scratch.mpLocalCurlAxis), scratch.v2.dot(scratch.v3)),
          rig.isPresenter ? ROM.dipMin : 0,
          rig.isPresenter ? ROM.dipMax : 1.45
        );
        const curl3 = THREE.MathUtils.clamp(
          0.65 * curl3Raw + 0.35 * Math.min(curl2 * 0.65, 1.15),
          rig.isPresenter ? ROM.dipMin : 0,
          rig.isPresenter ? ROM.dipMax : 1.45
        );

        applyLocalCurl(b1, curl1, splay, fingerSmooth);
        applyLocalCurl(b2, curl2, 0, fingerSmooth);
        applyLocalCurl(b3, curl3, 0, fingerSmooth);
      }

      const [tb1, tb2, tb3, , ti0, ti1, ti2, ti3] = chain.thumb;
      const tj0 = getVec3(frame, baseIdx + ti0, scratch.vB, zSign);
      const tj1 = getVec3(frame, baseIdx + ti1, scratch.vC, zSign);
      const tj2 = getVec3(frame, baseIdx + ti2, scratch.vD, zSign);
      const tj3 = getVec3(frame, baseIdx + ti3, scratch.vE, zSign);

      scratch.v1.subVectors(tj1, tj0);
      scratch.v2.subVectors(tj2, tj1);
      scratch.v3.subVectors(tj3, tj2);
      if (
        scratch.v1.lengthSq() > 1e-8 &&
        scratch.v2.lengthSq() > 1e-8 &&
        scratch.v3.lengthSq() > 1e-8
      ) {
        scratch.v1.normalize();
        scratch.v2.normalize();
        scratch.v3.normalize();

        const t1Info = rig.rest[tb1];
        if (t1Info && t1Info.thumbRestInHand && qRestBasis) {
          scratch.qBasisCurInv.copy(scratch.qBasisCur).invert();
          scratch.thumbDirInHand.copy(scratch.v1).applyQuaternion(scratch.qBasisCurInv).normalize();
          scratch.qSwing.setFromUnitVectors(t1Info.thumbRestInHand, scratch.thumbDirInHand);
          clampQuatAngle(scratch.qSwing, 1.22, scratch.clampAxis);
          scratch.qBasisRestInv.copy(qRestBasis).invert();
          scratch.qDelta
            .multiplyQuaternions(qRestBasis, scratch.qSwing)
            .multiply(scratch.qBasisRestInv);
          scratch.qParentInv.copy(t1Info.worldQuat).invert();
          scratch.qTargetL
            .multiplyQuaternions(scratch.qParentInv, scratch.qDelta)
            .multiply(t1Info.worldQuat);
          scratch.qTargetW.multiplyQuaternions(t1Info.localQuat, scratch.qTargetL);
          if (rig.isPresenter) {
            slerpShortest(t1Info.bone.quaternion, scratch.qTargetW, fingerSmooth);
          } else {
            t1Info.bone.quaternion.slerp(scratch.qTargetW, fingerSmooth);
          }
          t1Info.bone.updateWorldMatrix(false, false);
        }

        scratch.mpThumbCurlAxis.crossVectors(scratch.v1, scratch.mpThumbInward);
        if (scratch.mpThumbCurlAxis.lengthSq() > 1e-6) {
          scratch.mpThumbCurlAxis.normalize();
          scratch.mpCross.crossVectors(scratch.v1, scratch.v2);
          const tCurl2 = THREE.MathUtils.clamp(
            Math.atan2(scratch.mpCross.dot(scratch.mpThumbCurlAxis), scratch.v1.dot(scratch.v2)),
            0,
            rig.isPresenter ? ROM.thumbMcpMax : 1.25
          );
          scratch.mpCross.crossVectors(scratch.v2, scratch.v3);
          const tCurl3 = THREE.MathUtils.clamp(
            Math.atan2(scratch.mpCross.dot(scratch.mpThumbCurlAxis), scratch.v2.dot(scratch.v3)),
            0,
            rig.isPresenter ? ROM.thumbIpMax : 1.4
          );
          applyLocalCurl(tb2, tCurl2, 0, fingerSmooth);
          applyLocalCurl(tb3, tCurl3, 0, fingerSmooth);
        }
      }
    }
  });

  return <primitive object={scene} />;
}

function FbxSignerModel({ modelUrl, ...props }) {
  const fbx = useLoader(FBXLoader, modelUrl);
  return <RiggedSigner scene={fbx} animations={fbx.animations || []} {...props} />;
}

function GltfSignerModel({ modelUrl, ...props }) {
  const { scene, animations } = useGLTF(modelUrl);
  return <RiggedSigner scene={scene} animations={animations || []} {...props} />;
}

export default function BlenderAvatar3D({
  frames = [],
  signLabel = "",
  expression,
  isPlaying = true,
  speed = 1,
  onFrameChange,
  hideLabel = false,
  modelUrl,
}) {
  const [selectedModel, setSelectedModel] = useState("presenter");
  const [rigMeta, setRigMeta] = useState(null);
  const [view, setView] = useState("front");
  const [zSign, setZSign] = useState(-1);
  const [bgMode, setBgMode] = useState("classroom");
  const [previewOpen, setPreviewOpen] = useState(false);
  const [previewMode, setPreviewMode] = useState(false);
  const [clipPlaying, setClipPlaying] = useState(false);
  const [clipFrame, setClipFrame] = useState(0);
  const [expressionWeights, setExpressionWeights] = useState(EXPRESSION_DEFAULT);
  const [manualExpressionActive, setManualExpressionActive] = useState(false);
  const [framing, setFraming] = useState({
    target: [0, 1.18, 0],
    frontPos: [0, 1.18, 1.9],
    faceTarget: [0, 1.49, 0.03],
    facePos: [0, 1.50, 0.62],
    dist: 1.9,
  });
  const [rigInfo, setRigInfo] = useState(null);

  const activeModelUrl =
    modelUrl || (selectedModel === "legacy" ? LEGACY_MODEL_URL : PRESENTER_MODEL_URL);
  const isFbx = activeModelUrl.toLowerCase().endsWith(".fbx");
  const isPresenterUrl = activeModelUrl === PRESENTER_MODEL_URL;
  const activeExpression = useMemo(
    () => expression || inferExpressionFromSign(signLabel),
    [expression, signLabel]
  );

  // Fetch rig metadata JSON for presenter model (with inline fallback if unreachable).
  useEffect(() => {
    if (!isPresenterUrl) return undefined;
    let cancelled = false;
    fetch(PRESENTER_META_URL)
      .then((res) => (res.ok ? res.json() : null))
      .then((json) => {
        if (!cancelled && json) setRigMeta(json);
      })
      .catch(() => {
        if (!cancelled) setRigMeta(null);
      });
    return () => {
      cancelled = true;
    };
  }, [isPresenterUrl]);

  // Switch out of clip preview automatically when new live sign frames arrive.
  useEffect(() => {
    if (frames && frames.length > 0 && previewMode && !previewOpen) {
      setPreviewMode(false);
      setClipPlaying(false);
    }
  }, [frames, previewMode, previewOpen]);

  const handleSelectModel = useCallback((nextModel) => {
    setSelectedModel(nextModel);
    if (nextModel !== "presenter") {
      setPreviewOpen(false);
      setPreviewMode(false);
      setClipPlaying(false);
      setExpressionWeights(EXPRESSION_DEFAULT);
      setManualExpressionActive(false);
      setView((v) => (v === "face" ? "front" : v));
    }
  }, []);

  const handleJumpFrame = useCallback((fIdx) => {
    setPreviewMode(true);
    setClipPlaying(false);
    setClipFrame(fIdx);
  }, []);

  const handleToggleClipPlay = useCallback(() => {
    setPreviewMode(true);
    setClipPlaying((p) => !p);
  }, []);

  const handleApplyPreset = useCallback((preset) => {
    if (preset === "neutral") {
      setExpressionWeights(EXPRESSION_DEFAULT);
      setManualExpressionActive(false);
    } else if (preset === "browBlink") {
      setExpressionWeights({
        browInnerUp: 1,
        browDownLeft: 0,
        browDownRight: 0,
        eyeBlinkLeft: 1,
      });
      setManualExpressionActive(true);
    } else if (preset === "furrow") {
      setExpressionWeights({
        browInnerUp: 0,
        browDownLeft: 1,
        browDownRight: 1,
        eyeBlinkLeft: 0,
      });
      setManualExpressionActive(true);
    }
  }, []);

  const cameraTarget = useMemo(() => {
    if (view === "face" && framing.faceTarget) {
      const [fx, fy, fz] = framing.faceTarget;
      // Shift target slightly right when Preview drawer is open so face clears the bottom-right panel.
      return previewOpen ? [fx + 0.085, fy - 0.015, fz] : [fx, fy, fz];
    }
    return framing.target;
  }, [framing, view, previewOpen]);

  const cameraPos = useMemo(() => {
    if (view === "face" && framing.facePos) {
      const [fx, fy, fz] = framing.facePos;
      return previewOpen ? [fx + 0.085, fy - 0.01, fz + 0.16] : [fx, fy, fz];
    }
    const [tx, , tz] = framing.target;
    const [fx, fy, fz] = framing.frontPos;
    const dist = Math.max(framing.dist, fz - tz, 0.25);
    if (view === "threeQuarter") {
      return [tx + dist * 0.58, fy + dist * 0.04, tz + dist * 0.82];
    }
    return [fx, fy, fz];
  }, [framing, view, previewOpen]);

  const gridSize = Math.max(framing.dist * 2.4, 3.2);
  const gridZ = framing.target[2] - Math.max(framing.dist * 0.45, 0.55);
  const hasEmbeddedClip = Boolean(rigInfo?.clipName);
  const hasMorphs = Boolean(rigInfo?.morphMeshes?.length);

  return (
    <div
      className={`relative w-full h-[380px] rounded-2xl overflow-hidden border border-slate-200 ${
        bgMode === "grid"
          ? "bg-gradient-to-b from-slate-100 via-slate-50 to-slate-200/70"
          : "bg-slate-200"
      }`}
    >
      {bgMode === "classroom" && (
        <>
          <div
            aria-hidden="true"
            className="absolute inset-0 z-0 pointer-events-none"
            style={{
              backgroundImage: "url('/backgrounds/learning-center.jpg')",
              backgroundSize: "cover",
              backgroundPosition: "center 40%",
              filter: "brightness(0.96)",
            }}
          />
          <div
            aria-hidden="true"
            className="absolute inset-0 z-0 pointer-events-none bg-gradient-to-b from-slate-900/10 via-slate-900/16 to-slate-900/22"
          />
        </>
      )}

      <div className="relative z-10 w-full h-full">
        <ModelErrorBoundary modelUrl={activeModelUrl} resetKey={activeModelUrl}>
          <Canvas
            dpr={[1, 2]}
            gl={{ alpha: true, antialias: true }}
            camera={{ fov: 35, near: 0.05, far: 1000, position: cameraPos }}
            onCreated={({ gl, scene }) => {
              gl.setClearColor(0x000000, 0);
              scene.background = null;
            }}
          >
            <hemisphereLight args={["#f8fafc", "#cbd5e1", 1.05]} />
            <directionalLight position={[1.8, 3.0, 2.8]} intensity={1.45} />
            <directionalLight position={[-2.0, 1.6, 1.4]} intensity={0.55} />
            <directionalLight position={[0, 2.0, -2.5]} intensity={0.55} />

            {bgMode === "grid" && (
              <gridHelper
                args={[gridSize, 16, "#cbd5e1", "#e2e8f0"]}
                rotation={[Math.PI / 2, 0, 0]}
                position={[framing.target[0], framing.target[1], gridZ]}
              />
            )}

            <Suspense fallback={null}>
              {isFbx ? (
                <FbxSignerModel
                  key={activeModelUrl}
                  modelUrl={activeModelUrl}
                  rigMeta={rigMeta}
                  frames={frames}
                  isPlaying={isPlaying}
                  speed={speed}
                  zSign={zSign}
                  previewMode={previewMode}
                  clipPlaying={clipPlaying}
                  clipFrame={clipFrame}
                  onClipFrameUpdate={setClipFrame}
                  expressionWeights={expressionWeights}
                  activeExpression={activeExpression}
                  manualExpressionActive={manualExpressionActive}
                  onFrameChange={onFrameChange}
                  onFramingReady={setFraming}
                  onRigInfo={setRigInfo}
                />
              ) : (
                <GltfSignerModel
                  key={activeModelUrl}
                  modelUrl={activeModelUrl}
                  rigMeta={rigMeta}
                  frames={frames}
                  isPlaying={isPlaying}
                  speed={speed}
                  zSign={zSign}
                  previewMode={previewMode}
                  clipPlaying={clipPlaying}
                  clipFrame={clipFrame}
                  onClipFrameUpdate={setClipFrame}
                  expressionWeights={expressionWeights}
                  activeExpression={activeExpression}
                  manualExpressionActive={manualExpressionActive}
                  onFrameChange={onFrameChange}
                  onFramingReady={setFraming}
                  onRigInfo={setRigInfo}
                />
              )}
            </Suspense>

            <CameraRig
              target={cameraTarget}
              position={cameraPos}
              dist={framing.dist}
              presetKey={view}
            />
          </Canvas>
        </ModelErrorBoundary>
      </div>

      {/* Top-right viewport controls */}
      <div className="absolute top-3 right-3 z-20 flex flex-wrap items-center justify-end gap-1 max-w-[calc(100%-24px)] bg-white/80 backdrop-blur-md p-1 rounded-xl border border-white/60 shadow-xs">
        {!modelUrl && (
          <>
            <button
              type="button"
              onClick={() => handleSelectModel("presenter")}
              className={`px-2 py-1 rounded-lg text-[11px] font-medium transition cursor-pointer ${
                selectedModel === "presenter"
                  ? "bg-teal-700 text-white"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Presenter
            </button>
            <button
              type="button"
              onClick={() => handleSelectModel("legacy")}
              className={`px-2 py-1 rounded-lg text-[11px] font-medium transition cursor-pointer ${
                selectedModel === "legacy"
                  ? "bg-teal-700 text-white"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Legacy
            </button>
            <span className="w-px h-4 bg-slate-300/80 mx-0.5" aria-hidden="true" />
          </>
        )}
        <button
          type="button"
          onClick={() => setBgMode("classroom")}
          className={`px-2 py-1 rounded-lg text-[11px] font-medium transition cursor-pointer ${
            bgMode === "classroom"
              ? "bg-slate-900 text-white"
              : "text-slate-600 hover:text-slate-900"
          }`}
        >
          Classroom
        </button>
        <button
          type="button"
          onClick={() => setBgMode("grid")}
          className={`px-2 py-1 rounded-lg text-[11px] font-medium transition cursor-pointer ${
            bgMode === "grid"
              ? "bg-slate-900 text-white"
              : "text-slate-600 hover:text-slate-900"
          }`}
        >
          Grid
        </button>
        <span className="w-px h-4 bg-slate-300/80 mx-0.5" aria-hidden="true" />
        <button
          type="button"
          onClick={() => setView("front")}
          className={`px-2 py-1 rounded-lg text-[11px] font-medium transition cursor-pointer ${
            view === "front" ? "bg-teal-600 text-white" : "text-slate-600 hover:text-slate-900"
          }`}
        >
          Front
        </button>
        <button
          type="button"
          onClick={() => setView("threeQuarter")}
          className={`px-2 py-1 rounded-lg text-[11px] font-medium transition cursor-pointer ${
            view === "threeQuarter"
              ? "bg-teal-600 text-white"
              : "text-slate-600 hover:text-slate-900"
          }`}
        >
          3/4 View
        </button>
        {isPresenterUrl && (
          <button
            type="button"
            onClick={() => setView("face")}
            className={`px-2 py-1 rounded-lg text-[11px] font-medium transition cursor-pointer ${
              view === "face" ? "bg-teal-600 text-white" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Face
          </button>
        )}
        <button
          type="button"
          onClick={() => setZSign((s) => (s === -1 ? 1 : -1))}
          title="Temporary diagnostic toggle to check Z depth direction"
          className={`px-2 py-1 rounded-lg text-[11px] font-medium transition cursor-pointer ${
            zSign === 1 ? "bg-amber-500 text-white" : "text-slate-600 hover:text-slate-900"
          }`}
        >
          {zSign === -1 ? "Z: std" : "Z: flip"}
        </button>
        {(hasEmbeddedClip || hasMorphs) && (
          <>
            <span className="w-px h-4 bg-slate-300/80 mx-0.5" aria-hidden="true" />
            <button
              type="button"
              onClick={() => setPreviewOpen((o) => !o)}
              className={`px-2 py-1 rounded-lg text-[11px] font-medium transition cursor-pointer ${
                previewOpen
                  ? "bg-indigo-600 text-white"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Preview
            </button>
          </>
        )}
      </div>

      {/* Compact non-intrusive Preview drawer for Native_M5_Verify & brow/blink sync */}
      {previewOpen && (hasEmbeddedClip || hasMorphs) && (
        <div className="absolute bottom-3 right-3 z-20 w-[258px] max-w-[calc(100%-24px)] p-2 rounded-xl bg-white/90 backdrop-blur-md border border-slate-200/90 shadow-md text-[11px] text-slate-800 space-y-2">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-slate-900">
              {hasEmbeddedClip ? `Clip: ${rigInfo.clipName}` : "Preview Controls"}
            </span>
            <div className="flex items-center gap-1.5">
              {hasEmbeddedClip && (
                <span className="text-[10px] text-slate-500 tabular-nums">
                  F{clipFrame + 1} / {(clipFrame / BASE_FPS).toFixed(2)}s
                </span>
              )}
              <button
                type="button"
                onClick={() => setPreviewOpen(false)}
                aria-label="Collapse preview drawer"
                className="w-5 h-5 flex items-center justify-center rounded-md text-slate-500 hover:bg-slate-200/70 hover:text-slate-900 cursor-pointer leading-none"
              >
                ×
              </button>
            </div>
          </div>
          {hasEmbeddedClip && (
            <div className="space-y-1.5">
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={handleToggleClipPlay}
                  className={`px-2 py-1 rounded-md font-medium cursor-pointer transition ${
                    previewMode && clipPlaying
                      ? "bg-slate-900 text-white"
                      : "bg-indigo-600 text-white hover:bg-indigo-700"
                  }`}
                >
                  {previewMode && clipPlaying ? "Pause" : "Play"}
                </button>
                <button
                  type="button"
                  onClick={() => handleJumpFrame(0)}
                  className={`px-1.5 py-1 rounded-md border cursor-pointer ${
                    previewMode && clipFrame === 0
                      ? "bg-teal-600 text-white border-teal-600"
                      : "bg-white border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  F1
                </button>
                <button
                  type="button"
                  onClick={() => handleJumpFrame(44)}
                  className={`px-1.5 py-1 rounded-md border cursor-pointer ${
                    previewMode && clipFrame === 44
                      ? "bg-teal-600 text-white border-teal-600"
                      : "bg-white border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  F45
                </button>
                <button
                  type="button"
                  onClick={() => handleJumpFrame(PREVIEW_MAX_FRAME)}
                  className={`px-1.5 py-1 rounded-md border cursor-pointer ${
                    previewMode && clipFrame === PREVIEW_MAX_FRAME
                      ? "bg-teal-600 text-white border-teal-600"
                      : "bg-white border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  F105
                </button>
                {previewMode && (
                  <button
                    type="button"
                    onClick={() => {
                      setPreviewMode(false);
                      setClipPlaying(false);
                    }}
                    className="ml-auto px-1.5 py-1 rounded-md border border-slate-200 bg-white text-slate-600 hover:text-slate-900 cursor-pointer"
                  >
                    Live
                  </button>
                )}
              </div>
              <input
                type="range"
                min={0}
                max={PREVIEW_MAX_FRAME}
                step={1}
                value={clipFrame}
                onChange={(e) => handleJumpFrame(Number(e.target.value))}
                className="w-full accent-teal-600 cursor-pointer"
                aria-label="Scrub Native_M5_Verify frame"
              />
            </div>
          )}

          {hasMorphs && (
            <div className="pt-1.5 border-t border-slate-200 space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-900">Face Morph Sync</span>
                <span className="text-[10px] text-slate-500">
                  {rigInfo.morphMeshes.map((m) => `${m.role}:${m.count}`).join(" · ")}
                </span>
              </div>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => handleApplyPreset("neutral")}
                  className="px-1.5 py-0.5 rounded-md border border-slate-200 bg-white hover:bg-slate-50 cursor-pointer"
                >
                  Neutral
                </button>
                <button
                  type="button"
                  onClick={() => handleApplyPreset("browBlink")}
                  className="px-1.5 py-0.5 rounded-md border border-indigo-200 bg-indigo-50 text-indigo-800 hover:bg-indigo-100 cursor-pointer"
                >
                  Brow+Blink
                </button>
                <button
                  type="button"
                  onClick={() => handleApplyPreset("furrow")}
                  className="px-1.5 py-0.5 rounded-md border border-slate-200 bg-white hover:bg-slate-50 cursor-pointer"
                >
                  Furrow
                </button>
              </div>
              {[
                { key: "browInnerUp", label: "browInnerUp" },
                { key: "browDownLeft", label: "browDownLeft" },
                { key: "eyeBlinkLeft", label: "eyeBlinkLeft" },
              ].map((ctrl) => (
                <label key={ctrl.key} className="flex items-center gap-2">
                  <span className="w-[82px] text-[10px] text-slate-600 truncate">
                    {ctrl.label}
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={expressionWeights[ctrl.key] ?? 0}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      setManualExpressionActive(true);
                      setExpressionWeights((prev) => ({
                        ...prev,
                        [ctrl.key]: val,
                      }));
                    }}
                    className="flex-1 accent-indigo-600 cursor-pointer"
                  />
                  <span className="w-7 text-right text-[10px] tabular-nums text-slate-500">
                    {(expressionWeights[ctrl.key] ?? 0).toFixed(2)}
                  </span>
                </label>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Bottom-left non-overlapping status & sign label stack */}
      <div className="absolute bottom-3 left-3 z-20 flex flex-col items-start gap-1.5 pointer-events-none">
        {rigInfo && rigInfo.matchedCount > 0 && (
          <div className="px-2 py-0.5 rounded-lg bg-white/80 backdrop-blur-md border border-white/60 text-[10px] font-medium text-slate-700 shadow-xs">
            {rigInfo.isPresenter
              ? `Presenter · ${rigInfo.matchedCount}/${rigInfo.expectedCount} bones · ${
                  previewMode
                    ? "Clip"
                    : manualExpressionActive
                      ? "Manual Expr"
                      : `Live: ${activeExpression}`
                }`
              : `Legacy · ${rigInfo.matchedCount}/36 bones`}
          </div>
        )}
        {!hideLabel && signLabel && (
          <div className="px-3 py-1 rounded-xl bg-slate-900/75 text-white text-xs font-semibold backdrop-blur-md border border-white/10 shadow-xs">
            {signLabel}
          </div>
        )}
      </div>

      {rigInfo && rigInfo.matchedCount === 0 && (
        <div className="absolute top-3 left-3 z-20 max-w-[260px] px-2.5 py-1.5 rounded-xl bg-amber-50/90 backdrop-blur-md border border-amber-300 text-[11px] text-amber-900 shadow-xs">
          No arm/hand bone names matched ({rigInfo.totalBones} bones found). Check the browser console for bone names.
        </div>
      )}
    </div>
  );
}

import { Component, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useLoader, useThree } from "@react-three/fiber";
import { OrbitControls, useGLTF } from "@react-three/drei";
import { FBXLoader } from "three/examples/jsm/loaders/FBXLoader.js";
import * as THREE from "three";

const DEFAULT_MODEL_URL = "/models/signer.glb";
const BASE_FPS = 24;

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
  return name.toLowerCase().replace(/^mixamorig\d*[:_]?/, "").replace(/[:_\s]/g, "");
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

// Smoothly interpolate between consecutive 225-float frames without blending
// an active pose/hand block toward zero when tracking drops on one side.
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

// Right-handed orthonormal basis from wrist, index MCP, middle MCP, pinky MCP.
// Column 2 (outNormal) is (index-pinky) x (middle-wrist):
// points OUT of the palm on the right hand and OUT of the back on the left hand.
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

const ARM_CHAINS = [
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

function getOrCaptureRig(scene, basisScratch) {
  if (scene.userData.__signbridgeRigV3) {
    return scene.userData.__signbridgeRigV3;
  }

  scene.updateMatrixWorld(true);
  scene.traverse((obj) => {
    if (obj.isMesh) {
      obj.frustumCulled = false;
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const mat of mats) {
        if (mat && mat.isMeshPhongMaterial && (mat.shininess ?? 0) > 14) {
          mat.shininess = 12;
          mat.needsUpdate = true;
        }
      }
    }
  });

  const { map, rawNames } = buildBoneMap(scene);
  const rest = {};
  const restPalmBasis = {};
  const restPalmNormal = {};
  const restPalmOutNormal = {};
  const restElbowFlexDir = {};
  const missingBones = [];
  let matchedCount = 0;

  const recordBone = (key, childKey, parentFallbackKey) => {
    const bone = map[key];
    if (!bone) {
      missingBones.push(key);
      return;
    }
    matchedCount += 1;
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

  for (const chain of ARM_CHAINS) {
    recordBone(chain.arm, chain.foreArm);
    recordBone(chain.foreArm, chain.hand);
    recordBone(chain.hand, chain.fingers[1][0]); // middle1

    const bW = map[chain.hand];
    const bI = map[chain.fingers[0][0]]; // index1
    const bM = map[chain.fingers[1][0]]; // middle1
    const bP = map[chain.fingers[3][0]]; // pinky1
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
        // Outward palm normal: negate for the left hand so both hands curl INTO the palm.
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

    // Bone-local 1-DOF curl & splay axes for the 4 fingers (prevents axial twist).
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

    // Rest thumb direction and curl axis relative to the hand basis.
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

  // Head-to-hip framing with horizontal margin so bent elbows and resting hands stay in view.
  const lArm = map.leftarm;
  const rArm = map.rightarm;
  const head = map.head || map.neck;
  let framing = { target: [0, 1.25, 0], frontPos: [0, 1.25, 1.8], dist: 1.8 };
  if (lArm && rArm) {
    const pL = lArm.getWorldPosition(new THREE.Vector3());
    const pR = rArm.getWorldPosition(new THREE.Vector3());
    const mid = new THREE.Vector3().addVectors(pL, pR).multiplyScalar(0.5);
    const shoulderW = Math.max(pL.distanceTo(pR), 0.05);
    const headY = head ? head.getWorldPosition(new THREE.Vector3()).y : mid.y + shoulderW * 0.45;
    const topY = headY + shoulderW * 0.85;
    const bottomY = mid.y - shoulderW * 2.0;
    const centerY = (topY + bottomY) * 0.5;
    const spanH = topY - bottomY;
    const vTan = Math.tan(THREE.MathUtils.degToRad(35 * 0.5));
    const distV = (spanH * 0.5 / vTan) * 1.15;
    const distH = (shoulderW * 3.8 * 0.5 / (vTan * 1.4)) * 1.05;
    const dist = Math.max(distV, distH);
    framing = {
      target: [mid.x, centerY, mid.z],
      frontPos: [mid.x, centerY + shoulderW * 0.04, mid.z + dist],
      dist,
    };
  }

  const rig = {
    map,
    rawNames,
    rest,
    restPalmBasis,
    restPalmNormal,
    restPalmOutNormal,
    restElbowFlexDir,
    matchedCount,
    missingBones,
    framing,
  };
  scene.userData.__signbridgeRigV3 = rig;
  return rig;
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
      minDistance={dist * 0.45}
      maxDistance={dist * 3.2}
      maxPolarAngle={Math.PI * 0.58}
    />
  );
}

function RiggedSigner({
  scene,
  frames,
  isPlaying,
  speed,
  zSign,
  onFrameChange,
  onFramingReady,
  onRigInfo,
}) {
  const frameFloatRef = useRef(0);
  const lastReportedIdxRef = useRef(-1);
  const blendedFrameRef = useRef(new Float32Array(225));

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

  const rig = useMemo(() => getOrCaptureRig(scene, scratch.basis), [scene, scratch]);

  useEffect(() => {
    onFramingReady?.(rig.framing);
    onRigInfo?.({
      matchedCount: rig.matchedCount,
      totalBones: rig.rawNames.length,
      missingCount: rig.missingBones.length,
    });
    if (rig.matchedCount === 0) {
      console.warn(
        "[BlenderAvatar3D] No arm/hand bones matched. Sample bone names:",
        rig.rawNames.slice(0, 30)
      );
    } else {
      console.info(
        `[BlenderAvatar3D] Matched ${rig.matchedCount}/36 arm/hand bones (${rig.rawNames.length} total).`,
        rig.missingBones.length ? { missingBones: rig.missingBones } : "All 36 bones matched!"
      );
    }
  }, [rig, onFramingReady, onRigInfo]);

  useEffect(() => {
    frameFloatRef.current = 0;
    lastReportedIdxRef.current = -1;
  }, [frames]);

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
    bone.quaternion.slerp(scratch.qTargetL, smooth);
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
    info.bone.quaternion.slerp(scratch.qTargetL, smooth);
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
    bone.quaternion.slerp(scratch.qTargetL, smooth);
    bone.updateWorldMatrix(false, false);
  };

  const aimForearmWithTwist = (key, targetWorldDir, restNormal, targetNormal, smooth) => {
    const info = rig.rest[key];
    if (!info || !info.hasDir || !info.bone.parent) return;
    const { bone, worldDir, worldQuat } = info;
    scratch.dir.copy(targetWorldDir);
    if (scratch.dir.lengthSq() < 1e-8) return;
    scratch.dir.normalize();

    scratch.qSwing.setFromUnitVectors(worldDir, scratch.dir);
    scratch.qDelta.copy(scratch.qSwing);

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
        scratch.qTwist.setFromAxisAngle(scratch.dir, angle * 0.65);
        scratch.qDelta.multiplyQuaternions(scratch.qTwist, scratch.qSwing);
      }
    }

    scratch.qTargetW.multiplyQuaternions(scratch.qDelta, worldQuat);
    bone.parent.getWorldQuaternion(scratch.qParentW);
    scratch.qParentInv.copy(scratch.qParentW).invert();
    scratch.qTargetL.multiplyQuaternions(scratch.qParentInv, scratch.qTargetW);
    bone.quaternion.slerp(scratch.qTargetL, smooth);
    bone.updateWorldMatrix(false, false);
  };

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.05);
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

    for (const chain of ARM_CHAINS) {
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

      // Wrist / palm orientation
      const handInfo = rig.rest[chain.hand];
      const qRestBasis = rig.restPalmBasis[chain.side];
      if (handInfo && handInfo.bone.parent && qRestBasis) {
        scratch.qBasisRestInv.copy(qRestBasis).invert();
        scratch.qDelta.multiplyQuaternions(scratch.qBasisCur, scratch.qBasisRestInv);
        scratch.qTargetW.multiplyQuaternions(scratch.qDelta, handInfo.worldQuat);
        handInfo.bone.parent.getWorldQuaternion(scratch.qParentW);
        scratch.qParentInv.copy(scratch.qParentW).invert();
        scratch.qTargetL.multiplyQuaternions(scratch.qParentInv, scratch.qTargetW);
        handInfo.bone.quaternion.slerp(scratch.qTargetL, smooth);
        handInfo.bone.updateWorldMatrix(false, false);
      }

      // Precompute MediaPipe palm frame BEFORE the finger loop reuses vB/vC/vD.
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

      // 4 fingers: anatomically constrained local hinge angles (zero axial twist).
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

        // MCP curl (signed angle toward palm normal).
        let curl1 = Math.atan2(scratch.v1.dot(scratch.mpPalmOut), scratch.v1.dot(scratch.mpFwd));
        curl1 = THREE.MathUtils.clamp(curl1, -0.18, 1.65);

        // MCP splay relative to metacarpal (narrows naturally when closing into a fist).
        const sp1 = Math.atan2(scratch.v1.dot(scratch.mpCurlAxis), scratch.v1.dot(scratch.mpFwd));
        const sp0 = Math.atan2(scratch.v0.dot(scratch.mpCurlAxis), scratch.v0.dot(scratch.mpFwd));
        const fistFade = THREE.MathUtils.clamp(1 - Math.max(0, curl1 - 0.65) / 0.85, 0.15, 1);
        const splay = THREE.MathUtils.clamp(wrapAngleRad(sp1 - sp0) * fistFade, -0.36, 0.36);

        // Rotate curl axis by splay so PIP/DIP hinge cleanly in the splayed finger plane.
        scratch.qSplay.setFromAxisAngle(scratch.mpSplayAxis, splay);
        scratch.mpLocalCurlAxis.copy(scratch.mpCurlAxis).applyQuaternion(scratch.qSplay);

        // PIP & DIP pure 1-DOF flexion (no backward bend, no sideways bend).
        scratch.mpCross.crossVectors(scratch.v1, scratch.v2);
        const curl2 = THREE.MathUtils.clamp(
          Math.atan2(scratch.mpCross.dot(scratch.mpLocalCurlAxis), scratch.v1.dot(scratch.v2)),
          0,
          1.85
        );
        scratch.mpCross.crossVectors(scratch.v2, scratch.v3);
        const curl3Raw = THREE.MathUtils.clamp(
          Math.atan2(scratch.mpCross.dot(scratch.mpLocalCurlAxis), scratch.v2.dot(scratch.v3)),
          0,
          1.45
        );
        const curl3 = THREE.MathUtils.clamp(
          0.65 * curl3Raw + 0.35 * Math.min(curl2 * 0.65, 1.15),
          0,
          1.45
        );

        applyLocalCurl(b1, curl1, splay, fingerSmooth);
        applyLocalCurl(b2, curl2, 0, fingerSmooth);
        applyLocalCurl(b3, curl3, 0, fingerSmooth);
      }

      // Thumb: clamped hand-relative CMC swing + 1-DOF MCP/IP flexion.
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
          t1Info.bone.quaternion.slerp(scratch.qTargetW, fingerSmooth);
          t1Info.bone.updateWorldMatrix(false, false);
        }

        scratch.mpThumbCurlAxis.crossVectors(scratch.v1, scratch.mpThumbInward);
        if (scratch.mpThumbCurlAxis.lengthSq() > 1e-6) {
          scratch.mpThumbCurlAxis.normalize();
          scratch.mpCross.crossVectors(scratch.v1, scratch.v2);
          const tCurl2 = THREE.MathUtils.clamp(
            Math.atan2(scratch.mpCross.dot(scratch.mpThumbCurlAxis), scratch.v1.dot(scratch.v2)),
            0,
            1.25
          );
          scratch.mpCross.crossVectors(scratch.v2, scratch.v3);
          const tCurl3 = THREE.MathUtils.clamp(
            Math.atan2(scratch.mpCross.dot(scratch.mpThumbCurlAxis), scratch.v2.dot(scratch.v3)),
            0,
            1.4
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
  return <RiggedSigner scene={fbx} {...props} />;
}

function GltfSignerModel({ modelUrl, ...props }) {
  const { scene } = useGLTF(modelUrl);
  return <RiggedSigner scene={scene} {...props} />;
}

export default function BlenderAvatar3D({
  frames = [],
  signLabel = "",
  isPlaying = true,
  speed = 1,
  onFrameChange,
  hideLabel = false,
  modelUrl = DEFAULT_MODEL_URL,
}) {
  const [view, setView] = useState("front");
  const [zSign, setZSign] = useState(-1);
  const [bgMode, setBgMode] = useState("classroom");
  const [framing, setFraming] = useState({
    target: [0, 1.25, 0],
    frontPos: [0, 1.25, 1.8],
    dist: 1.8,
  });
  const [rigInfo, setRigInfo] = useState(null);

  const isFbx = modelUrl.toLowerCase().endsWith(".fbx");

  const cameraPos = useMemo(() => {
    const [tx, , tz] = framing.target;
    const [fx, fy, fz] = framing.frontPos;
    const dist = Math.max(framing.dist, fz - tz, 0.25);
    if (view === "threeQuarter") {
      return [tx + dist * 0.58, fy + dist * 0.04, tz + dist * 0.82];
    }
    return [fx, fy, fz];
  }, [framing, view]);

  const gridSize = Math.max(framing.dist * 2.4, 3.2);
  const gridZ = framing.target[2] - Math.max(framing.dist * 0.45, 0.55);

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
        <ModelErrorBoundary modelUrl={modelUrl} resetKey={modelUrl}>
          <Canvas
            dpr={[1, 2]}
            gl={{ alpha: true, antialias: true }}
            camera={{ fov: 35, near: 0.05, far: 1000, position: cameraPos }}
            onCreated={({ gl, scene }) => {
              gl.setClearColor(0x000000, 0);
              scene.background = null;
            }}
          >
            <hemisphereLight args={["#f8fafc", "#cbd5e1", 0.95]} />
            <directionalLight position={[1.8, 3.2, 2.8]} intensity={1.35} />
            <directionalLight position={[-2.0, 1.6, 1.2]} intensity={0.45} />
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
                  modelUrl={modelUrl}
                  frames={frames}
                  isPlaying={isPlaying}
                  speed={speed}
                  zSign={zSign}
                  onFrameChange={onFrameChange}
                  onFramingReady={setFraming}
                  onRigInfo={setRigInfo}
                />
              ) : (
                <GltfSignerModel
                  modelUrl={modelUrl}
                  frames={frames}
                  isPlaying={isPlaying}
                  speed={speed}
                  zSign={zSign}
                  onFrameChange={onFrameChange}
                  onFramingReady={setFraming}
                  onRigInfo={setRigInfo}
                />
              )}
            </Suspense>

            <CameraRig
              target={framing.target}
              position={cameraPos}
              dist={framing.dist}
              presetKey={view}
            />
          </Canvas>
        </ModelErrorBoundary>
      </div>

      <div className="absolute top-3 right-3 z-20 flex flex-wrap items-center gap-1 bg-white/80 backdrop-blur-md p-1 rounded-xl border border-white/60 shadow-xs">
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
      </div>

      {!hideLabel && signLabel && (
        <div className="absolute bottom-3 left-3 z-20 px-3 py-1 rounded-xl bg-slate-900/75 text-white text-xs font-semibold backdrop-blur-md border border-white/10 shadow-xs">
          {signLabel}
        </div>
      )}

      {rigInfo && rigInfo.matchedCount === 0 && (
        <div className="absolute top-3 left-3 z-20 max-w-[260px] px-2.5 py-1.5 rounded-xl bg-amber-50/90 backdrop-blur-md border border-amber-300 text-[11px] text-amber-900 shadow-xs">
          No arm/hand bone names matched ({rigInfo.totalBones} bones found). Check the browser console for bone names.
        </div>
      )}
    </div>
  );
}
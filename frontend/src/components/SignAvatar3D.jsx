import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { FBXLoader } from "three/examples/jsm/loaders/FBXLoader.js";
import { FolderOpen, RotateCcw } from "lucide-react";

const DEFAULT_UP = new THREE.Vector3(0, 1, 0);

const CAMERA_PRESETS = {
  front: { label: "Front", pos: [0, 0.42, 1.55], target: [0, 0.36, 0] },
  threeQuarter: { label: "3/4 View", pos: [0.85, 0.46, 1.35], target: [0, 0.36, 0] },
  profile: { label: "Profile", pos: [1.5, 0.42, 0.15], target: [0, 0.36, 0] },
};

const EXPRESSIONS = ["Neutral", "Question", "Affirming", "Emphatic"];

const FINGER_SPECS = [
  {
    name: "Thumb",
    indices: [1, 2, 3, 4],
    segments: [
      ["HandThumb1", "ThumbProximal", "Thumb1"],
      ["HandThumb2", "ThumbIntermediate", "Thumb2"],
      ["HandThumb3", "ThumbDistal", "Thumb3"],
    ],
  },
  {
    name: "Index",
    indices: [5, 6, 7, 8],
    segments: [
      ["HandIndex1", "IndexProximal", "Index1"],
      ["HandIndex2", "IndexIntermediate", "Index2"],
      ["HandIndex3", "IndexDistal", "Index3"],
    ],
  },
  {
    name: "Middle",
    indices: [9, 10, 11, 12],
    segments: [
      ["HandMiddle1", "MiddleProximal", "Middle1"],
      ["HandMiddle2", "MiddleIntermediate", "Middle2"],
      ["HandMiddle3", "MiddleDistal", "Middle3"],
    ],
  },
  {
    name: "Ring",
    indices: [13, 14, 15, 16],
    segments: [
      ["HandRing1", "RingProximal", "Ring1"],
      ["HandRing2", "RingIntermediate", "Ring2"],
      ["HandRing3", "RingDistal", "Ring3"],
    ],
  },
  {
    name: "Pinky",
    indices: [17, 18, 19, 20],
    segments: [
      ["HandPinky1", "LittleProximal", "PinkyProximal", "Pinky1", "Little1"],
      ["HandPinky2", "LittleIntermediate", "PinkyIntermediate", "Pinky2", "Little2"],
      ["HandPinky3", "LittleDistal", "PinkyDistal", "Pinky3", "Little3"],
    ],
  },
];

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

function toWorld(pt) {
  // Dampen Z slightly so webcam depth noise keeps arms comfortably in front of the torso
  return new THREE.Vector3(pt[0], -pt[1], -pt[2] * 0.65);
}

function isZeroVec(pt) {
  return !pt || (Math.abs(pt[0]) < 1e-5 && Math.abs(pt[1]) < 1e-5 && Math.abs(pt[2]) < 1e-5);
}

function parseFrame(flat) {
  if (!flat || flat.length < 225) return null;
  const pose = [];
  for (let i = 0; i < 33; i++) {
    pose.push([flat[i * 3], flat[i * 3 + 1], flat[i * 3 + 2]]);
  }
  const leftHand = [];
  for (let i = 0; i < 21; i++) {
    const base = 99 + i * 3;
    leftHand.push([flat[base], flat[base + 1], flat[base + 2]]);
  }
  const rightHand = [];
  for (let i = 0; i < 21; i++) {
    const base = 162 + i * 3;
    rightHand.push([flat[base], flat[base + 1], flat[base + 2]]);
  }
  return { pose, leftHand, rightHand };
}

function normalizeBoneName(name) {
  return name
    .toLowerCase()
    .replace(/^mixamorig:?/i, "")
    .replace(/[^a-z0-9]/g, "");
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

// Measure each bone's true rest-pose local limb vector from its child bone offset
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

// Rotate a bone so its calibrated rest-pose limb axis points from pA -> pB in world space
function aimBoneWorld(bone, restLocalDir, pA, pB, slerpAlpha = 0.45) {
  if (!bone || !bone.parent || !restLocalDir) return;
  const worldDir = new THREE.Vector3().subVectors(pB, pA);
  if (worldDir.lengthSq() < 1e-6) return;
  worldDir.normalize();

  bone.parent.updateMatrixWorld(true);
  const parentQuat = new THREE.Quaternion();
  bone.parent.getWorldQuaternion(parentQuat);

  const localTargetDir = worldDir.applyQuaternion(parentQuat.invert()).normalize();
  const targetQuat = new THREE.Quaternion().setFromUnitVectors(restLocalDir, localTargetDir);
  bone.quaternion.slerp(targetQuat, slerpAlpha);
  bone.updateMatrixWorld(true);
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

  const [expression, setExpression] = useState("Neutral");
  const [manualExpr, setManualExpr] = useState(false);
  const [activePreset, setActivePreset] = useState("front");
  const [currentFrame, setCurrentFrame] = useState(0);
  const [avatarStatus, setAvatarStatus] = useState("checking"); // "checking" | "loaded" | "missing"

  const stateRef = useRef({
    frames,
    isPlaying,
    speed,
    frameFloat: 0,
    expression: "Neutral",
  });

  useEffect(() => {
    stateRef.current.frames = frames;
    stateRef.current.frameFloat = 0;
    setCurrentFrame(0);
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

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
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

    const hemiLight = new THREE.HemisphereLight(0xffffff, 0xdbeafe, 1.3);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfffaf0, 1.5);
    keyLight.position.set(1.5, 2.4, 2.5);
    keyLight.castShadow = true;
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xe0f2fe, 0.7);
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
          obj.castShadow = true;
          obj.receiveShadow = true;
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
      const neck = findBoneByAliases(bones, ["Neck"]);

      const leftArm = findBoneByAliases(bones, ["LeftArm", "LeftUpperArm", "UpperArmL", "LUpperArm"]);
      const leftForeArm = findBoneByAliases(bones, ["LeftForeArm", "LeftLowerArm", "LowerArmL", "LForeArm"]);
      const leftHand = findBoneByAliases(bones, ["LeftHand", "HandL", "LHand"]);

      const rightArm = findBoneByAliases(bones, ["RightArm", "RightUpperArm", "UpperArmR", "RUpperArm"]);
      const rightForeArm = findBoneByAliases(bones, ["RightForeArm", "RightLowerArm", "LowerArmR", "RForeArm"]);
      const rightHand = findBoneByAliases(bones, ["RightHand", "HandR", "RHand"]);

      const buildSideFingers = (sidePrefix, shortSide) =>
        FINGER_SPECS.map(({ name, indices, segments }) => {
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

          const axis1 = calibrateBoneAxis(b1, b2);
          const axis2 = calibrateBoneAxis(b2, b3, axis1);
          // Distal phalanx shares the intermediate phalanx's calibrated local direction
          const axis3 = calibrateBoneAxis(b3, null, axis2);

          return {
            name,
            indices,
            bones: [b1, b2, b3],
            axes: [axis1, axis2, axis3],
          };
        });

      const leftFingers = buildSideFingers("Left", "L");
      const rightFingers = buildSideFingers("Right", "R");

      const leftMiddle1 = leftFingers.find((f) => f.name === "Middle")?.bones[0] || null;
      const rightMiddle1 = rightFingers.find((f) => f.name === "Middle")?.bones[0] || null;

      const calibrated = {
        head,
        headRestQuat: head ? head.quaternion.clone() : null,
        neck,
        leftArm,
        leftArmAxis: calibrateBoneAxis(leftArm, leftForeArm),
        leftForeArm,
        leftForeArmAxis: calibrateBoneAxis(leftForeArm, leftHand),
        leftHand,
        leftHandAxis: calibrateBoneAxis(leftHand, leftMiddle1),
        rightArm,
        rightArmAxis: calibrateBoneAxis(rightArm, rightForeArm),
        rightForeArm,
        rightForeArmAxis: calibrateBoneAxis(rightForeArm, rightHand),
        rightHand,
        rightHandAxis: calibrateBoneAxis(rightHand, rightMiddle1),
        leftFingers,
        rightFingers,
      };

      console.info("[SignAvatar3D] Calibrated MetaPerson rig:", {
        totalBones: bones.length,
        leftArm: leftArm?.name,
        leftForeArm: leftForeArm?.name,
        leftHand: leftHand?.name,
        rightArm: rightArm?.name,
        rightForeArm: rightForeArm?.name,
        rightHand: rightHand?.name,
        leftIndexBones: leftFingers[1]?.bones.map((b) => b?.name),
        rightIndexBones: rightFingers[1]?.bones.map((b) => b?.name),
      });

      return { rig: calibrated, morphMeshes: meshesWithMorphs };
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

      morphMeshes.forEach((mesh) => {
        const dict = mesh.morphTargetDictionary;
        const inf = mesh.morphTargetInfluences;
        Object.entries(weights).forEach(([name, targetVal]) => {
          const idx = dict[name];
          if (idx !== undefined) {
            inf[idx] = THREE.MathUtils.lerp(inf[idx], targetVal, 0.2);
          }
        });
      });
    }

    function updateRigPose(frameData) {
      if (!activeModel || !rigData) return;
      updateBlendshapes(stateRef.current.expression);

      if (!frameData) {
        // Default relaxed signing-ready posture
        const lSh = new THREE.Vector3(0.22, 0.48, 0);
        const rSh = new THREE.Vector3(-0.22, 0.48, 0);
        const lEl = new THREE.Vector3(0.32, 0.22, 0.08);
        const rEl = new THREE.Vector3(-0.32, 0.22, 0.08);
        const lWr = new THREE.Vector3(0.16, 0.38, 0.24);
        const rWr = new THREE.Vector3(-0.16, 0.38, 0.24);

        aimBoneWorld(rigData.leftArm, rigData.leftArmAxis, lSh, lEl, 0.25);
        aimBoneWorld(rigData.leftForeArm, rigData.leftForeArmAxis, lEl, lWr, 0.25);
        aimBoneWorld(rigData.rightArm, rigData.rightArmAxis, rSh, rEl, 0.25);
        aimBoneWorld(rigData.rightForeArm, rigData.rightForeArmAxis, rEl, rWr, 0.25);
        return;
      }

      const { pose, leftHand, rightHand } = frameData;

      // Left Arm & Forearm
      if (!isZeroVec(pose[11]) && !isZeroVec(pose[13])) {
        const lSh = toWorld(pose[11]);
        const lEl = toWorld(pose[13]);
        aimBoneWorld(rigData.leftArm, rigData.leftArmAxis, lSh, lEl);

        if (!isZeroVec(pose[15])) {
          const lWr = toWorld(pose[15]);
          aimBoneWorld(rigData.leftForeArm, rigData.leftForeArmAxis, lEl, lWr);
        }
      }

      // Right Arm & Forearm
      if (!isZeroVec(pose[12]) && !isZeroVec(pose[14])) {
        const rSh = toWorld(pose[12]);
        const rEl = toWorld(pose[14]);
        aimBoneWorld(rigData.rightArm, rigData.rightArmAxis, rSh, rEl);

        if (!isZeroVec(pose[16])) {
          const rWr = toWorld(pose[16]);
          aimBoneWorld(rigData.rightForeArm, rigData.rightForeArmAxis, rEl, rWr);
        }
      }

      // Left Hand Palm & 5 Fingers
      if (leftHand && !isZeroVec(leftHand[0]) && !isZeroVec(leftHand[9])) {
        const pts = leftHand.map(toWorld);
        aimBoneWorld(rigData.leftHand, rigData.leftHandAxis, pts[0], pts[9]);
        rigData.leftFingers.forEach(({ indices, bones, axes }) => {
          for (let i = 0; i < 3; i++) {
            aimBoneWorld(bones[i], axes[i], pts[indices[i]], pts[indices[i + 1]]);
          }
        });
      }

      // Right Hand Palm & 5 Fingers
      if (rightHand && !isZeroVec(rightHand[0]) && !isZeroVec(rightHand[9])) {
        const pts = rightHand.map(toWorld);
        aimBoneWorld(rigData.rightHand, rigData.rightHandAxis, pts[0], pts[9]);
        rigData.rightFingers.forEach(({ indices, bones, axes }) => {
          for (let i = 0; i < 3; i++) {
            aimBoneWorld(bones[i], axes[i], pts[indices[i]], pts[indices[i + 1]]);
          }
        });
      }

      // Subtle Head Gaze Tracking relative to rest quaternion
      if (rigData.head && rigData.headRestQuat && !isZeroVec(pose[0])) {
        const nose = toWorld(pose[0]);
        const yaw = THREE.MathUtils.clamp(nose.x * 0.4, -0.25, 0.25);
        const pitch = THREE.MathUtils.clamp(-nose.y * 0.15, -0.15, 0.15);
        const offsetQuat = new THREE.Quaternion().setFromEuler(new THREE.Euler(pitch, yaw, 0, "YXZ"));
        const targetHeadQuat = rigData.headRestQuat.clone().multiply(offsetQuat);
        rigData.head.quaternion.slerp(targetHeadQuat, 0.2);
      }
    }

    let animId;
    let lastTime = performance.now();

    function animate(now) {
      animId = requestAnimationFrame(animate);
      const dt = Math.min((now - lastTime) / 1000, 0.1);
      lastTime = now;

      const st = stateRef.current;
      if (st.frames && st.frames.length > 0) {
        if (st.isPlaying) {
          st.frameFloat = (st.frameFloat + dt * 15 * st.speed) % st.frames.length;
        }
        const idx = Math.floor(st.frameFloat);
        setCurrentFrame(idx);
        updateRigPose(parseFrame(st.frames[idx]));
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
          <span className="px-2.5 py-1 rounded-lg bg-white/95 border border-slate-200 text-[11px] font-semibold text-slate-800 shadow-2xs">
            3D Sign Avatar
          </span>
          {signLabel && (
            <span className="px-2.5 py-1 rounded-lg bg-teal-600 text-white text-xs font-semibold capitalize shadow-2xs">
              {signLabel}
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

        {frames?.length > 0 && (
          <span className="bg-white/95 px-2.5 py-1 rounded-lg border border-slate-200 font-mono text-[11px] text-slate-700 shadow-2xs">
            Frame {currentFrame + 1}/{frames.length}
          </span>
        )}
      </div>
    </div>
  );
}
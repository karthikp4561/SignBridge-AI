"""
Extract real MediaPipe 225-float landmarks for A-Z ISL letters directly from
the Mendeley .zip archive (no full extraction needed):
  .../ISL Images/<age group>/<sleeve group>/English Alphabet/{A..Z,E1,E2}/*.jpeg

Optional video overrides (highest priority — ideal for dynamic J/Z or webcam clips):
  data/raw/isl_alphabet_videos/J.mp4 (or .webm / .mov / .mkv)

Engines:
  --engine tasks      (default) MediaPipe HolisticLandmarker (.task file)
  --engine solutions  Fallback using mp.solutions.holistic (available in 0.10.21)

Outputs:
- data/processed/isl_alphabet_landmarks.json
- data/processed/isl_alphabet_previews/<LETTER>.jpg  (for visual QA)
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
SINGLE_HAND_LETTERS = {"C"}  # Standard ISL 'C' is single-handed
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VID_EXTS = {".mp4", ".webm", ".mov", ".mkv", ".avi"}


def _unwrap_landmarks(lm_list):
    if not lm_list:
        return None
    if isinstance(lm_list[0], (list, tuple)):
        return lm_list[0] if lm_list[0] else None
    return lm_list


def _to_isotropic_arr(landmarks, aspect_x: float, aspect_y: float) -> np.ndarray:
    pts = np.zeros((len(landmarks), 3), dtype=np.float32)
    for i, lm in enumerate(landmarks):
        pts[i, 0] = float(lm.x) * aspect_x
        pts[i, 1] = float(lm.y) * aspect_y
        pts[i, 2] = float(lm.z) * aspect_x
    return pts


def _pad_to_square(bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int, int]]:
    h, w = bgr.shape[:2]
    if h == w:
        return bgr, (0, 0, w, h, h)
    s = max(h, w)
    top = (s - h) // 2
    bottom = s - h - top
    left = (s - w) // 2
    right = s - w - left
    padded = cv2.copyMakeBorder(
        bgr, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(128, 128, 128)
    )
    return padded, (left, top, w, h, s)


def _synth_upper_pose_for_hands(
    left_pts: np.ndarray | None,
    right_pts: np.ndarray | None,
) -> np.ndarray:
    """Build scaled canonical torso/elbow anchors when a photo crops out shoulders."""
    pose = np.zeros((33, 3), dtype=np.float32)
    wrists = []
    palm_lens = []

    if left_pts is not None:
        wrists.append(left_pts[0])
        palm_lens.append(float(np.linalg.norm(left_pts[9] - left_pts[0])))
    if right_pts is not None:
        wrists.append(right_pts[0])
        palm_lens.append(float(np.linalg.norm(right_pts[9] - right_pts[0])))

    if not wrists:
        return pose

    avg_palm = max(float(np.mean(palm_lens)), 0.08)
    shoulder_w = avg_palm / 0.30
    mid_x = float(np.mean([w[0] for w in wrists]))
    mid_y = float(np.mean([w[1] for w in wrists]))
    mid_z = float(np.mean([w[2] for w in wrists]))

    sh_y = mid_y - 0.38 * shoulder_w
    l_sh = np.array([mid_x + 0.50 * shoulder_w, sh_y, mid_z], dtype=np.float32)
    r_sh = np.array([mid_x - 0.50 * shoulder_w, sh_y, mid_z], dtype=np.float32)
    nose = np.array([mid_x, sh_y - 0.42 * shoulder_w, mid_z - 0.05 * shoulder_w], dtype=np.float32)

    if left_pts is not None:
        l_wrist = left_pts[0]
        l_elbow = np.array(
            [
                l_sh[0] + 0.16 * shoulder_w,
                max(l_sh[1] + 0.52 * shoulder_w, (l_sh[1] + l_wrist[1]) * 0.58),
                mid_z - 0.04 * shoulder_w,
            ],
            dtype=np.float32,
        )
    else:
        l_wrist = np.array([l_sh[0] + 0.08 * shoulder_w, l_sh[1] + 1.05 * shoulder_w, mid_z], dtype=np.float32)
        l_elbow = np.array([l_sh[0] + 0.14 * shoulder_w, l_sh[1] + 0.55 * shoulder_w, mid_z], dtype=np.float32)

    if right_pts is not None:
        r_wrist = right_pts[0]
        r_elbow = np.array(
            [
                r_sh[0] - 0.16 * shoulder_w,
                max(r_sh[1] + 0.52 * shoulder_w, (r_sh[1] + r_wrist[1]) * 0.58),
                mid_z - 0.04 * shoulder_w,
            ],
            dtype=np.float32,
        )
    else:
        r_wrist = np.array([r_sh[0] - 0.08 * shoulder_w, r_sh[1] + 1.05 * shoulder_w, mid_z], dtype=np.float32)
        r_elbow = np.array([r_sh[0] - 0.14 * shoulder_w, r_sh[1] + 0.55 * shoulder_w, mid_z], dtype=np.float32)

    pose[0] = nose
    pose[11] = l_sh
    pose[12] = r_sh
    pose[13] = l_elbow
    pose[14] = r_elbow
    pose[15] = l_wrist
    pose[16] = r_wrist
    pose[23] = np.array([mid_x + 0.32 * shoulder_w, sh_y + 0.95 * shoulder_w, mid_z], dtype=np.float32)
    pose[24] = np.array([mid_x - 0.32 * shoulder_w, sh_y + 0.95 * shoulder_w, mid_z], dtype=np.float32)
    return pose


def _center_on_shoulders(
    pose_pts: np.ndarray,
    lh_pts: np.ndarray | None,
    rh_pts: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Center on shoulder midpoint and scale 2D shoulder width to 1.0 (matches X_train.npy)."""
    l_sh = pose_pts[11]
    r_sh = pose_pts[12]
    if np.linalg.norm(l_sh) > 1e-5 and np.linalg.norm(r_sh) > 1e-5:
        origin = (l_sh + r_sh) * 0.5
        sh_width = float(np.linalg.norm(l_sh[:2] - r_sh[:2]))
        scale = (1.0 / sh_width) if sh_width > 1e-4 else 1.0

        pose_mask = np.linalg.norm(pose_pts, axis=1) > 1e-6
        pose_pts = pose_pts.copy()
        pose_pts[pose_mask] = (pose_pts[pose_mask] - origin) * scale
        if lh_pts is not None:
            lh_pts = (lh_pts - origin) * scale
        if rh_pts is not None:
            rh_pts = (rh_pts - origin) * scale
    return pose_pts, lh_pts, rh_pts


def _hand_separation_metrics(
    lh_pts: np.ndarray | None,
    rh_pts: np.ndarray | None,
) -> tuple[float | None, float | None, float | None]:
    """Return 2D (wrist_gap, mean_21, max_21) in normalized shoulder-width units."""
    if lh_pts is None or rh_pts is None:
        return None, None, None
    diffs_2d = np.linalg.norm(lh_pts[:, :2] - rh_pts[:, :2], axis=1)
    return float(diffs_2d[0]), float(np.mean(diffs_2d)), float(np.max(diffs_2d))


def _pose_is_clean_frontal(
    raw_pose,
    pose_pts: np.ndarray | None,
    lh_pts: np.ndarray | None,
    rh_pts: np.ndarray | None,
    pad_meta: tuple[int, int, int, int, int],
) -> tuple[bool, float, float, float]:
    """Reject cropped, tilted, sideways, or hallucinated MediaPipe shoulder poses."""
    if raw_pose is None or len(raw_pose) != 33 or pose_pts is None:
        return False, 99.0, 99.0, 0.0

    l_sh_lm, r_sh_lm = raw_pose[11], raw_pose[12]
    l_vis = getattr(l_sh_lm, "visibility", None)
    r_vis = getattr(r_sh_lm, "visibility", None)
    min_vis = float(min(1.0 if l_vis is None else l_vis, 1.0 if r_vis is None else r_vis))
    if min_vis < 0.55:
        return False, 99.0, 99.0, min_vis

    # Shoulders must lie inside the original unpadded photo
    left_pad, top_pad, orig_w, orig_h, sq_s = pad_meta
    for lm in (l_sh_lm, r_sh_lm):
        px = lm.x * sq_s - left_pad
        py = lm.y * sq_s - top_pad
        if px < -0.05 * orig_w or px > 1.05 * orig_w or py < -0.05 * orig_h or py > 1.05 * orig_h:
            return False, 99.0, 99.0, min_vis

    l_sh, r_sh = pose_pts[11], pose_pts[12]
    sh_w = float(np.linalg.norm(l_sh[:2] - r_sh[:2]))
    if sh_w < 0.16 or float(l_sh[0] - r_sh[0]) <= 0.10:
        return False, 99.0, 99.0, min_vis

    tilt = float(abs(l_sh[1] - r_sh[1]) / sh_w)
    z_ratio = float(abs(l_sh[2] - r_sh[2]) / sh_w)
    if tilt > 0.22 or z_ratio > 0.85:
        return False, tilt, z_ratio, min_vis

    # Pose wrists must roughly agree with detected hand wrists
    if lh_pts is not None and float(np.linalg.norm(pose_pts[15][:2] - lh_pts[0][:2])) > 0.45 * sh_w:
        return False, tilt, z_ratio, min_vis
    if rh_pts is not None and float(np.linalg.norm(pose_pts[16][:2] - rh_pts[0][:2])) > 0.45 * sh_w:
        return False, tilt, z_ratio, min_vis

    # Reject unrealistic hand-to-shoulder ratios (classic close-up hallucination)
    for h_pts in (lh_pts, rh_pts):
        if h_pts is not None:
            palm = float(np.linalg.norm(h_pts[9][:2] - h_pts[0][:2]))
            ratio = palm / sh_w
            if ratio > 0.65 or ratio < 0.12:
                return False, tilt, z_ratio, min_vis

    return True, tilt, z_ratio, min_vis


def _pack_landmarks(
    raw_pose,
    raw_lh,
    raw_rh,
    width: int,
    height: int,
    pad_meta: tuple[int, int, int, int, int],
) -> tuple[np.ndarray, bool, bool, bool, dict]:
    max_dim = max(width, height, 1)
    ax = width / max_dim
    ay = height / max_dim

    lh_pts = _to_isotropic_arr(raw_lh, ax, ay) if raw_lh and len(raw_lh) == 21 else None
    rh_pts = _to_isotropic_arr(raw_rh, ax, ay) if raw_rh and len(raw_rh) == 21 else None

    # Measure hand spread BEFORE shoulder-width scaling so tiny hallucinated poses can't inflate scores
    lh_spread = float(np.linalg.norm(lh_pts[12] - lh_pts[0])) if lh_pts is not None else 0.0
    rh_spread = float(np.linalg.norm(rh_pts[12] - rh_pts[0])) if rh_pts is not None else 0.0

    pose_raw_arr = _to_isotropic_arr(raw_pose, ax, ay) if (raw_pose and len(raw_pose) == 33) else None
    has_clean_pose, tilt, z_ratio, min_vis = _pose_is_clean_frontal(
        raw_pose, pose_raw_arr, lh_pts, rh_pts, pad_meta
    )

    if has_clean_pose:
        pose_pts = pose_raw_arr
    else:
        pose_pts = _synth_upper_pose_for_hands(lh_pts, rh_pts)
        tilt, z_ratio = 0.0, 0.0

    pose_pts, lh_pts, rh_pts = _center_on_shoulders(pose_pts, lh_pts, rh_pts)
    wrist_gap, mean_hand_sep, max_hand_sep = _hand_separation_metrics(lh_pts, rh_pts)

    flat = np.zeros(225, dtype=np.float32)
    flat[0:99] = pose_pts.reshape(-1)
    if lh_pts is not None:
        flat[99:162] = lh_pts.reshape(-1)
    if rh_pts is not None:
        flat[162:225] = rh_pts.reshape(-1)

    metrics = {
        "tilt": tilt,
        "z_ratio": z_ratio,
        "min_vis": min_vis,
        "lh_spread": lh_spread,
        "rh_spread": rh_spread,
        "wrist_gap": wrist_gap,
        "mean_hand_sep": mean_hand_sep,
        "max_hand_sep": max_hand_sep,
    }
    return flat, has_clean_pose, lh_pts is not None, rh_pts is not None, metrics


def _is_collapsed_duplicate(
    letter: str,
    has_lh: bool,
    has_rh: bool,
    metrics: dict,
    min_sep_mean: float,
    min_sep_max: float,
) -> bool:
    """Detect when MediaPipe locked both L/R hand crops onto the same physical hand."""
    if letter in SINGLE_HAND_LETTERS or not (has_lh and has_rh):
        return False
    mean_sep = metrics.get("mean_hand_sep")
    max_sep = metrics.get("max_hand_sep")
    if mean_sep is None or max_sep is None:
        return False
    return mean_sep < min_sep_mean or max_sep < min_sep_max


def _score_candidate(
    letter: str,
    has_clean_pose: bool,
    has_lh: bool,
    has_rh: bool,
    metrics: dict,
    zip_entry: str,
    min_sep_mean: float = 0.06,
    min_sep_max: float = 0.12,
) -> float:
    expect_two = letter not in SINGLE_HAND_LETTERS
    hand_count = int(has_lh) + int(has_rh)
    if hand_count == 0:
        return -1.0

    # Reject collapsed duplicate hands on two-handed letters
    if _is_collapsed_duplicate(letter, has_lh, has_rh, metrics, min_sep_mean, min_sep_max):
        return -1.0

    score = 0.0
    if expect_two:
        score += 10.0 if hand_count == 2 else 3.0
    else:
        if has_rh and not has_lh:
            score += 10.0
        elif has_lh and not has_rh:
            score += 7.0
        else:
            score += 5.0

    # Reward verified frontal poses and penalize tilt / depth skew
    if has_clean_pose:
        score += 6.0
        score += min(metrics["min_vis"] * 2.0, 2.0)
        score -= min(metrics["tilt"] * 6.0, 2.0)
        score -= min(metrics["z_ratio"] * 2.5, 2.5)

    # Reward clear unscaled hand size (wrist -> middle tip in padded image coords)
    if has_lh:
        score += min(metrics["lh_spread"] * 6.0, 2.0)
    if has_rh:
        score += min(metrics["rh_spread"] * 6.0, 2.0)

    lower_path = zip_entry.lower()
    if "adult" in lower_path:
        score += 1.0
    if "half sleeve" in lower_path or "half_sleeve" in lower_path:
        score += 0.5

    return score


def _parse_letters_arg(raw: str) -> list[str]:
    if not raw.strip():
        return list(LETTERS)
    cleaned = [c for c in raw.upper() if c not in {",", " ", ";"}]
    invalid = sorted({c for c in cleaned if c not in LETTERS})
    if invalid:
        raise ValueError(f"Invalid --letters entries: {invalid}. Use A-Z only (e.g., --letters N,R).")
    selected = set(cleaned)
    return [ch for ch in LETTERS if ch in selected]


def _index_zip_alphabet(zf: zipfile.ZipFile, e_variant: str) -> dict[str, dict[str, list[str]]]:
    valid_e = {"E1", "E2"} if e_variant == "both" else {e_variant.upper()}
    letter_set = set(LETTERS)
    index: dict[str, dict[str, list[str]]] = {ch: defaultdict(list) for ch in LETTERS}

    for info in zf.infolist():
        if info.is_dir():
            continue
        norm = info.filename.replace("\\", "/")
        parts = norm.split("/")
        if len(parts) < 4:
            continue
        if Path(parts[-1]).suffix.lower() not in IMG_EXTS:
            continue
        if "english" not in parts[-3].lower():
            continue

        leaf = parts[-2].upper()
        if leaf in letter_set:
            target = leaf
        elif leaf in valid_e:
            target = "E"
        else:
            continue

        group_key = "/".join(parts[:-1])
        index[target][group_key].append(info.filename)

    return index


def _find_letter_video(root: Path, letter: str) -> Path | None:
    if not root.is_dir():
        return None
    for name in (letter, letter.lower()):
        for ext in VID_EXTS:
            p = root / f"{name}{ext}"
            if p.is_file():
                return p
    return None


def _extract_result_lists(res, engine: str):
    if engine == "tasks":
        return (
            _unwrap_landmarks(res.pose_landmarks),
            _unwrap_landmarks(res.left_hand_landmarks),
            _unwrap_landmarks(res.right_hand_landmarks),
        )
    return (
        res.pose_landmarks.landmark if res.pose_landmarks else None,
        res.left_hand_landmarks.landmark if res.left_hand_landmarks else None,
        res.right_hand_landmarks.landmark if res.right_hand_landmarks else None,
    )


def _extract_video(landmarker, video_path: Path, engine: str, max_frames: int = 36) -> list[list[float]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    idx = 0
    prev_ts = -1

    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        padded, pad_meta = _pad_to_square(bgr)
        h, w = padded.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(padded, cv2.COLOR_BGR2RGB))

        if engine == "tasks":
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = max(prev_ts + 1, int(idx * (1000.0 / max(fps, 1.0))))
            prev_ts = ts
            res = landmarker.detect_for_video(mp_img, ts)
        else:
            res = landmarker.process(rgb)

        raw_pose, raw_lh, raw_rh = _extract_result_lists(res, engine)
        flat, _, has_lh, has_rh, _ = _pack_landmarks(raw_pose, raw_lh, raw_rh, w, h, pad_meta)
        if has_lh or has_rh:
            frames.append(np.round(flat, 5).tolist())
        idx += 1

    cap.release()
    if len(frames) > max_frames:
        sample_idx = np.linspace(0, len(frames) - 1, max_frames).astype(int)
        frames = [frames[i] for i in sample_idx]
    return frames


def _run_videos(video_matches: dict[str, Path], engine: str, model_path: Path) -> dict[str, dict]:
    found: dict[str, dict] = {}
    if not video_matches:
        return found

    if engine == "tasks":
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        vid_options = vision.HolisticLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            min_pose_detection_confidence=0.35,
            min_pose_landmarks_confidence=0.35,
            min_hand_landmarks_confidence=0.35,
        )
        ctx = vision.HolisticLandmarker.create_from_options(vid_options)
    else:
        ctx = mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.35,
            min_tracking_confidence=0.35,
        )

    with ctx as vid_lm:
        for letter, vid_path in sorted(video_matches.items()):
            seq = _extract_video(vid_lm, vid_path, engine)
            if seq:
                found[letter] = {
                    "source": "mediapipe_video",
                    "file": str(vid_path),
                    "frames": seq,
                }
                print(f"[{letter}] video -> {len(seq)} frames ({vid_path.name})", flush=True)
    return found


def _create_image_landmarker(engine: str, model_path: Path):
    if engine == "tasks":
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        img_options = vision.HolisticLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            min_pose_detection_confidence=0.35,
            min_pose_landmarks_confidence=0.35,
            min_hand_landmarks_confidence=0.35,
        )
        return vision.HolisticLandmarker.create_from_options(img_options)

    return mp.solutions.holistic.Holistic(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.35,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip-path", default="", help="Path to Mendeley .zip (auto-detected if blank)")
    parser.add_argument("--zip-dir", default="data/raw/isl_mendeley")
    parser.add_argument("--videos-dir", default="data/raw/isl_alphabet_videos")
    parser.add_argument("--model", default="data/models/holistic_landmarker.task")
    parser.add_argument("--out", default="data/processed/isl_alphabet_landmarks.json")
    parser.add_argument("--previews-dir", default="data/processed/isl_alphabet_previews")
    parser.add_argument("--per-group", type=int, default=20, help="Images sampled per age/sleeve/variant folder")
    parser.add_argument("--e-variant", choices=["both", "E1", "E2"], default="both")
    parser.add_argument("--engine", choices=["tasks", "solutions"], default="tasks")
    parser.add_argument(
        "--letters",
        default="",
        help="Optional subset to re-extract and merge into existing JSON (e.g., --letters N,R)",
    )
    parser.add_argument(
        "--min-sep-mean",
        type=float,
        default=0.06,
        help="Min mean 2D L/R landmark gap (shoulder widths) to reject duplicate hands",
    )
    parser.add_argument(
        "--min-sep-max",
        type=float,
        default=0.12,
        help="Min max 2D L/R landmark gap (shoulder widths) to reject duplicate hands",
    )
    args = parser.parse_args()

    target_letters = _parse_letters_arg(args.letters)
    is_partial = bool(args.letters.strip())

    model_path = Path(args.model)
    if args.engine == "tasks" and not model_path.is_file():
        raise FileNotFoundError(
            f"Missing {model_path}. Run:\n"
            "  hf download litert-community/MediaPipe-HolisticLandmarker "
            "holistic_landmarker.task --local-dir data/models"
        )

    vid_root = Path(args.videos_dir)
    out_path = Path(args.out)
    preview_dir = Path(args.previews_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    # Preserve untouched letters when --letters is passed
    extracted: dict[str, dict] = {}
    if is_partial and out_path.is_file():
        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected dict JSON in {out_path}, got {type(loaded).__name__}")
        extracted = loaded
        print(
            f"Partial mode: updating {','.join(target_letters)} "
            f"(loaded {len(extracted)} existing entries from {out_path})",
            flush=True,
        )

    # Pass 1: Extract videos first (only for target_letters)
    video_matches = {
        ch: p for ch in target_letters if (p := _find_letter_video(vid_root, ch)) is not None
    }
    video_found = _run_videos(video_matches, args.engine, model_path)
    if video_found:
        extracted.update(video_found)
        out_path.write_text(json.dumps(extracted), encoding="utf-8")

    # Pass 2: Stream remaining target letters directly from the .zip
    remaining = [ch for ch in target_letters if ch not in video_found]
    if remaining:
        if args.zip_path:
            zip_path = Path(args.zip_path)
        else:
            zips = sorted(Path(args.zip_dir).glob("*.zip"))
            if not zips:
                raise FileNotFoundError(f"No .zip found inside {args.zip_dir}")
            zip_path = zips[0]

        print(
            f"Engine: {args.engine} | Archive: {zip_path.name} | "
            f"Targets: {','.join(remaining)} | "
            f"Min sep: mean>={args.min_sep_mean:.2f}, max>={args.min_sep_max:.2f}",
            flush=True,
        )

        with (
            zipfile.ZipFile(zip_path, "r") as zf,
            _create_image_landmarker(args.engine, model_path) as img_lm,
        ):
            alpha_index = _index_zip_alphabet(zf, args.e_variant)
            total_groups = sum(len(v) for v in alpha_index.values())
            print(f"Indexed {total_groups} English Alphabet subfolders across A-Z.", flush=True)

            for letter in remaining:
                groups = alpha_index.get(letter, {})
                if not groups:
                    print(f"[{letter}] not found in archive — keeping existing/fallback", flush=True)
                    continue

                sampled_entries: list[str] = []
                for group_key in sorted(groups):
                    entries = sorted(groups[group_key])
                    step = max(1, math.ceil(len(entries) / max(1, args.per_group)))
                    sampled_entries.extend(entries[::step][: args.per_group])

                print(f"[{letter}] scanning {len(sampled_entries)} images...", end=" ", flush=True)

                best_score = -1.0
                best_info = None
                best_bgr = None
                skipped_collapsed = 0

                for entry_name in sampled_entries:
                    try:
                        raw_bytes = zf.read(entry_name)
                    except Exception:
                        continue
                    orig_bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if orig_bgr is None or orig_bgr.size == 0:
                        continue

                    work_bgr = orig_bgr
                    h, w = work_bgr.shape[:2]
                    if max(w, h) < 256:
                        scale = 384.0 / max(w, h)
                        work_bgr = cv2.resize(
                            work_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC
                        )
                    padded, pad_meta = _pad_to_square(work_bgr)
                    ph, pw = padded.shape[:2]
                    rgb = np.ascontiguousarray(cv2.cvtColor(padded, cv2.COLOR_BGR2RGB))

                    if args.engine == "tasks":
                        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        res = img_lm.detect(mp_img)
                    else:
                        res = img_lm.process(rgb)

                    raw_pose, raw_lh, raw_rh = _extract_result_lists(res, args.engine)
                    flat, has_pose, has_lh, has_rh, metrics = _pack_landmarks(
                        raw_pose, raw_lh, raw_rh, pw, ph, pad_meta
                    )
                    if _is_collapsed_duplicate(
                        letter, has_lh, has_rh, metrics, args.min_sep_mean, args.min_sep_max
                    ):
                        skipped_collapsed += 1
                        continue

                    sc = _score_candidate(
                        letter,
                        has_pose,
                        has_lh,
                        has_rh,
                        metrics,
                        entry_name,
                        min_sep_mean=args.min_sep_mean,
                        min_sep_max=args.min_sep_max,
                    )
                    if sc > best_score:
                        best_score = sc
                        short_file = "/".join(entry_name.replace("\\", "/").split("/")[-4:])
                        best_info = {
                            "source": "mediapipe_image" if has_pose else "mediapipe_hands_anchored",
                            "engine": args.engine,
                            "file": short_file,
                            "groups_scanned": len(groups),
                            "samples_tested": len(sampled_entries),
                            "has_pose": has_pose,
                            "has_left_hand": has_lh,
                            "has_right_hand": has_rh,
                            "tilt": round(metrics["tilt"], 3),
                            "z_ratio": round(metrics["z_ratio"], 3),
                            "min_vis": round(metrics["min_vis"], 3),
                            "wrist_gap": round(metrics["wrist_gap"], 4)
                            if metrics["wrist_gap"] is not None
                            else None,
                            "mean_hand_sep": round(metrics["mean_hand_sep"], 4)
                            if metrics["mean_hand_sep"] is not None
                            else None,
                            "max_hand_sep": round(metrics["max_hand_sep"], 4)
                            if metrics["max_hand_sep"] is not None
                            else None,
                            "frames": [np.round(flat, 5).tolist()],
                        }
                        best_bgr = orig_bgr

                if best_info:
                    extracted[letter] = best_info
                    if best_bgr is not None:
                        cv2.imwrite(str(preview_dir / f"{letter}.jpg"), best_bgr)
                    sep_str = (
                        f"mean21={best_info['mean_hand_sep']:.3f} "
                        f"max21={best_info['max_hand_sep']:.3f} "
                        f"w2d={best_info['wrist_gap']:.3f}"
                        if best_info["mean_hand_sep"] is not None
                        else "1-hand"
                    )
                    warn = (
                        " [WARN: 1-hand only]"
                        if (letter not in SINGLE_HAND_LETTERS)
                        and not (best_info["has_left_hand"] and best_info["has_right_hand"])
                        else ""
                    )
                    print(
                        f"{best_info['source']} | pose={best_info['has_pose']} "
                        f"LH={best_info['has_left_hand']} RH={best_info['has_right_hand']} "
                        f"{sep_str} collapsed_skip={skipped_collapsed} "
                        f"tilt={best_info['tilt']:.2f} z={best_info['z_ratio']:.2f} "
                        f"score={best_score:.2f} | {best_info['file']}{warn}",
                        flush=True,
                    )
                else:
                    msg = (
                        "no non-collapsed hands detected — keeping existing entry"
                        if letter in extracted
                        else "no non-collapsed hands detected — will keep parametric fallback"
                    )
                    print(f"{msg} (collapsed_skip={skipped_collapsed})", flush=True)

                # Checkpoint after every letter
                out_path.write_text(json.dumps(extracted), encoding="utf-8")

    print(f"\nSaved {len(extracted)}/26 real MediaPipe letters to {out_path}")
    print(f"Visual preview images saved to {preview_dir}")


if __name__ == "__main__":
    main()
"""
Extract real MediaPipe 225-float landmarks for 0-9 ISL numerals directly from
the Mendeley .zip archive (no full extraction needed):
  .../ISL Images/<age group>/<sleeve group>/Numerals/{0..8,9a,9b}/*.jpg

Reuses normalization, padding, pose validation, and landmarker helpers from
scripts/extract_alphabet_mediapipe.py so Phase 5 A-Z extraction stays untouched.

Optional video overrides (highest priority):
  data/raw/isl_numeral_videos/0.mp4 (or .webm / .mov / .mkv / .avi)

Outputs:
- data/processed/isl_numeral_landmarks.json
- data/processed/isl_numeral_previews/<DIGIT>.jpg  (for visual QA)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# Ensure sibling import works when invoked from repo root or anywhere else
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import extract_alphabet_mediapipe as base  # noqa: E402

DIGITS = [str(d) for d in range(10)]


def _parse_digits_arg(raw: str) -> list[str]:
    if not raw.strip():
        return list(DIGITS)
    cleaned = [c for c in raw if c not in {",", " ", ";"}]
    invalid = sorted({c for c in cleaned if c not in DIGITS})
    if invalid:
        raise ValueError(f"Invalid --digits entries: {invalid}. Use 0-9 only (e.g., --digits 6,9).")
    selected = set(cleaned)
    return [d for d in DIGITS if d in selected]


def _index_zip_numerals(zf: zipfile.ZipFile, nine_variant: str) -> dict[str, dict[str, list[str]]]:
    valid_9 = {"9A", "9B"} if nine_variant == "both" else {nine_variant.upper()}
    single_digits = {str(d) for d in range(9)}  # "0".."8"
    index: dict[str, dict[str, list[str]]] = {d: defaultdict(list) for d in DIGITS}

    for info in zf.infolist():
        if info.is_dir():
            continue
        norm = info.filename.replace("\\", "/")
        parts = norm.split("/")
        if len(parts) < 4:
            continue
        if Path(parts[-1]).suffix.lower() not in base.IMG_EXTS:
            continue
        if "numeral" not in parts[-3].lower():
            continue

        leaf = parts[-2].strip()
        leaf_up = leaf.upper()
        if leaf in single_digits:
            target = leaf
        elif leaf_up in valid_9:
            target = "9"
        else:
            continue

        group_key = "/".join(parts[:-1])
        index[target][group_key].append(info.filename)

    return index


def _score_numeral_candidate(
    has_clean_pose: bool,
    has_lh: bool,
    has_rh: bool,
    metrics: dict,
    zip_entry: str,
) -> float:
    hand_count = int(has_lh) + int(has_rh)
    if hand_count == 0:
        return -1.0

    # Prefer clean right-hand detections for ISL numerals, while still allowing
    # full-frame images that show a resting left hand or two-handed variants.
    score = 0.0
    if has_rh and not has_lh:
        score += 10.0
    elif has_rh and has_lh:
        score += 9.0
    else:
        score += 6.0

    # Reward verified frontal poses and penalize tilt / depth skew
    if has_clean_pose:
        score += 6.0
        score += min(metrics["min_vis"] * 2.0, 2.0)
        score -= min(metrics["tilt"] * 6.0, 2.0)
        score -= min(metrics["z_ratio"] * 2.5, 2.5)

    # Reward clear unscaled hand size (wrist -> middle tip in padded image coords)
    if has_rh:
        score += min(metrics["rh_spread"] * 6.0, 2.0)
    if has_lh:
        score += min(metrics["lh_spread"] * 3.0, 1.0)

    lower_path = zip_entry.lower()
    if "adult" in lower_path:
        score += 1.0
    if "half sleeve" in lower_path or "half_sleeve" in lower_path:
        score += 0.5

    return score


def _find_digit_video(root: Path, digit: str) -> Path | None:
    if not root.is_dir():
        return None
    for ext in base.VID_EXTS:
        p = root / f"{digit}{ext}"
        if p.is_file():
            return p
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip-path", default="", help="Path to Mendeley .zip (auto-detected if blank)")
    parser.add_argument("--zip-dir", default="data/raw/isl_mendeley")
    parser.add_argument("--videos-dir", default="data/raw/isl_numeral_videos")
    parser.add_argument("--model", default="data/models/holistic_landmarker.task")
    parser.add_argument("--out", default="data/processed/isl_numeral_landmarks.json")
    parser.add_argument("--previews-dir", default="data/processed/isl_numeral_previews")
    parser.add_argument("--per-group", type=int, default=25, help="Images sampled per age/sleeve/variant folder")
    parser.add_argument("--nine-variant", choices=["both", "9a", "9b"], default="both")
    parser.add_argument("--engine", choices=["tasks", "solutions"], default="solutions")
    parser.add_argument(
        "--digits",
        default="",
        help="Optional subset to re-extract and merge into existing JSON (e.g., --digits 6,9)",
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

    target_digits = _parse_digits_arg(args.digits)
    is_partial = bool(args.digits.strip())

    model_path = Path(args.model)
    if args.engine == "tasks" and not model_path.is_file():
        raise FileNotFoundError(f"Missing {model_path}. Use --engine solutions or download the .task model.")

    vid_root = Path(args.videos_dir)
    out_path = Path(args.out)
    preview_dir = Path(args.previews_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    # Preserve untouched digits when --digits is passed
    extracted: dict[str, dict] = {}
    if is_partial and out_path.is_file():
        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected dict JSON in {out_path}, got {type(loaded).__name__}")
        extracted = loaded
        print(
            f"Partial mode: updating {','.join(target_digits)} "
            f"(loaded {len(extracted)} existing entries from {out_path})",
            flush=True,
        )

    # Pass 1: Extract optional video overrides first
    video_matches = {
        d: p for d in target_digits if (p := _find_digit_video(vid_root, d)) is not None
    }
    video_found = base._run_videos(video_matches, args.engine, model_path)
    if video_found:
        extracted.update(video_found)
        out_path.write_text(json.dumps(extracted), encoding="utf-8")

    # Pass 2: Stream remaining target digits directly from the .zip
    remaining = [d for d in target_digits if d not in video_found]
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
            f"Targets: {','.join(remaining)} | 9-variant: {args.nine_variant} | "
            f"Min sep: mean>={args.min_sep_mean:.2f}, max>={args.min_sep_max:.2f}",
            flush=True,
        )

        with (
            zipfile.ZipFile(zip_path, "r") as zf,
            base._create_image_landmarker(args.engine, model_path) as img_lm,
        ):
            num_index = _index_zip_numerals(zf, args.nine_variant)
            total_groups = sum(len(v) for v in num_index.values())
            print(f"Indexed {total_groups} Numerals subfolders across 0-9.", flush=True)

            for digit in remaining:
                groups = num_index.get(digit, {})
                if not groups:
                    print(f"[{digit}] not found in archive — keeping existing/fallback", flush=True)
                    continue

                sampled_entries: list[str] = []
                for group_key in sorted(groups):
                    entries = sorted(groups[group_key])
                    step = max(1, math.ceil(len(entries) / max(1, args.per_group)))
                    sampled_entries.extend(entries[::step][: args.per_group])

                print(f"[{digit}] scanning {len(sampled_entries)} images...", end=" ", flush=True)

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
                    padded, pad_meta = base._pad_to_square(work_bgr)
                    ph, pw = padded.shape[:2]
                    rgb = np.ascontiguousarray(cv2.cvtColor(padded, cv2.COLOR_BGR2RGB))

                    if args.engine == "tasks":
                        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        res = img_lm.detect(mp_img)
                    else:
                        res = img_lm.process(rgb)

                    raw_pose, raw_lh, raw_rh = base._extract_result_lists(res, args.engine)
                    flat, has_pose, has_lh, has_rh, metrics = base._pack_landmarks(
                        raw_pose, raw_lh, raw_rh, pw, ph, pad_meta
                    )

                    # Reject collapsed duplicate hands if both L/R were detected
                    if base._is_collapsed_duplicate(
                        digit, has_lh, has_rh, metrics, args.min_sep_mean, args.min_sep_max
                    ):
                        skipped_collapsed += 1
                        continue

                    sc = _score_numeral_candidate(has_pose, has_lh, has_rh, metrics, entry_name)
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
                    extracted[digit] = best_info
                    if best_bgr is not None:
                        cv2.imwrite(str(preview_dir / f"{digit}.jpg"), best_bgr)
                    sep_str = (
                        f"mean21={best_info['mean_hand_sep']:.3f} "
                        f"max21={best_info['max_hand_sep']:.3f} "
                        f"w2d={best_info['wrist_gap']:.3f}"
                        if best_info["mean_hand_sep"] is not None
                        else "1-hand"
                    )
                    print(
                        f"{best_info['source']} | pose={best_info['has_pose']} "
                        f"LH={best_info['has_left_hand']} RH={best_info['has_right_hand']} "
                        f"{sep_str} collapsed_skip={skipped_collapsed} "
                        f"tilt={best_info['tilt']:.2f} z={best_info['z_ratio']:.2f} "
                        f"score={best_score:.2f} | {best_info['file']}",
                        flush=True,
                    )
                else:
                    msg = (
                        "no clean hands detected — keeping existing entry"
                        if digit in extracted
                        else "no clean hands detected — will keep parametric fallback"
                    )
                    print(f"{msg} (collapsed_skip={skipped_collapsed})", flush=True)

                # Checkpoint after every digit
                out_path.write_text(json.dumps(extracted), encoding="utf-8")

    print(f"\nSaved {len(extracted)}/10 real MediaPipe numerals to {out_path}")
    print(f"Visual preview images saved to {preview_dir}")


if __name__ == "__main__":
    main()
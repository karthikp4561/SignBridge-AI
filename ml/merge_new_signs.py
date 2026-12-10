import json
import os
import re
import shutil
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

RAW_DIR = Path("data/raw/Adjectives")
PROCESSED_DIR = Path("data/processed")
BACKUP_DIR = Path("data/processed_backup_50")
SEQUENCE_LENGTH = 30
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}

mp_holistic = mp.solutions.holistic


def clean_sign_name(folder_name: str) -> str:
    # Converts "1. loud" -> "loud", "5. Beautiful" -> "beautiful"
    cleaned = re.sub(r"^\d+\.\s*", "", folder_name).strip().lower()
    return cleaned


def extract_video_sequence(video_path: Path, holistic) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    frames_kp = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)

        parts = {
            "pose": np.zeros((33, 3), dtype=np.float32),
            "left_hand": np.zeros((21, 3), dtype=np.float32),
            "right_hand": np.zeros((21, 3), dtype=np.float32),
        }

        if results.pose_landmarks:
            parts["pose"] = np.array(
                [[lm.x, lm.y, lm.z] for lm in results.pose_landmarks.landmark],
                dtype=np.float32,
            )
        if results.left_hand_landmarks:
            parts["left_hand"] = np.array(
                [[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark],
                dtype=np.float32,
            )
        if results.right_hand_landmarks:
            parts["right_hand"] = np.array(
                [[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark],
                dtype=np.float32,
            )

        # Shoulder normalization (matches ml/realtime_inference.py & backend/main.py)
        left_sh, right_sh = parts["pose"][11], parts["pose"][12]
        if np.any(left_sh) and np.any(right_sh):
            origin = (left_sh + right_sh) / 2.0
            scale = float(np.linalg.norm(left_sh[:2] - right_sh[:2]))
            if scale < 1e-6:
                scale = 1.0
            for key in parts:
                mask = np.any(parts[key] != 0.0, axis=1)
                parts[key][mask] = (parts[key][mask] - origin) / scale

        kp = np.concatenate(
            [parts["pose"].flatten(), parts["left_hand"].flatten(), parts["right_hand"].flatten()]
        )
        frames_kp.append(kp)

    cap.release()

    if len(frames_kp) < 5:
        return None

    arr = np.array(frames_kp, dtype=np.float32)
    indices = np.linspace(0, len(arr) - 1, SEQUENCE_LENGTH).astype(int)
    return arr[indices]


def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Missing folder: {RAW_DIR}")

    # 1. Backup original 50-sign processed data once
    if not BACKUP_DIR.exists():
        shutil.copytree(PROCESSED_DIR, BACKUP_DIR)
        print(f"Backed up original dataset to {BACKUP_DIR}")

    # 2. Load existing processed arrays & label map
    with open(PROCESSED_DIR / "label_map.json", "r") as f:
        label_map = json.load(f)

    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    X_val = np.load(PROCESSED_DIR / "X_val.npy")
    y_val = np.load(PROCESSED_DIR / "y_val.npy")
    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")

    new_X_tr, new_y_tr = [], []
    new_X_va, new_y_va = [], []
    new_X_te, new_y_te = [], []

    next_id = max(label_map.values()) + 1
    rng = np.random.default_rng(42)

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        for sign_dir in sorted(RAW_DIR.iterdir()):
            if not sign_dir.is_dir():
                continue

            sign_name = clean_sign_name(sign_dir.name)
            if sign_name in label_map:
                class_id = label_map[sign_name]
                status = "existing"
            else:
                class_id = next_id
                label_map[sign_name] = class_id
                next_id += 1
                status = "NEW"

            videos = [p for p in sorted(sign_dir.iterdir()) if p.suffix.lower() in VIDEO_EXTS]
            seqs = []
            for vid in videos:
                seq = extract_video_sequence(vid, holistic)
                if seq is not None:
                    seqs.append(seq)

            if not seqs:
                print(f"[SKIP] {sign_name}: no valid videos found")
                continue

            # Shuffle and split 70% train / 15% val / 15% test
            idx = rng.permutation(len(seqs))
            seqs = [seqs[i] for i in idx]
            n = len(seqs)
            n_val = max(1, int(n * 0.15))
            n_test = max(1, int(n * 0.15))
            n_train = max(1, n - n_val - n_test)

            for s in seqs[:n_train]:
                new_X_tr.append(s)
                new_y_tr.append(class_id)
            for s in seqs[n_train : n_train + n_val]:
                new_X_va.append(s)
                new_y_va.append(class_id)
            for s in seqs[n_train + n_val :]:
                new_X_te.append(s)
                new_y_te.append(class_id)

            print(
                f"[{status}] '{sign_name}' (id={class_id}): "
                f"{n_train} train, {n_val} val, {len(seqs) - n_train - n_val} test"
            )

    # 3. Concatenate and save
    if new_X_tr:
        X_train = np.concatenate([X_train, np.array(new_X_tr, dtype=np.float32)], axis=0)
        y_train = np.concatenate([y_train, np.array(new_y_tr, dtype=y_train.dtype)], axis=0)
    if new_X_va:
        X_val = np.concatenate([X_val, np.array(new_X_va, dtype=np.float32)], axis=0)
        y_val = np.concatenate([y_val, np.array(new_y_va, dtype=y_val.dtype)], axis=0)
    if new_X_te:
        X_test = np.concatenate([X_test, np.array(new_X_te, dtype=np.float32)], axis=0)
        y_test = np.concatenate([y_test, np.array(new_y_te, dtype=y_test.dtype)], axis=0)

    np.save(PROCESSED_DIR / "X_train.npy", X_train)
    np.save(PROCESSED_DIR / "y_train.npy", y_train)
    np.save(PROCESSED_DIR / "X_val.npy", X_val)
    np.save(PROCESSED_DIR / "y_val.npy", y_val)
    np.save(PROCESSED_DIR / "X_test.npy", X_test)
    np.save(PROCESSED_DIR / "y_test.npy", y_test)

    with open(PROCESSED_DIR / "label_map.json", "w") as f:
        json.dump(label_map, f, indent=2)

    print("\nMerge complete!")
    print(f"Total classes: {len(label_map)}")
    print(f"Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")


if __name__ == "__main__":
    main()
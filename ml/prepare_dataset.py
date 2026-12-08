import os
import json
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split

PARQUET_ROOT = "data/landmarks/include_parquet/keypoints"
OUT_DIR = "data/processed"
SEQUENCE_LENGTH = 30
TOP_N_CLASSES = 50  # Start with top 50 signs; set to 100 or None (all 263) later

# Landmark counts per type
LANDMARK_TYPES = [
    ("pose", 33),
    ("left_hand", 21),
    ("right_hand", 21),
]
NUM_FEATURES = sum(count * 3 for _, count in LANDMARK_TYPES)  # 225 features/frame


def parquet_to_sequence(path, target_len=SEQUENCE_LENGTH):
    df = pd.read_parquet(path, columns=["frame", "type", "landmark_index", "x", "y", "z"])
    df = df[df["type"].isin(["pose", "left_hand", "right_hand"])]
    df[["x", "y", "z"]] = df[["x", "y", "z"]].fillna(0.0)

    frames = sorted(df["frame"].unique())
    if len(frames) == 0:
        return np.zeros((target_len, NUM_FEATURES), dtype=np.float32)

    # Sample or keep frame indices
    if len(frames) >= target_len:
        idx = np.linspace(0, len(frames) - 1, target_len, dtype=int)
        selected_frames = [frames[i] for i in idx]
    else:
        selected_frames = frames

    seq = np.zeros((target_len, NUM_FEATURES), dtype=np.float32)
    grouped = df[df["frame"].isin(selected_frames)].groupby("frame")

    for t, f_idx in enumerate(selected_frames):
        if f_idx not in grouped.groups:
            continue
        fdf = grouped.get_group(f_idx)

        # Build arrays for pose, left_hand, right_hand
        parts = {}
        for ltype, count in LANDMARK_TYPES:
            arr = np.zeros((count, 3), dtype=np.float32)
            sub = fdf[fdf["type"] == ltype]
            if not sub.empty:
                valid = sub[sub["landmark_index"] < count]
                arr[valid["landmark_index"].values] = valid[["x", "y", "z"]].values
            parts[ltype] = arr

        # Normalize relative to shoulders (pose indices 11 & 12)
        pose = parts["pose"]
        left_sh, right_sh = pose[11], pose[12]
        if np.any(left_sh) and np.any(right_sh):
            origin = (left_sh + right_sh) / 2.0
            scale = float(np.linalg.norm(left_sh[:2] - right_sh[:2]))
            if scale < 1e-6:
                scale = 1.0
            for ltype in parts:
                mask = np.any(parts[ltype] != 0.0, axis=1)
                parts[ltype][mask] = (parts[ltype][mask] - origin) / scale

        seq[t] = np.concatenate([parts[ltype].flatten() for ltype, _ in LANDMARK_TYPES])

    return seq


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Collect all sign folders and their parquet files
    sign_files = {}
    for path in glob.glob(os.path.join(PARQUET_ROOT, "*", "*", "*.parquet")):
        sign_name = os.path.basename(os.path.dirname(path))
        sign_files.setdefault(sign_name, []).append(path)

    # Sort signs by number of samples (descending) and pick TOP_N_CLASSES
    sorted_signs = sorted(sign_files.items(), key=lambda x: len(x[1]), reverse=True)
    if TOP_N_CLASSES is not None:
        sorted_signs = sorted_signs[:TOP_N_CLASSES]

    class_names = sorted([s for s, _ in sorted_signs])
    label_map = {name: idx for idx, name in enumerate(class_names)}

    X_list, y_list = [], []
    print(f"Processing {len(class_names)} classes...")
    for sign_name in tqdm(class_names, desc="Converting parquet -> numpy"):
        label = label_map[sign_name]
        for fpath in sign_files[sign_name]:
            X_list.append(parquet_to_sequence(fpath))
            y_list.append(label)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)

    # 70% train, 15% val, 15% test (stratified)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    np.save(os.path.join(OUT_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(OUT_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(OUT_DIR, "X_val.npy"), X_val)
    np.save(os.path.join(OUT_DIR, "y_val.npy"), y_val)
    np.save(os.path.join(OUT_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(OUT_DIR, "y_test.npy"), y_test)

    with open(os.path.join(OUT_DIR, "label_map.json"), "w") as f:
        json.dump(label_map, f, indent=2)

    print("\nDone! Dataset shapes:")
    print(f"  Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")
    print(f"  Saved to: {OUT_DIR}/")


if __name__ == "__main__":
    main()
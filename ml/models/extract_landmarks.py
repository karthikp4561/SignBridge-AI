import os
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

RAW_DATA_DIR = "data/raw"
LANDMARKS_DIR = "data/landmarks"
SEQUENCE_LENGTH = 30

mp_holistic = mp.solutions.holistic


def normalize_landmarks(landmarks, origin, scale):
    """Center landmarks at origin (shoulder midpoint) and scale by shoulder width."""
    if scale < 1e-6:
        scale = 1.0
    landmarks = landmarks.copy()
    landmarks[:, 0] = (landmarks[:, 0] - origin[0]) / scale
    landmarks[:, 1] = (landmarks[:, 1] - origin[1]) / scale
    landmarks[:, 2] = (landmarks[:, 2] - origin[2]) / scale
    return landmarks


def extract_keypoints(results):
    # Default origin and scale if pose is missing
    origin = np.array([0.5, 0.5, 0.0], dtype=np.float32)
    scale = 1.0

    if results.pose_landmarks:
        pose_arr = np.array(
            [[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark],
            dtype=np.float32,
        )
        # Left shoulder = 11, Right shoulder = 12
        left_sh = pose_arr[11, :3]
        right_sh = pose_arr[12, :3]
        origin = (left_sh + right_sh) / 2.0
        scale = float(np.linalg.norm(left_sh[:2] - right_sh[:2]))
        pose_arr[:, :3] = normalize_landmarks(pose_arr[:, :3], origin, scale)
        pose = pose_arr.flatten()
    else:
        pose = np.zeros(33 * 4, dtype=np.float32)

    if results.face_landmarks:
        face_arr = np.array(
            [[res.x, res.y, res.z] for res in results.face_landmarks.landmark], dtype=np.float32
        )
        face = normalize_landmarks(face_arr, origin, scale).flatten()
    else:
        face = np.zeros(468 * 3, dtype=np.float32)

    if results.left_hand_landmarks:
        lh_arr = np.array(
            [[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark], dtype=np.float32
        )
        lh = normalize_landmarks(lh_arr, origin, scale).flatten()
    else:
        lh = np.zeros(21 * 3, dtype=np.float32)

    if results.right_hand_landmarks:
        rh_arr = np.array(
            [[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark], dtype=np.float32
        )
        rh = normalize_landmarks(rh_arr, origin, scale).flatten()
    else:
        rh = np.zeros(21 * 3, dtype=np.float32)

    return np.concatenate([pose, face, lh, rh])  # 1,662 features


def sample_or_pad(frames, target_len=SEQUENCE_LENGTH):
    num_frames = len(frames)
    if num_frames == 0:
        return np.zeros((target_len, 1662), dtype=np.float32)
    if num_frames >= target_len:
        indices = np.linspace(0, num_frames - 1, target_len, dtype=int)
        return np.array([frames[i] for i in indices], dtype=np.float32)
    pad = np.zeros((target_len - num_frames, 1662), dtype=np.float32)
    return np.vstack([np.array(frames, dtype=np.float32), pad])


def process_video(video_path, holistic):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(image)
        frames.append(extract_keypoints(results))
    cap.release()
    return sample_or_pad(frames)


def main():
    os.makedirs(LANDMARKS_DIR, exist_ok=True)
    classes = sorted(
        [d for d in os.listdir(RAW_DATA_DIR) if os.path.isdir(os.path.join(RAW_DATA_DIR, d))]
    )

    if not classes:
        print(f"No sign folders found in '{RAW_DATA_DIR}'. Add video folders first.")
        return

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        for sign_class in classes:
            src_dir = os.path.join(RAW_DATA_DIR, sign_class)
            dst_dir = os.path.join(LANDMARKS_DIR, sign_class)
            os.makedirs(dst_dir, exist_ok=True)

            videos = [f for f in os.listdir(src_dir) if f.lower().endswith((".mp4", ".mov", ".avi"))]
            for vid in tqdm(videos, desc=f"Extracting {sign_class}"):
                out_path = os.path.join(dst_dir, os.path.splitext(vid)[0] + ".npy")
                if os.path.exists(out_path):
                    continue
                seq = process_video(os.path.join(src_dir, vid), holistic)
                np.save(out_path, seq)

    print("Landmark extraction complete!")


if __name__ == "__main__":
    main()
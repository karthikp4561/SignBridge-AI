import json
from collections import deque
import cv2
import numpy as np
import mediapipe as mp
import torch
import torch.nn.functional as F
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from backend.services.nlp_tts import GlossToSpeechService

from models.architectures import SignTransformer

MODEL_PATH = "ml/models/checkpoints/best_transformer.pt"
LABEL_MAP_PATH = "data/processed/label_map.json"
SEQUENCE_LENGTH = 30
CONFIDENCE_THRESHOLD = 0.60

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


def extract_normalized_keypoints(results):
    parts = {
        "pose": np.zeros((33, 3), dtype=np.float32),
        "left_hand": np.zeros((21, 3), dtype=np.float32),
        "right_hand": np.zeros((21, 3), dtype=np.float32),
    }

    if results.pose_landmarks:
        parts["pose"] = np.array(
            [[res.x, res.y, res.z] for res in results.pose_landmarks.landmark], dtype=np.float32
        )
    if results.left_hand_landmarks:
        parts["left_hand"] = np.array(
            [[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark], dtype=np.float32
        )
    if results.right_hand_landmarks:
        parts["right_hand"] = np.array(
            [[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark], dtype=np.float32
        )

    # Normalize relative to shoulders (pose indices 11 & 12)
    left_sh, right_sh = parts["pose"][11], parts["pose"][12]
    if np.any(left_sh) and np.any(right_sh):
        origin = (left_sh + right_sh) / 2.0
        scale = float(np.linalg.norm(left_sh[:2] - right_sh[:2]))
        if scale < 1e-6:
            scale = 1.0
        for key in parts:
            mask = np.any(parts[key] != 0.0, axis=1)
            parts[key][mask] = (parts[key][mask] - origin) / scale

    return np.concatenate([parts["pose"].flatten(), parts["left_hand"].flatten(), parts["right_hand"].flatten()])


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(LABEL_MAP_PATH, "r") as f:
        label_map = json.load(f)
    idx_to_label = {v: k for k, v in label_map.items()}
    print(f"Loaded {len(idx_to_label)} signs. Sample signs:", list(label_map.keys())[:10])

    model = SignTransformer(input_dim=225, num_classes=len(idx_to_label)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    sequence = deque(maxlen=SEQUENCE_LENGTH)
    recent_preds = deque(maxlen=8)
    sentence = []
    nlp_tts = GlossToSpeechService()
    spoken_sentence = ""
    current_label = "Waiting..."
    current_conf = 0.0

    cap = cv2.VideoCapture(0)
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(image)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # Draw hand and pose landmarks
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)

            hands_visible = results.left_hand_landmarks or results.right_hand_landmarks
            if hands_visible:
             keypoints = extract_normalized_keypoints(results)
             sequence.append(keypoints)

             if len(sequence) < SEQUENCE_LENGTH:
                 current_label = f"Collecting ({len(sequence)}/{SEQUENCE_LENGTH})..."
                 current_conf = 0.0
             else:
                 inp = torch.tensor(np.array([sequence]), dtype=torch.float32, device=device)
                 with torch.no_grad():
                     probs = F.softmax(model(inp), dim=1)[0]
                     conf, pred_idx = torch.max(probs, dim=0)
                     current_conf = conf.item()
                     pred_label = idx_to_label[pred_idx.item()]

                 if current_conf >= CONFIDENCE_THRESHOLD:
                     current_label = pred_label
                     recent_preds.append(pred_label)
                     if len(recent_preds) == 8 and len(set(recent_preds)) == 1:
                         if not sentence or sentence[-1] != pred_label:
                             sentence.append(pred_label)
                             sentence = sentence[-5:]
                 else:
                     current_label = f"Low conf: {pred_label}"

            # UI Overlay
            cv2.rectangle(image, (0, 0), (640, 80), (30, 30, 30), -1)
            cv2.putText(
                image,
                f"Sign: {current_label} ({current_conf*100:.1f}%)",
                (15, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 120),
                2,
            )
            cv2.putText(
                image,
                "Glosses: " + " ".join(sentence),
                (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow("SignBridge AI - Live Recognition (C=Clear, Q=Quit)", image)
            key = cv2.waitKey(10) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("c"), ord("C")):
                sentence.clear()
                sequence.clear()
            elif key in (ord("s"), ord("S")):
                if sentence:
                    spoken_sentence = nlp_tts.glosses_to_sentence(sentence)
                    print(f"Glosses: {sentence} -> Sentence: {spoken_sentence}")
                    nlp_tts.speak_async(spoken_sentence)
                else:
                    print("No glosses collected yet to speak.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
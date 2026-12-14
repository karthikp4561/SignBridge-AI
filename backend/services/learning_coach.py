import json
from datetime import datetime, timedelta
import numpy as np
from scipy.spatial.distance import euclidean
from fastdtw import fastdtw

DATA_DIR = "data/processed"

# Feature slices inside the 225-feature vector per frame:
# Upper Pose (landmarks 0..22: head, shoulders, elbows, wrists): 23*3 = 69 (0:69)
# Lower Pose (landmarks 23..32: hips, knees, ankles — excluded so seated framing matches standing): 69:99
# Left Hand: 21*3 = 63 (99:162) | Right Hand: 21*3 = 63 (162:225)
UPPER_POSE_SLICE = slice(0, 69)
LH_SLICE = slice(99, 162)
RH_SLICE = slice(162, 225)


class LearningCoachService:
    def __init__(self, data_dir=DATA_DIR):
        with open(f"{data_dir}/label_map.json", "r") as f:
            self.label_map = json.load(f)
        self.X_ref = np.load(f"{data_dir}/X_train.npy")
        self.y_ref = np.load(f"{data_dir}/y_train.npy")

    def get_reference_sequence(self, sign_name: str) -> np.ndarray:
        """Return the mean reference sequence for a given sign."""
        if sign_name not in self.label_map:
            raise ValueError(f"Unknown sign: {sign_name}")
        idx = self.label_map[sign_name]
        samples = self.X_ref[self.y_ref == idx]
        return samples.mean(axis=0)

    def _wrist_centered_hand(self, seq: np.ndarray, hand_slice: slice) -> np.ndarray:
        """Subtract wrist (landmark 0) from each detected hand frame so finger shape is desk/height invariant."""
        hand = seq[:, hand_slice].reshape(-1, 21, 3).copy()
        active_mask = np.any(hand != 0.0, axis=(1, 2))
        if np.any(active_mask):
            wrists = hand[active_mask, 0:1, :]
            hand[active_mask] = hand[active_mask] - wrists
        return hand.reshape(-1, 63)

    def _is_hand_active(self, seq: np.ndarray, hand_slice: slice) -> bool:
        """Return True if this hand participates actively in the sign."""
        hand = seq[:, hand_slice]
        detected_ratio = np.mean(np.any(hand != 0.0, axis=1))
        return bool(detected_ratio >= 0.20)

    def _dtw_mean_dist(self, arr_a: np.ndarray, arr_b: np.ndarray) -> float:
        dist, path = fastdtw(arr_a, arr_b, dist=euclidean)
        return dist / max(len(path), 1)

    def evaluate_attempt(self, learner_seq: np.ndarray, target_sign: str) -> dict:
        """Score a learner's (30, 225) sequence using seated/standing-invariant upper-body & handshape DTW."""
        if target_sign not in self.label_map:
            raise ValueError(f"Unknown sign: {target_sign}")
        idx = self.label_map[target_sign]
        ref_samples = self.X_ref[self.y_ref == idx]

        learner_pose = learner_seq[:, UPPER_POSE_SLICE]
        learner_lh = self._wrist_centered_hand(learner_seq, LH_SLICE)
        learner_rh = self._wrist_centered_hand(learner_seq, RH_SLICE)

        best_result = None
        for ref_seq in ref_samples:
            ref_pose = ref_seq[:, UPPER_POSE_SLICE]
            ref_lh = self._wrist_centered_hand(ref_seq, LH_SLICE)
            ref_rh = self._wrist_centered_hand(ref_seq, RH_SLICE)

            pose_err = self._dtw_mean_dist(learner_pose, ref_pose)
            lh_err = self._dtw_mean_dist(learner_lh, ref_lh)
            rh_err = self._dtw_mean_dist(learner_rh, ref_rh)

            # Weight active signing hand(s) higher so a resting hand on a desk does not penalize 1-handed signs
            lh_active = self._is_hand_active(ref_seq, LH_SLICE)
            rh_active = self._is_hand_active(ref_seq, RH_SLICE)

            if lh_active and rh_active:
                w_pose, w_lh, w_rh = 0.35, 0.325, 0.325
            elif rh_active and not lh_active:
                w_pose, w_lh, w_rh = 0.35, 0.10, 0.55
            elif lh_active and not rh_active:
                w_pose, w_lh, w_rh = 0.35, 0.55, 0.10
            else:
                w_pose, w_lh, w_rh = 0.40, 0.30, 0.30

            total_err = w_pose * pose_err + w_lh * lh_err + w_rh * rh_err

            if best_result is None or total_err < best_result[0]:
                best_result = (total_err, pose_err, lh_err, rh_err, lh_active, rh_active)

        total_err, pose_err, lh_err, rh_err, lh_active, rh_active = best_result

        # Map DTW error to 0-100 score
        score = int(round(100 * np.exp(-0.24 * total_err)))
        score = max(0, min(100, score))

        feedback = []
        if score >= 80:
            feedback.append("Great job! Your handshape and movement closely match the reference.")
        else:
            if rh_active and rh_err > 1.8:
                feedback.append("Right hand shape or finger curl needs adjustment.")
            if lh_active and lh_err > 1.8:
                feedback.append("Left hand shape or finger curl needs adjustment.")
            if pose_err > 2.0:
                feedback.append("Check your arm/wrist movement range and upper-body framing.")
            if not feedback:
                feedback.append("Good attempt—try slowing down slightly for smoother alignment.")

        return {
            "target_sign": target_sign,
            "score": score,
            "feedback": feedback,
            "region_errors": {
                "pose": round(float(pose_err), 3),
                "left_hand": round(float(lh_err), 3),
                "right_hand": round(float(rh_err), 3),
            },
        }


def sm2_schedule(score: int, repetitions: int = 0, interval: int = 1, ease_factor: float = 2.5) -> dict:
    """SM-2 spaced repetition scheduler based on 0-100 sign score."""
    quality = min(5, int(score // 20))

    if quality < 3:
        repetitions = 0
        interval = 1
    else:
        if repetitions == 0:
            interval = 1
        elif repetitions == 1:
            interval = 6
        else:
            interval = int(round(interval * ease_factor))
        repetitions += 1

    ease_factor = max(1.3, ease_factor + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02)))
    next_review = (datetime.now() + timedelta(days=interval)).strftime("%Y-%m-%d")

    return {
        "repetitions": repetitions,
        "interval_days": interval,
        "ease_factor": round(ease_factor, 2),
        "next_review_date": next_review,
    }


if __name__ == "__main__":
    coach = LearningCoachService()
    X_test = np.load(f"{DATA_DIR}/X_test.npy")
    y_test = np.load(f"{DATA_DIR}/y_test.npy")
    idx_to_label = {v: k for k, v in coach.label_map.items()}

    sample_sign = idx_to_label[y_test[0]]
    res_match = coach.evaluate_attempt(X_test[0], sample_sign)
    print("Matching sign test:", res_match)
    print("Next review schedule:", sm2_schedule(res_match["score"]))

    wrong_sign = idx_to_label[(y_test[0] + 1) % len(idx_to_label)]
    res_wrong = coach.evaluate_attempt(X_test[0], wrong_sign)
    print("\nWrong sign test:", res_wrong)
    print("Next review schedule:", sm2_schedule(res_wrong["score"]))
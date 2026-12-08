import json
from datetime import datetime, timedelta
import numpy as np
from scipy.spatial.distance import euclidean
from fastdtw import fastdtw

DATA_DIR = "data/processed"

# Feature slices inside the 225-feature vector per frame:
# Pose: 33*3 = 99 (0:99) | Left Hand: 21*3 = 63 (99:162) | Right Hand: 21*3 = 63 (162:225)
POSE_SLICE = slice(0, 99)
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

    def _region_dtw(self, seq_a: np.ndarray, seq_b: np.ndarray, feat_slice: slice) -> float:
        dist, path = fastdtw(seq_a[:, feat_slice], seq_b[:, feat_slice], dist=euclidean)
        return dist / max(len(path), 1)

    def evaluate_attempt(self, learner_seq: np.ndarray, target_sign: str) -> dict:
        """Score a learner's (30, 225) sequence against the closest reference sample."""
        if target_sign not in self.label_map:
            raise ValueError(f"Unknown sign: {target_sign}")
        idx = self.label_map[target_sign]
        ref_samples = self.X_ref[self.y_ref == idx]

        # Find the closest reference sample to avoid averaging-blur across signers
        best_result = None
        for ref_seq in ref_samples:
            pose_err = self._region_dtw(learner_seq, ref_seq, POSE_SLICE)
            lh_err = self._region_dtw(learner_seq, ref_seq, LH_SLICE)
            rh_err = self._region_dtw(learner_seq, ref_seq, RH_SLICE)
            total_err = 0.2 * pose_err + 0.4 * lh_err + 0.4 * rh_err

            if best_result is None or total_err < best_result[0]:
                best_result = (total_err, pose_err, lh_err, rh_err)

        total_err, pose_err, lh_err, rh_err = best_result

        # Map DTW error to 0-100 score
        score = int(round(100 * np.exp(-0.12 * total_err)))
        score = max(0, min(100, score))

        feedback = []
        if score >= 80:
            feedback.append("Great job! Your handshape and movement closely match the reference.")
        else:
            if rh_err > 2.2:
                feedback.append("Right hand shape or position needs adjustment.")
            if lh_err > 2.2:
                feedback.append("Left hand shape or position needs adjustment.")
            if pose_err > 2.2:
                feedback.append("Check your arm/shoulder posture and movement range.")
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
    # Convert 0-100 score to SM-2 quality (0-5)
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

    # Test 1: Matching sign (should score high)
    sample_sign = idx_to_label[y_test[0]]
    res_match = coach.evaluate_attempt(X_test[0], sample_sign)
    print("Matching sign test:", res_match)
    print("Next review schedule:", sm2_schedule(res_match["score"]))

    # Test 2: Wrong sign (should score low and give feedback)
    wrong_sign = idx_to_label[(y_test[0] + 1) % len(idx_to_label)]
    res_wrong = coach.evaluate_attempt(X_test[0], wrong_sign)
    print("\nWrong sign test:", res_wrong)
    print("Next review schedule:", sm2_schedule(res_wrong["score"]))
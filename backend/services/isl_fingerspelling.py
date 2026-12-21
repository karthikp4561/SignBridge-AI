"""
ISL A-Z fingerspelling and 0-9 numeral sequence builder.

Uses real MediaPipe 225-float landmarks cached in:
  - data/processed/isl_alphabet_landmarks.json
  - data/processed/isl_numeral_landmarks.json
and automatically falls back to lightweight parametric poses for any missing symbol.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REAL_ALPHA_PATH = _REPO_ROOT / "data" / "processed" / "isl_alphabet_landmarks.json"
_REAL_NUMERAL_PATH = _REPO_ROOT / "data" / "processed" / "isl_numeral_landmarks.json"
_REAL_CACHE: dict = {"mtime": -1.0, "data": {}}
_NUMERAL_CACHE: dict = {"mtime": -1.0, "data": {}}

ISL_ALPHABET: dict[str, dict] = {
    "a": {"two_handed": True, "hint": "Left hand open, right index touches left thumb tip."},
    "b": {"two_handed": True, "hint": "Touch both hands together forming twin loops at chest level."},
    "c": {"two_handed": False, "hint": "Single-handed curved C shape with the right hand."},
    "d": {"two_handed": True, "hint": "Left index upright, right thumb and index curve onto it."},
    "e": {"two_handed": True, "hint": "Right index touches tip of raised left index finger."},
    "f": {"two_handed": True, "hint": "Cross extended index and middle fingers across left hand."},
    "g": {"two_handed": True, "hint": "Stack closed fists vertically, right over left."},
    "h": {"two_handed": True, "hint": "Slide flat right palm forward over flat left palm."},
    "i": {"two_handed": True, "hint": "Right index touches tip of left middle finger."},
    "j": {"two_handed": True, "hint": "Trace down the left palm toward the thumb (static end-frame)."},
    "k": {"two_handed": True, "hint": "Hook bent right index finger against upright left index."},
    "l": {"two_handed": True, "hint": "Place upright right index across center of open left palm."},
    "m": {"two_handed": True, "hint": "Lay three extended right fingers across open left palm."},
    "n": {"two_handed": True, "hint": "Lay two extended right fingers across open left palm."},
    "o": {"two_handed": True, "hint": "Right index touches tip of left ring finger."},
    "p": {"two_handed": True, "hint": "Circle right thumb and index against upright left index tip."},
    "q": {"two_handed": True, "hint": "Hook right index onto left thumb-index ring."},
    "r": {"two_handed": True, "hint": "Curve right index across open left palm."},
    "s": {"two_handed": True, "hint": "Link bent right and left pinky fingers together."},
    "t": {"two_handed": True, "hint": "Touch right index to lower heel of flat left palm."},
    "u": {"two_handed": True, "hint": "Right index touches tip of left pinky finger."},
    "v": {"two_handed": True, "hint": "Place right V-fingers across open left palm."},
    "w": {"two_handed": True, "hint": "Interlock spread fingers of both hands pointing up."},
    "x": {"two_handed": True, "hint": "Cross both extended index fingers into an X."},
    "y": {"two_handed": True, "hint": "Place right index in the web between left thumb and index."},
    "z": {"two_handed": True, "hint": "Touch angled right palm/fingertips across open left palm."},
}

ISL_NUMERALS: dict[str, dict] = {
    "0": {"two_handed": False, "hint": "Single-handed closed fist / zero shape (right hand)."},
    "1": {"two_handed": False, "hint": "Raise right index finger; curl the remaining fingers."},
    "2": {"two_handed": False, "hint": "Raise right index and middle fingers together in a V."},
    "3": {"two_handed": False, "hint": "Raise three fingers on the right hand."},
    "4": {"two_handed": False, "hint": "Raise four right fingers with the thumb folded across."},
    "5": {"two_handed": False, "hint": "Open all five fingers of the right hand facing forward."},
    "6": {"two_handed": False, "hint": "ISL numeral 6 handshape with the right hand (verify vs preview)."},
    "7": {"two_handed": False, "hint": "ISL numeral 7 handshape with the right hand (verify vs preview)."},
    "8": {"two_handed": False, "hint": "ISL numeral 8 handshape with the right hand (verify vs preview)."},
    "9": {"two_handed": False, "hint": "ISL numeral 9 handshape (9a variant; verify vs preview)."},
}

ISL_SYMBOLS: dict[str, dict] = {**ISL_ALPHABET, **ISL_NUMERALS}

_NUMERAL_FALLBACK_CURLS: dict[str, list[float]] = {
    "0": [0.85, 0.85, 0.85, 0.85, 0.85],
    "1": [0.85, 0.05, 0.85, 0.85, 0.85],
    "2": [0.85, 0.05, 0.05, 0.85, 0.85],
    "3": [0.85, 0.05, 0.05, 0.05, 0.85],
    "4": [0.85, 0.05, 0.05, 0.05, 0.05],
    "5": [0.05, 0.05, 0.05, 0.05, 0.05],
    "6": [0.85, 0.85, 0.85, 0.85, 0.05],
    "7": [0.05, 0.85, 0.85, 0.85, 0.85],
    "8": [0.05, 0.05, 0.85, 0.85, 0.85],
    "9": [0.45, 0.45, 0.85, 0.85, 0.85],
}


def _load_json_cache(path: Path, cache: dict) -> dict:
    """Hot-reload cached MediaPipe landmarks if the JSON file changes on disk."""
    if not path.is_file():
        return {}
    try:
        mtime = path.stat().st_mtime
        if mtime != cache["mtime"]:
            cache["data"] = json.loads(path.read_text(encoding="utf-8"))
            cache["mtime"] = mtime
    except Exception:
        return {}
    return cache["data"]


def _load_real_cache() -> dict:
    """Hot-reload cached A-Z MediaPipe landmarks."""
    return _load_json_cache(_REAL_ALPHA_PATH, _REAL_CACHE)


def _load_numeral_cache() -> dict:
    """Hot-reload cached 0-9 MediaPipe landmarks."""
    return _load_json_cache(_REAL_NUMERAL_PATH, _NUMERAL_CACHE)


def _get_real_symbol_frames(symbol: str) -> tuple[list[np.ndarray] | None, str]:
    cache = _load_numeral_cache() if symbol.isdigit() else _load_real_cache()
    entry = cache.get(symbol.upper())
    if not entry or not entry.get("frames"):
        return None, "parametric"
    arrs = [np.asarray(f, dtype=np.float32) for f in entry["frames"] if len(f) >= 225]
    if not arrs:
        return None, "parametric"
    return arrs, entry.get("source", "mediapipe_image")


def _make_hand_21(wrist: np.ndarray, curls: list[float], side: float = 1.0) -> np.ndarray:
    """Simple canonical 21-landmark hand for parametric fallback when JSON lacks a symbol."""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = wrist
    x_bases = [0.065 * side, 0.032 * side, 0.0, -0.028 * side, -0.055 * side]
    lengths = [0.10, 0.14, 0.155, 0.14, 0.115]
    start_indices = [1, 5, 9, 13, 17]

    for f_idx in range(5):
        base = start_indices[f_idx]
        curl = curls[f_idx]
        dx = x_bases[f_idx]
        total_len = lengths[f_idx]
        mcp = wrist + np.array([dx, -0.095 if f_idx > 0 else -0.05, -0.01], dtype=np.float32)
        pts[base] = mcp
        for seg in range(1, 4):
            t = seg / 3.0
            dy = -total_len * t * (1.0 - 0.72 * curl)
            dz = -total_len * t * (0.20 + 0.65 * curl)
            pts[base + seg] = mcp + np.array([dx * 0.2 * t, dy, dz], dtype=np.float32)
    return pts


def build_letter_frame(letter: str, phase: float = 0.0) -> np.ndarray:
    """Build a fallback 225-float Holistic frame centered on shoulder midpoint (width=1.0)."""
    ch = letter.lower()
    spec = ISL_SYMBOLS.get(ch, {"two_handed": True})
    flat = np.zeros(225, dtype=np.float32)

    pose = np.zeros((33, 3), dtype=np.float32)
    l_sh = np.array([0.5, 0.0, 0.0], dtype=np.float32)
    r_sh = np.array([-0.5, 0.0, 0.0], dtype=np.float32)
    pose[0] = np.array([0.0, -0.42, -0.05], dtype=np.float32)
    pose[11], pose[12] = l_sh, r_sh
    pose[23] = np.array([0.32, 0.95, 0.0], dtype=np.float32)
    pose[24] = np.array([-0.32, 0.95, 0.0], dtype=np.float32)

    bob = 0.015 * float(np.sin(phase * np.pi))
    rh_wrist = np.array([-0.14 if spec["two_handed"] else -0.26, 0.18 + bob, -0.18], dtype=np.float32)
    if ch in _NUMERAL_FALLBACK_CURLS:
        rh_curls = _NUMERAL_FALLBACK_CURLS[ch]
    elif ch == "c":
        rh_curls = [0.35, 0.45, 0.45, 0.45, 0.45]
    else:
        rh_curls = [0.25, 0.05, 0.65, 0.80, 0.85]
    rh = _make_hand_21(rh_wrist, rh_curls, side=-1.0)
    pose[14] = np.array([-0.64, 0.50, -0.05], dtype=np.float32)
    pose[16] = rh_wrist
    flat[162:225] = rh.reshape(-1)

    if spec["two_handed"]:
        lh_wrist = np.array([0.14, 0.22 - bob, -0.16], dtype=np.float32)
        lh = _make_hand_21(lh_wrist, [0.10, 0.08, 0.08, 0.08, 0.12], side=1.0)
        pose[13] = np.array([0.64, 0.52, -0.05], dtype=np.float32)
        pose[15] = lh_wrist
        flat[99:162] = lh.reshape(-1)
    else:
        pose[13] = np.array([0.60, 0.52, 0.0], dtype=np.float32)
        pose[15] = np.array([0.55, 0.95, 0.0], dtype=np.float32)

    flat[0:99] = pose.reshape(-1)
    return flat


def _hand_block_active(frame: np.ndarray, offset: int) -> bool:
    return bool(np.any(np.abs(frame[offset : offset + 63]) > 1e-4))


def _blend_holistic_frames(f_a: np.ndarray, f_b: np.ndarray, alpha: float) -> np.ndarray:
    """Smoothly blend pose + hands without dragging an absent hand toward (0,0,0)."""
    out = f_a * (1.0 - alpha) + f_b * alpha
    for offset in (99, 162):
        a_on = _hand_block_active(f_a, offset)
        b_on = _hand_block_active(f_b, offset)
        if a_on and not b_on:
            out[offset : offset + 63] = f_a[offset : offset + 63] if alpha < 0.5 else 0.0
        elif b_on and not a_on:
            out[offset : offset + 63] = f_b[offset : offset + 63] if alpha >= 0.5 else 0.0
        elif not a_on and not b_on:
            out[offset : offset + 63] = 0.0
    return out


def build_fingerspell_sequence(
    word: str,
    hold_frames: int = 14,
    transition_frames: int = 5,
    include_landmarks: bool = True,
) -> dict:
    """Stitch real MediaPipe A-Z and 0-9 frames (parametric fallback if missing) + segment map."""
    symbols = [ch for ch in word.lower() if ch in ISL_SYMBOLS]
    result: dict = {
        "word": word.lower(),
        "type": "fingerspell",
        "letters": symbols,
        "letter_segments": [],
    }
    if not include_landmarks or not symbols:
        return result

    frames: list[np.ndarray] = []
    segments: list[dict] = []
    effective_hold = max(hold_frames, 18) if len(symbols) == 1 else hold_frames

    prev_end_frame: np.ndarray | None = None
    for idx, ch in enumerate(symbols):
        real_seq, source = _get_real_symbol_frames(ch)
        if real_seq:
            if len(real_seq) == 1:
                symbol_frames = [real_seq[0].copy() for _ in range(effective_hold)]
            else:
                sample_idx = np.linspace(
                    0, len(real_seq) - 1, max(effective_hold, len(real_seq))
                ).astype(int)
                symbol_frames = [real_seq[i].copy() for i in sample_idx]
        else:
            symbol_frames = [
                build_letter_frame(ch, h_i / max(1, effective_hold - 1))
                for h_i in range(effective_hold)
            ]

        if prev_end_frame is not None and transition_frames > 0:
            for t_i in range(1, transition_frames + 1):
                alpha = t_i / (transition_frames + 1)
                eased = alpha * alpha * (3.0 - 2.0 * alpha)
                frames.append(_blend_holistic_frames(prev_end_frame, symbol_frames[0], eased))

        start_idx = len(frames)
        frames.extend(symbol_frames)
        end_idx = len(frames) - 1
        prev_end_frame = frames[-1]

        spec = ISL_SYMBOLS[ch]
        segments.append(
            {
                "letter": ch.upper(),
                "kind": "numeral" if ch.isdigit() else "letter",
                "index": idx,
                "start_frame": start_idx,
                "end_frame": end_idx,
                "two_handed": spec["two_handed"],
                "hint": spec["hint"],
                "source": source,
            }
        )

    result["landmarks"] = [np.round(f, 5).tolist() for f in frames]
    result["letter_segments"] = segments
    return result


def _build_chart(spec_map: dict[str, dict], cache: dict) -> list[dict]:
    chart = []
    for ch in sorted(spec_map):
        spec = spec_map[ch]
        entry = cache.get(ch.upper())
        has_real = bool(entry and entry.get("frames"))
        chart.append(
            {
                "letter": ch.upper(),
                "kind": "numeral" if ch.isdigit() else "letter",
                "two_handed": spec["two_handed"],
                "hint": spec["hint"],
                "source": entry.get("source", "mediapipe_image") if has_real else "parametric",
                "has_real_landmarks": has_real,
            }
        )
    return chart


def get_alphabet_chart() -> list[dict]:
    """Return metadata for A-Z chart UIs (letter, hint, handedness, backing source)."""
    return _build_chart(ISL_ALPHABET, _load_real_cache())


def get_numeral_chart() -> list[dict]:
    """Return metadata for 0-9 chart UIs (digit, hint, handedness, backing source)."""
    return _build_chart(ISL_NUMERALS, _load_numeral_cache())
